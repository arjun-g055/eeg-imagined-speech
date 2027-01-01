"""The personal decoder: selection of words, electrodes and band, EEGNet, calibration, and updates that must pass validation.

Everything here is fitted on the training and validation blocks of calibration and training sessions. ``usable`` refuses
an evaluation session. Only the eight EEG channels reach a classifier of words or of speech intention.
"""

import copy
import json
from itertools import combinations

import numpy as np
import torch
from braindecode.models import EEGNet
from scipy.linalg import eigh
from scipy.optimize import minimize_scalar
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import balanced_accuracy_score
from torch.nn.functional import cross_entropy

from src.decoding.models import ShrinkageLDA
from src.vocoder import pipeline as pl
from src.vocoder.protocol import CHANNELS, SFREQ
from src.vocoder.speech import fit_intent_threshold, fit_threshold
from src.vocoder.store import replace

NETWORK = dict(lr=1e-3, batch=64, epochs=120, patience=25)  # with a patience of 10, weak signals stopped the training before it began
GAIN = 1e-3  # an update must lower the log loss by more than this
UPDATE = dict(lr=3e-4, batch=64, epochs=8)  # a fixed number of epochs: the validation trials only accept or refuse


# ---------- trials ----------


def usable(sessions):
    """Sessions that may train, validate or calibrate."""
    for s in sessions:
        if s.info["phase"] == "evaluation":
            raise ValueError(f"{s.key} is an evaluation session: it never trains, validates or calibrates a decoder")
    return sessions


def trials_of(session, weights=None, band=pl.BROAD, limits=None):
    """One dict for each imagined, cue-only and rest segment, with its one-second windows.

    Words are decoded only from the imagery interval. ``rest`` is the resting interval without its first 0.5 s.
    """
    signal = pl.Stream(weights, band)(session.raw)
    out = []
    for t in session.info["trials"]:
        parts = [(t["kind"], t["word"], t["onset"], t["end"])]
        if t["kind"] == "imagery":
            parts.append(("rest", None, t.get("rest_start", t["end"] + SFREQ // 2), t["rest_end"]))
        for kind, word, a, b in parts:
            if b - a < pl.WINDOW or b > signal["eeg"].shape[1]:
                continue
            w = {k: pl.cut(signal[k], a, b - a).astype(np.float32) for k in ("decoder", "eeg", "eog", "emg")}
            size = pl.sizes(w["eeg"], w["eog"], w["emg"])
            out.append(dict(id=f"{session.key}/{t['trial']}", session=session.key, kind=kind, word=word, split=t["split"], n=b - a, size=size,
                            rejected=pl.exceeded(size, limits).any(1) if limits else np.zeros(len(size), bool), **w))  # fmt: skip
    return out


def pick(trials, kind=None, split=None, words=None):
    return [t for t in trials if (kind is None or t["kind"] in kind) and split in (None, t["split"]) and (words is None or t["word"] in words)]


def stack(trials, words, key="decoder"):
    """Windows without artifacts, with the index of the word of their trial."""
    X = np.concatenate([t[key][~t["rejected"]] for t in trials])
    y = np.concatenate([np.full((~t["rejected"]).sum(), words.index(t["word"])) for t in trials])
    return X, y


# ---------- selection ----------


def _power(trials):
    """Mean log band power of each trial: (trials, sub-bands, channels)."""
    return np.stack([pl.log_power(t["eeg"][~t["rejected"]] if (~t["rejected"]).any() else t["eeg"]).mean(0) for t in trials])


def _transfer(F, y, session):
    """Balanced accuracy when each calibration session trains a decoder for the other one."""
    scores = []
    for s in np.unique(session):
        a, b = session != s, session == s
        scores.append(balanced_accuracy_score(y[b], ShrinkageLDA().fit(F[a], y[a]).predict(F[b])))
    return scores


def select(trials, words):
    """Words, electrodes and band of this participant, from training trials only.

    A pair is as good as its worse direction between the two sessions ("most consistently distinguishable"). The best of
    many scores is too high by selection, so these scores are not results.
    """
    trials = [t for t in pick(trials, ("imagery",), "train")]
    F, word = _power(trials), np.array([t["word"] for t in trials])
    session = np.array([t["session"] for t in trials])
    if len(set(session)) < 2:
        raise ValueError("the selection needs two calibration sessions")
    pairs = []
    for pair in combinations(words, 2):
        k = np.isin(word, pair)
        s = _transfer(F[k].reshape(k.sum(), -1), (word[k] == pair[1]).astype(int), session[k])
        pairs.append(dict(words=list(pair), worse=min(s), mean=float(np.mean(s))))
    pairs.sort(key=lambda r: (-r["worse"], -r["mean"]))
    chosen = pairs[0]["words"]
    k, best = np.isin(word, chosen), None
    y = (word[k] == chosen[1]).astype(int)
    bands = {"1-45 Hz": slice(None)} | {name: slice(i, i + 1) for i, name in enumerate(list(pl.BANDS)[1:])}
    for size in range(len(CHANNELS), 3, -1):
        for chans in combinations(range(len(CHANNELS)), size):
            for name, part in bands.items():
                s = _transfer(F[k][:, part][:, :, chans].reshape(k.sum(), -1), y, session[k])
                if best is None or (min(s), np.mean(s)) > best[0]:
                    best = ((min(s), np.mean(s)), name, chans)
    candidates = {w: float(np.mean([p["mean"] for p in pairs if w in p["words"]])) for w in words}
    return dict(words=chosen, channels=[CHANNELS[i] for i in best[2]], band=best[1], pairs=pairs, candidates=candidates,
                selection_score=float(best[0][0]), n_configurations=len(pairs) + 163 * len(bands))  # fmt: skip


# ---------- word classifiers ----------


class Network:
    """EEGNet for one-second windows: Braindecode's settings, with the weight limit of the published final layer.

    The batch statistics follow with a momentum of 0.1. With the default of 0.01 they were not settled after the few steps
    that a small calibration set gives, and the network answered 50 % in use (simulated data only, before any real score).
    """

    def __init__(self, picks, n_words=2):
        self.picks, self.n_words, self.mean, self.std, self.history = list(picks), n_words, None, None, []
        self.net = self._new()

    def _new(self):
        return EEGNet(n_chans=len(self.picks), n_outputs=self.n_words, n_times=pl.WINDOW, sfreq=SFREQ, batch_norm_momentum=0.1, final_layer_with_constraint=True)

    def _input(self, X):
        return torch.from_numpy(((X[:, self.picks] - self.mean) / self.std).astype(np.float32))

    def _epochs(self, X, y, lr, batch, epochs, after):
        optimiser = torch.optim.Adam(self.net.parameters(), lr=lr)
        X, y = self._input(X), torch.from_numpy(y.astype(np.int64))
        for epoch in range(epochs):
            self.net.train()
            for rows in torch.randperm(len(X)).split(batch):
                if len(rows) < 2:
                    continue
                optimiser.zero_grad()
                cross_entropy(self.net(X[rows]), y[rows]).backward()
                optimiser.step()
            if after(epoch):
                break

    def fit(self, X, y, X_val, y_val, seed=0, lr=1e-3, batch=64, epochs=120, patience=25):
        """Channel means and deviations come from the training windows of the calibration sessions, and stay fixed."""
        torch.manual_seed(seed)
        self.net = self._new()
        self.mean = X[:, self.picks].mean((0, 2), keepdims=True, dtype=np.float64)
        self.std = np.maximum(X[:, self.picks].std((0, 2), keepdims=True, dtype=np.float64), 1e-6)
        best = [np.inf, None, 0]

        def after(epoch):
            loss = float(cross_entropy(self.logits(X_val), torch.from_numpy(y_val.astype(np.int64))))
            self.history.append(loss)
            if loss < best[0]:
                best[:] = [loss, copy.deepcopy(self.net.state_dict()), epoch]
            return epoch - best[2] >= patience

        self._epochs(X, y, lr, batch, epochs, after)
        if best[1] is None:
            raise RuntimeError("the validation loss was never finite")
        self.net.load_state_dict(best[1])
        return self

    def updated(self, X, y, seed=0, lr=3e-4, batch=64, epochs=8):
        """A copy that continues to learn from these windows. This network does not change."""
        torch.manual_seed(seed)
        new = copy.deepcopy(self)
        new._epochs(X, y, lr, batch, epochs, lambda epoch: False)
        return new

    @torch.no_grad()
    def logits(self, X):
        self.net.eval()
        return torch.cat([self.net(part) for part in self._input(X).split(512)]) if len(X) else torch.empty(0, self.n_words)


class FBCSP:
    """Filter-bank common spatial patterns (Ang et al. 2012, simplified) on the same one-second windows, for two words."""

    bands = [(f, f + 4) for f in range(4, 40, 4)]

    def _features(self, C):
        v = np.einsum("bfc,nbcd,bfd->nbf", self.W, C, self.W)
        return np.log(v / v.sum(-1, keepdims=True)).reshape(len(C), -1)

    def fit(self, X, y):
        C = pl.covariances(X.astype(float), self.bands)
        C /= np.trace(C, axis1=-2, axis2=-1)[..., None, None]
        self.W = []
        for b in range(len(self.bands)):
            one, other = C[y == 1, b].mean(0), C[y == 0, b].mean(0)
            self.W.append(eigh(one, one + other + 1e-6 * np.eye(len(one)))[1][:, [0, 1, -2, -1]].T)
        self.W = np.stack(self.W)
        F = self._features(C)
        best = np.argsort(-mutual_info_classif(F, y, random_state=0))[:4]
        self.use = sorted({j for i in best for j in (i, i // 4 * 4 + 3 - i % 4)})
        self.lda = ShrinkageLDA().fit(F[:, self.use], y)
        return self

    def logits(self, X):
        if not len(X):
            return torch.empty(0, 2)
        C = pl.covariances(X.astype(float), self.bands)
        C /= np.trace(C, axis1=-2, axis2=-1)[..., None, None]
        return torch.from_numpy(self.lda.decision_function(self._features(C)[:, self.use]))


def temperature(logits, y):
    """Scale that makes the probabilities honest on validation windows."""
    y = torch.from_numpy(np.asarray(y, np.int64))
    fit = minimize_scalar(lambda v: float(cross_entropy(logits.double() / np.exp(v), y)), bounds=(-2, 4), method="bounded")
    return float(np.exp(fit.x))


def probabilities(logits, temp):
    return (logits.double() / temp).softmax(1).numpy()


def trial_scores(model, temp, trials, words):
    """Balanced accuracy and log loss of whole trials: the mean probability of their windows."""
    P = np.stack([probabilities(model.logits(t["decoder"][~t["rejected"]] if (~t["rejected"]).any() else t["decoder"]), temp).mean(0) for t in trials])
    y = np.array([words.index(t["word"]) for t in trials])
    return dict(balanced_accuracy=float(balanced_accuracy_score(y, P.argmax(1))), log_loss=float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-9, 1)).mean()), n=len(y))


# ---------- speech intention ----------


class Intention:
    """Imagined speech against rest and cue-only trials, from EEG band power. It does not know the words."""

    def fit(self, trials):
        parts = [(pl.log_power(t["eeg"][~t["rejected"]]), t["kind"] == "imagery") for t in trials if (~t["rejected"]).any()]
        self.lda = ShrinkageLDA().fit(np.concatenate([f.reshape(len(f), -1) for f, _ in parts]), np.concatenate([np.full(len(f), int(k)) for f, k in parts]))
        return self

    def __call__(self, eeg):
        f = pl.log_power(np.asarray(eeg, float))
        return self.lda.predict_proba(f.reshape(len(f), -1))[:, 1]


# ---------- the complete decoder ----------


class Decoder:
    """What one participant uses. ``info`` has plain values only. ``nets`` holds version 0 and each accepted version."""

    def __init__(self, info, nets, intention):
        self.info, self.nets, self.intention = info, nets, intention

    @property
    def net(self):
        return self.nets[self.info["version"]]

    @property
    def words(self):
        return self.info["words"]

    def trials(self, sessions):
        i = self.info
        rows = [t for s in sessions for t in trials_of(s, np.array(i["eog_weights"]), pl.BANDS[i["band"]], i["limits"])]
        for t in rows:  # the shuffled control keeps its shuffled words in all later steps
            if t["kind"] == "imagery":
                t["word"] = i["shuffled"].get(t["id"], t["word"])
        return rows

    def window(self, signal):
        """Decode one window of ``Stream`` output, already cut to 250 samples."""
        x = {k: signal[k][None] for k in ("decoder", "eeg", "eog", "emg")}
        size = pl.sizes(x["eeg"], x["eog"], x["emg"])
        over = pl.exceeded(size, self.info["limits"])[0]
        return dict(p=probabilities(self.net.logits(x["decoder"]), self.info["temperature"])[0], intent=float(self.intention(x["eeg"])[0]),
                    size=size[0].tolist(), over=[n for n, o in zip(pl.SIZE_NAMES, over) if o], rejected=bool(over.any()))  # fmt: skip

    def save(self, path):
        replace(path, lambda part: torch.save(dict(info=json.dumps(self.info), nets={v: dict(state=n.net.state_dict(), picks=n.picks, mean=torch.from_numpy(n.mean), std=torch.from_numpy(n.std))
                                                          for v, n in self.nets.items()},
                        coef=torch.from_numpy(self.intention.lda.coef_), intercept=torch.from_numpy(self.intention.lda.intercept_)), part))  # fmt: skip

    @classmethod
    def load(cls, path, mode):
        d = torch.load(path, weights_only=True)
        info, nets, intention = json.loads(d["info"]), {}, Intention()
        if info["mode"] != mode:
            raise ValueError(f"this decoder learned from {info['mode']} recordings and cannot be used for {mode} recordings")
        for v, n in d["nets"].items():
            nets[v] = net = Network(n["picks"])
            net.net.load_state_dict(n["state"])
            net.mean, net.std = n["mean"].numpy(), n["std"].numpy()
        lda = intention.lda = ShrinkageLDA()
        lda.coef_, lda.intercept_, lda.classes_ = d["coef"].numpy(), d["intercept"].numpy(), np.array([0, 1])
        return cls(info, nets, intention)


def outputs(model, temp, intention, trials):
    """(P, intention, rejected) of each trial, for ``speech.run_trial``."""
    return [(probabilities(model.logits(t["decoder"]), temp), intention(t["eeg"]), t["rejected"]) for t in trials]


def thresholds(model, temp, intention, trials, words, intent_threshold, rule="adaptive"):
    """Confidence threshold from validation trials."""
    spoken = pick(trials, ("imagery",), "validation", words)
    quiet = [pick(trials, (kind,), "validation") for kind in ("rest", "cue_only")]
    a = [(*o, words.index(t["word"])) for o, t in zip(outputs(model, temp, intention, spoken), spoken)]
    return fit_threshold(a, [outputs(model, temp, intention, q) for q in quiet], intent_threshold, rule)


def artifact_report(sessions, weights, limits):
    """What the artifact steps did, for the monitoring panel."""
    before, after, used = [], [], []
    for s in sessions:
        x = pl.Stream(weights)(s.raw)
        before.append(pl.eog_share(x["measured"], x["eog"]))
        after.append(pl.eog_share(x["eeg"], x["eog"]))
        t = trials_of(s, weights, limits=limits)
        used.append(dict(session=s.key, windows=int(sum(len(k["rejected"]) for k in t)), rejected=int(sum(k["rejected"].sum() for k in t)),
                         reasons=dict(zip(pl.SIZE_NAMES, np.sum([pl.exceeded(k["size"], limits).sum(0) for k in t], 0).tolist()))))  # fmt: skip
    return dict(eog_share_before=np.mean(before, 0).tolist(), eog_share_after=np.mean(after, 0).tolist(), sessions=used)


def calibrate(sessions, words, mode, seed=0, progress=lambda text: None, shuffle=False):
    """A new decoder from the calibration sessions. ``shuffle`` permutes the words of the trials, for a control."""
    sessions = [s for s in usable(sessions) if s.info["phase"] == "calibration"]
    if any(s.info["mode"] != mode for s in sessions):
        raise ValueError("one decoder cannot mix recording modes")
    progress("Measuring eye activity and artifact limits")
    raw = [(s, pl.Stream()(s.raw)) for s in sessions]
    spans = [[(t["onset"], t["rest_end"]) for t in s.info["trials"] if t["split"] == "train"] for s in sessions]
    join = lambda key: np.concatenate([x[key][:, a:b] for (_, x), sp in zip(raw, spans) for a, b in sp], 1)  # noqa: E731
    weights = pl.eog_regression(join("measured"), join("eog"))
    del raw
    trials = [t for s in sessions for t in trials_of(s, weights)]
    limits = pl.artifact_limits(np.concatenate([t["size"] for t in pick(trials, split="train")]))
    for t in trials:
        t["rejected"] = pl.exceeded(t["size"], limits).any(1)
    if shuffle:
        rng, rows = np.random.default_rng([11, seed]), pick(trials, ("imagery",))
        for group in {(t["session"], t["split"]) for t in rows}:
            part = [t for t in rows if (t["session"], t["split"]) == group]
            for t, w in zip(part, rng.permutation([t["word"] for t in part])):
                t["word"] = str(w)
    progress("Comparing words, electrodes and frequency bands")
    chosen = select(trials, list(words))
    names = {(t["id"], t["kind"]): t["word"] for t in trials}
    trials = [t for s in sessions for t in trials_of(s, weights, pl.BANDS[chosen["band"]], limits)]
    for t in trials:
        t["word"] = names[t["id"], t["kind"]]
    progress("Training EEGNet")
    train, val = (pick(trials, ("imagery",), part, chosen["words"]) for part in ("train", "validation"))
    X_val, y_val = stack(val, chosen["words"])
    net = Network([CHANNELS.index(c) for c in chosen["channels"]]).fit(*stack(train, chosen["words"]), X_val, y_val, seed=seed, **NETWORK)
    temp = temperature(net.logits(X_val), y_val)
    progress("Setting thresholds on validation trials")
    intention = Intention().fit(pick(trials, split="train"))
    clean = lambda t: t["eeg"][~t["rejected"]] if (~t["rejected"]).any() else t["eeg"]  # noqa: E731
    level = {k: np.array([float(intention(clean(t)).mean()) for t in pick(trials, (k,), "validation")]) for k in ("imagery", "rest", "cue_only")}
    intent_threshold = fit_intent_threshold(level["imagery"], [level["rest"], level["cue_only"]])
    share = lambda k: float(np.mean(level[k] >= (intent_threshold or 2))) if len(level[k]) else None  # noqa: E731
    info = dict(mode=mode, participant=sessions[0].info["participant"], seed=seed, **chosen, eog_weights=weights.tolist(), limits=limits,
                temperature=temp, intent_threshold=intent_threshold, version=0,
                intent_validation=dict(found=share("imagery"), rest=share("rest"), cue_only=share("cue_only")),
                shuffled={t["id"]: t["word"] for t in pick(trials, ("imagery",))} if shuffle else {},
                threshold=thresholds(net, temp, intention, trials, chosen["words"], intent_threshold),
                trained_on=sorted({t["session"] for t in train}), train_ids=[t["id"] for t in train], validation_ids=[t["id"] for t in val],
                validation=trial_scores(net, temp, val, chosen["words"]), updates=[], artifacts=artifact_report(sessions, weights, limits))  # fmt: skip
    return Decoder(info, {0: net}, intention)


def update(decoder, sessions, progress=lambda text: None):
    """Continue the training with the newest training session and all earlier recordings, then accept or refuse.

    The new version is accepted only if it has a lower log loss AND a balanced accuracy that is not lower, on validation
    trials that trained neither version. If refused, the network stays. In both cases the temperature and the threshold come
    from all validation trials that exist now.
    """
    info = decoder.info
    done = {u["after"] for u in info["updates"]}
    new = [s.key for s in usable(sessions) if s.info["phase"] == "training" and s.key not in done]
    if not new:
        raise ValueError("there is no new training session for an update")
    if any(s.info["mode"] != info["mode"] for s in sessions):
        raise ValueError("one decoder cannot mix recording modes")
    sessions = [s for s in sessions if s.info["phase"] == "calibration" or s.key in done or s.key == new[0]]  # one session at a time
    progress(f"Updating the network after {new[0].split('/')[-1]}")
    trials, words = decoder.trials(sessions), info["words"]
    train, val = (pick(trials, ("imagery",), part, words) for part in ("train", "validation"))
    if {t["id"] for t in train} & {t["id"] for t in val}:
        raise ValueError("a validation trial is in the training data")
    X_val, y_val = stack(val, words)
    net = decoder.net.updated(*stack(train, words), seed=info["seed"] + len(info["updates"]) + 1, **UPDATE)
    # Both versions get a temperature from the same validation windows, so that the log loss compares the networks.
    old_temp, temp = temperature(decoder.net.logits(X_val), y_val), temperature(net.logits(X_val), y_val)
    before, after = trial_scores(decoder.net, old_temp, val, words), trial_scores(net, temp, val, words)
    accepted = after["log_loss"] < before["log_loss"] - GAIN and after["balanced_accuracy"] >= before["balanced_accuracy"]
    row = dict(after=new[0], accepted=bool(accepted), before=before, candidate=after, n_train=len(train), version=info["version"])
    if accepted:
        row["version"] = info["version"] = max(decoder.nets) + 1
        decoder.nets[info["version"]] = net
        info |= dict(trained_on=sorted({t["session"] for t in train}), train_ids=[t["id"] for t in train])
    temp = temp if accepted else old_temp
    info |= dict(temperature=temp, validation=after if accepted else before, validation_ids=[t["id"] for t in val],
                 threshold=thresholds(decoder.net, temp, decoder.intention, trials, words, info["intent_threshold"]))  # fmt: skip
    info["updates"].append(row)
    return row
