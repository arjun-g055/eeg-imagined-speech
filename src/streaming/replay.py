"""Train the decoder for a replay, and run it on a stream with causal processing only.

Every score comes from trials that the decoder did not train on. The engine takes raw chunks of any size. It filters
them with kept state, cuts each observation as soon as its last sample arrives, and adds the evidence.
"""

import json
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import binom
from sklearn.metrics import balanced_accuracy_score

from src.decoding.core import BANDS, assert_no_leak, band_covariances, inner_folds, outer_folds
from src.decoding.models import make_decoder
from src.evidence.accumulate import Accumulator, fit
from src.preprocessing.loader import DERIVED
from src.streaming.recordings import OBSERVATIONS, WORDS, StreamFilter, samples

SELECTED = DERIVED.parents[1] / "results/phase2/decoding/selected.json"
WARM_UP_S = 30  # filtered before the first trial, so that the 0.5 Hz high-pass has settled
SETUPS = {
    "personal": "Chosen for this person from training trials",
    "fixed": "Same for everyone: first two words, 4-40 Hz, 8 electrodes",
    "shown": "The electrodes you show: first two words, 4-40 Hz",
}


def configuration(p, fold, setup="personal", shown=()):
    """The interface configuration of one fold. ``origin`` says where it comes from."""
    config = dict(condition=p.condition, subject=p.subject, fold=fold, words=WORDS[p.condition][:2], band="broad",
                  channels=list(p.fixed8), decoder="lda", origin="default: no personal selection was used")  # fmt: skip
    if setup == "shown":
        if len(shown) < 2 or set(shown) - set(p.ch_names):
            raise ValueError("Show at least two electrodes, then use them for the decoder.")
        return config | dict(channels=[c for c in p.ch_names if c in shown], origin="electrodes set by hand")
    if setup == "personal" and SELECTED.exists():
        rows = [r for r in json.loads(SELECTED.read_text()) if (r["condition"], r["subject"]) == (p.condition, p.subject)]
        if rows:
            # The file counts folds from 1. A wrong fold would use a choice that saw the test trials.
            by_fold = {r["fold"]: r for r in rows}
            n = len(outer_folds(p.meta, p.condition))
            if sorted(by_fold) != list(range(1, n + 1)):
                raise ValueError(f"selected.json has folds {sorted(by_fold)}, expected 1 to {n}")
            return config | by_fold[fold + 1] | dict(fold=fold, origin="stability rule on training trials of this person")
    return config


@dataclass
class Decoder:
    """One fitted decoder, its accumulator settings, and its scores."""

    config: dict
    model: object
    evidence: dict  # parameters for Accumulator
    train_ids: set
    test_ids: set
    scores: dict

    def __call__(self, x, sfreq):
        """Probabilities of the two words for one window (all electrodes, times)."""
        return self.model.predict_proba(_features(x[None], self, sfreq))[0]


def _features(X, decoder_or_config, sfreq):
    config = getattr(decoder_or_config, "config", decoder_or_config)
    picks = config["_picks"]
    band = list(BANDS).index(config["band"])
    return band_covariances(X[:, picks].astype(np.float64), sfreq)[:, [band]]


def train(p, fold, config):
    """Fit on the training trials of this outer fold. The inner folds give the calibration and the inner score."""
    config = config | {"_picks": [p.ch_names.index(c) for c in config["channels"]]}
    labels = [WORDS[p.condition].index(w) for w in config["words"]]
    y = np.array([labels.index(k) if k in labels else -1 for k in p.meta["label"]])
    train_rows, test_rows = outer_folds(p.meta, p.condition)[fold]
    assert_no_leak(p.meta, train_rows, test_rows)
    train_rows, test_rows = (rows[y[rows] >= 0] for rows in (train_rows, test_rows))
    windows = [samples(w, p.sfreq) for w in OBSERVATIONS[p.condition]]
    C = np.stack([_features(p.X[..., a:b], config, p.sfreq) for a, b in windows], 1)  # (trials, windows, bands, ch, ch)

    def model(rows):
        return make_decoder(config["decoder"]).fit(C[rows].reshape(-1, *C.shape[2:]), np.repeat(y[rows], C.shape[1]))

    def probabilities(m, rows):
        return m.predict_proba(C[rows].reshape(-1, *C.shape[2:])).reshape(len(rows), C.shape[1], -1)

    def score(P, rows):
        return balanced_accuracy_score(np.repeat(y[rows], C.shape[1]), P.argmax(-1).ravel())

    out, scores, inner_scores = np.full((len(y), C.shape[1], 2), np.nan), {}, []
    part = np.full(len(y), -1)
    for i, (a, b) in enumerate(inner_folds(p.meta, np.sort(train_rows), p.condition)):
        out[b], part[b] = probabilities(model(a), b), i
        inner_scores.append(score(out[b], b))
    evidence = fit(*_sequences(p, out, y, part, train_rows))
    final = model(train_rows)
    test = probabilities(final, test_rows)
    scores = dict(inner=float(np.mean(inner_scores)), inner_sd=float(np.std(inner_scores)),
                  held_out=float(score(test, test_rows)), n_trials=len(test_rows),
                  n_cues=int(p.meta["cue_group"].iloc[test_rows].nunique()), chance=0.5)  # fmt: skip
    ids = p.meta["trial_id"].to_numpy()
    return Decoder(config, final, evidence, set(ids[train_rows]), set(ids[test_rows]), scores)


def _sequences(p, out, y, part, rows):
    """(P, y, fold) with one row for each evidence unit. Long units are cut to the usual length, short ones left out."""
    if p.condition not in ("bcic", "agu_trad"):
        return out[rows], y[rows], part[rows]
    groups = [g["row"].to_numpy() for _, g in p.meta.assign(row=np.arange(len(p.meta))).iloc[rows]
              .sort_values("rep").groupby("sequence")]  # fmt: skip
    sizes = np.array([len(g) for g in groups])
    n = max(range(1, sizes.max() + 1), key=lambda k: k * (sizes >= k).sum())  # keeps the most observations
    kept = [g[:n] for g in groups if len(g) >= n]
    return np.stack([out[g, 0] for g in kept]), np.array([y[g[0]] for g in kept]), np.array([part[g[0]] for g in kept])


def calibrate(p, setup="personal", shown=()):
    """One decoder for each outer fold, and a summary. Each trial is predicted by the decoder that never saw it."""
    n = len(outer_folds(p.meta, p.condition))
    decoders = [train(p, k, configuration(p, k, setup, shown)) for k in range(n)]
    mean = float(np.mean([d.scores["held_out"] for d in decoders]))
    cues = sum(d.scores["n_cues"] for d in decoders)
    # Repetitions of a cue are not independent, so the limit counts cues.
    limit = float(binom.ppf(0.95, cues, 0.5) / cues)
    return decoders, dict(held_out=mean, chance=0.5, n_cues=cues, limit=limit, near_chance=bool(mean <= limit))


@dataclass
class Engine:
    """Causal processing of one source. ``step()`` takes the newest samples and returns a list of messages."""

    source: object
    mains: int = 50
    trials: list = field(default_factory=list)  # dicts: trial_id, sequence, word, onset, windows (s), decoder, last
    threshold: float | None = None  # None: the threshold that ``fit`` found on training data
    rule: str = "adaptive"
    keep_s: float = 12
    started: int = 0  # raw sample where the session clock starts

    def __post_init__(self):
        self.sfreq_in = self.source.info["sfreq"]
        self.boundaries = set(self.source.info["boundaries"])
        self.n = len(self.source.info["ch_names"])
        self.trials = sorted(self.trials, key=lambda t: t["onset"])
        self.queue = [(t, k) for t in self.trials for k in range(len(t["windows"]))]
        self.position, self.produced = None, 0  # raw samples taken, and filtered samples produced
        self.buffer, self.first = np.empty((self.n, 0)), 0
        self.accumulator, self.sequence = None, None
        self.compute_ms, self.decisions = [], []
        self._new_segment(None)

    def _new_segment(self, start):
        self.filter = StreamFilter(self.sfreq_in, self.n, self.mains)
        self.sfreq = self.filter.sfreq
        self.segment = (start, self.produced)

    def output_index(self, onset):
        """Filtered-sample index of a raw sample in the current segment."""
        start, produced = self.segment
        return produced + round((onset - start) / self.filter.step)

    def step(self):
        first, x = self.source.read()
        return self.push(first, x) if x.shape[1] else []

    def push(self, first, x):
        if self.position is not None and first != self.position:
            raise ValueError(f"samples lost: expected {self.position}, got {first}")
        cuts = sorted(b - first for b in self.boundaries if first < b < first + x.shape[1])
        out, edges = [], [0, *cuts, x.shape[1]]
        for a, b in zip(edges, edges[1:]):
            out += self._push(first + a, x[:, a:b])
        return out

    def _push(self, first, x):
        if self.segment[0] is None or first in self.boundaries:
            self._new_segment(first)
        began = time.perf_counter()
        filtered = self.filter.process(x)
        self.position = first + x.shape[1]
        start, self.produced = self.produced, self.produced + filtered.shape[1]
        self.buffer = np.concatenate([self.buffer, filtered], axis=1)
        out = [dict(type="eeg", first=start, x=filtered, position=self.position)]
        while self.queue:
            trial, k = self.queue[0]
            if trial["onset"] < self.segment[0]:
                raise RuntimeError(f"trial {trial['trial_id']} is before the start of the stream")
            if trial["onset"] >= self.position:
                break
            at = self.output_index(trial["onset"])
            a, b = samples(trial["windows"][k], self.sfreq)
            if at + b > self.produced:
                break
            self.queue.pop(0)
            out += self._observe(trial, k, self.buffer[:, at + a - self.first : at + b - self.first], (at + a, at + b))
        extra = self.buffer.shape[1] - round(self.keep_s * self.sfreq)
        if extra > 0:
            self.buffer, self.first = self.buffer[:, extra:], self.first + extra
        self.compute_ms.append(1000 * (time.perf_counter() - began))
        return out

    def _observe(self, trial, k, x, span):
        decoder = trial["decoder"]
        if trial["trial_id"] in decoder.train_ids or trial["trial_id"] not in decoder.test_ids:
            raise RuntimeError("the decoder has seen this trial")
        out, words = [], decoder.config["words"]
        if trial["sequence"] != self.sequence:
            self.sequence = trial["sequence"]
            params = decoder.evidence | ({} if self.threshold is None else {"threshold": self.threshold})
            self.accumulator, self.path, self.sequence_onset = Accumulator(params, self.rule), [], trial["onset"]
            self.first_trial = trial["trial_id"]
        if self.accumulator.done:
            return []
        began = time.perf_counter()
        p = decoder(x, self.sfreq)
        state = self.accumulator.update(p)
        ms = 1000 * (time.perf_counter() - began)
        self.path.append(state.posterior[0])
        out.append(dict(type="observation", trial_id=trial["trial_id"], sequence=self.sequence, words=words,
                        count=state.count, maximum=self.accumulator.maximum, probabilities=[float(v) for v in p],
                        posterior=state.posterior, path=list(self.path), span=span, compute_ms=ms,
                        threshold=self.accumulator.params["threshold"], fold=decoder.config["fold"]))  # fmt: skip
        ended = trial["last"] and k == len(trial["windows"]) - 1
        if self.accumulator.done or ended:
            choice, end = state.decision, trial["onset"] + trial["windows"][k][1] * self.sfreq_in  # recording time
            row = dict(sequence=self.sequence, trial_id=self.first_trial, truth=trial["word"],
                       prediction=None if choice is None else words[choice],
                       correct=None if choice is None else words[choice] == trial["word"],
                       confidence=max(state.posterior), observations=state.count,
                       reason=state.reason if self.accumulator.done else "no more repetitions in the recording",
                       threshold=self.accumulator.params["threshold"], fold=decoder.config["fold"],
                       words="/".join(words), band=decoder.config["band"], n_electrodes=len(decoder.config["channels"]),
                       decoder_held_out=decoder.scores["held_out"], chance=decoder.scores["chance"],
                       delay_s=(end - self.sequence_onset) / self.sfreq_in, compute_ms=ms,
                       at_s=(end - self.started) / self.sfreq_in)  # fmt: skip
            row |= {f"p_{w}": q for w, q in zip(("first", "second"), state.posterior)}
            self.accumulator.done = True
            self.decisions.append(row)
            out.append(dict(type="decision") | row)
        return out


def summary(engine):
    """Counts and rates in recording time, so a speed-up does not raise them."""
    d = engine.decisions
    accepted = [r for r in d if r["prediction"]]
    right = sum(r["correct"] for r in accepted)
    minutes = max(((engine.position or engine.started) - engine.started) / engine.sfreq_in / 60, 1e-9)
    delays = [r["delay_s"] for r in accepted]
    return dict(minutes=minutes, finished=len(d), accepted=len(accepted), correct=right, wrong=len(accepted) - right,
                correct_per_min=right / minutes, wrong_per_min=(len(accepted) - right) / minutes,
                coverage=len(accepted) / len(d) if d else None, delay_s=float(np.median(delays)) if delays else None,
                compute_ms=float(np.median(engine.compute_ms)) if engine.compute_ms else None,
                compute_ms_95=float(np.percentile(engine.compute_ms, 95)) if engine.compute_ms else None)  # fmt: skip


def replay_trials(p, decoders, session):
    """The scored trials of one recording. Other trials pass on the screen without a prediction."""
    rows = p.meta[p.meta["session"] == session]
    out = []
    for r in rows.itertuples():
        for d in decoders:
            if r.trial_id in d.test_ids:
                out.append(dict(trial_id=r.trial_id, sequence=r.sequence, word=r.word, onset=int(r.onset), decoder=d,
                                windows=OBSERVATIONS[p.condition], last=False))  # fmt: skip
    for i, t in enumerate(out):
        t["last"] = i + 1 == len(out) or out[i + 1]["sequence"] != t["sequence"]
    return out


def open_replay(p, decoders, session, speed=1.0, clock=time.monotonic, **options):
    """An engine that starts 3 s before the first scored trial, with a filter that has settled."""
    from src.streaming.sources import ReplaySource

    trials = replay_trials(p, decoders, session)
    onset = trials[0]["onset"]
    if p.boundaries:
        begin = warm = max(b for b in p.boundaries if b <= onset)
    else:
        begin = max(0, onset - round(3 * p.sfreq_in))
        begin -= begin % p.step
        warm = max(0, begin - WARM_UP_S * round(p.sfreq_in))
        warm -= warm % p.step
    stop = min(p.n_samples[session], trials[-1]["onset"] + round((trials[-1]["windows"][-1][1] + 1) * p.sfreq_in))
    source = ReplaySource(lambda a, b: p.read(session, a, b), p.sfreq_in, p.ch_names, begin, stop, speed, p.boundaries,
                          clock)  # fmt: skip
    engine = Engine(source, p.mains, trials, started=begin, **options)
    if begin > warm:
        engine.push(warm, p.read(session, warm, begin))
    return engine
