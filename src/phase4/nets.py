"""One small network with switches in ``params``, two standard networks and a graph network, for phase 4.

    uv run python -m src.phase4.nets check             # self-check of the layers
    uv run python -m src.phase4.nets controls          # can the networks learn? spoken words and imagined movement
    uv run python -m src.phase4.nets screen [names]    # one seed, all development sets
    uv run python -m src.phase4.nets final NAME ...    # two more seeds: with the screen, three

The backbone is a trainable form of FBCSP: spatial filters, one band filter for each of them, power, pooling over time, a linear
layer. All statistics come from fit rows only. Test signals are used only for prediction. Research prototype. Not a medical device.
"""

import csv
import fcntl
import os
import sys
import time

for _name in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import torch
from scipy.fft import next_fast_len
from sklearn.metrics import balanced_accuracy_score
from torch import nn
from torch.nn import functional as F

from src.phase4.data import DEV, ROOT, SFREQ, load
from src.phase4.harness import Task, _person, experiment

CURVES, WEIGHTS = ROOT / "results/phase4/curves", ROOT / "checkpoints/phase4/nets"
DEFAULT = dict(net="backbone", filters=32, kernels=[65], gabor=True, pool="logvar", segment=48, reps=True, white=False, clip=6.0,
               graph=None, attention=False, channel_drop=0.0, shift=0.0, drop=0.5, adapter=False, adv={}, pretrain=None,
               epochs=100, patience=20, lr=2e-3, wd=1e-2, batch=32, bag=1, shuffle=False, tag=None)  # fmt: skip


# ---------------------------------------------------------------- signals


def detrend(X):
    t = np.linspace(-1, 1, X.shape[-1], dtype=np.float32)
    X = X - X.mean(-1, keepdims=True)
    return X - (X @ t / (t @ t))[..., None] * t


class Prepare:
    """Robust scale of each electrode, clipping, and whitening (Euclidean alignment) of one person. Fitted on the given trials only."""

    def __init__(self, X, white, clip):
        X = detrend(X)
        self.scale = 1.4826 * np.median(np.abs(X), axis=(0, 2))[:, None] + 1e-3
        self.clip, self.W = clip, None
        if white:
            Z = np.clip(X / self.scale, -clip, clip)
            C = np.einsum("nct,ndt->cd", Z, Z, optimize=True) / (Z.shape[0] * Z.shape[2])
            C = 0.9 * C + 0.1 * np.trace(C) / len(C) * np.eye(len(C))
            v, U = np.linalg.eigh(C)
            self.W = ((U / np.sqrt(v)) @ U.T).astype(np.float32)

    def __call__(self, X):
        Z = np.clip(detrend(X) / self.scale, -self.clip, self.clip).astype(np.float32)
        return torch.from_numpy(Z if self.W is None else self.W @ Z)


def neighbours(info, X, kind):
    """Row-normalised electrode graph: Gaussian of the distance, or absolute correlation of the fit trials without positions."""
    P = info.get("positions")
    if P is None and kind != "corr":
        try:
            import mne

            where = mne.channels.make_standard_montage("colin27_1005").get_positions()["ch_pos"]
            P = np.array([where[n] for n in info["ch_names"]])
        except KeyError:
            P = None  # araya: electrodes without standard names
    if P is not None and kind != "corr" and np.isfinite(P).all():
        d = np.linalg.norm(P[:, None] - P[None], axis=-1)
        near = np.sort(d, axis=1)[:, min(4, len(d) - 1)].mean()  # width: mean distance of the fourth neighbour
        A = np.exp(-((d / near) ** 2))
    else:
        Z = Prepare(X, False, 6.0)(X).numpy()
        A = np.abs(np.corrcoef(Z.transpose(1, 0, 2).reshape(Z.shape[1], -1))) ** 4
    return torch.tensor(A / A.sum(1, keepdims=True), dtype=torch.float32)


# ---------------------------------------------------------------- networks


class Reverse(torch.autograd.Function):
    """Identity forward. The gradient is multiplied by -strength (strength < 0: a normal auxiliary loss)."""

    @staticmethod
    def forward(ctx, x, strength):
        ctx.strength = strength
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.strength * g, None


def gabor(filters, kernel):
    """Band filters from 3 to 40 Hz: the start values of the temporal layer."""
    t = (torch.arange(kernel) - kernel // 2) / SFREQ
    f = torch.logspace(np.log10(3), np.log10(40), filters)[torch.randperm(filters)][:, None]
    w = torch.cos(2 * np.pi * f * t + 2 * np.pi * torch.rand(filters, 1)) * torch.hann_window(kernel, periodic=False)
    return w / w.norm(dim=1, keepdim=True)


def filtered(conv, x):
    """The same result as ``conv(x)`` for one filter for each channel, with an FFT: 8 times faster on this CPU."""
    k, T = conv.kernel_size[0], x.shape[-1]
    n = next_fast_len(T + k)
    y = torch.fft.irfft(torch.fft.rfft(x, n) * torch.fft.rfft(conv.weight[:, 0].flip(1), n), n)
    return y[..., k // 2 : k // 2 + T]


class Backbone(nn.Module):
    def __init__(self, channels, samples, classes, p, A=None, people=1, heads=None):
        super().__init__()
        self.p, S, self.A = p, p["filters"], None
        if p["graph"]:
            self.A = nn.Parameter(torch.log(A + 1e-4), requires_grad=p["graph"] == "learn")
            self.mix = nn.Parameter(torch.zeros(1))
        if p["attention"]:
            self.gate = nn.Sequential(nn.Linear(channels, 8), nn.ReLU(), nn.Linear(8, channels))
        self.personal = nn.Parameter(torch.zeros(people, channels, channels)) if p["adapter"] else None
        self.spatial = nn.Linear(channels, S, bias=False)
        n = len(p["kernels"])
        sizes = [len(a) for a in np.array_split(np.arange(S), n)]
        self.temporal = nn.ModuleList(nn.Conv1d(s, s, k, groups=s, padding=k // 2, bias=False) for s, k in zip(sizes, p["kernels"]))
        if p["gabor"]:
            for c in self.temporal:
                c.weight.data = gabor(c.out_channels, c.kernel_size[0])[:, None]
        self.norm = nn.BatchNorm1d(S)
        self.norm2, self.drop = nn.BatchNorm1d(S), nn.Dropout(p["drop"])
        self.hop = p["segment"] // 4
        W, pool = (samples - p["segment"]) // self.hop + 1, p["pool"]
        self.W, wide = W, {"logvar": S, "attention": 2 * S, "max": 2 * S, "segments": S * W, "warp": S * W}.get(pool)
        if pool == "attention":
            self.score = nn.Conv1d(S, 2, 1)
        if pool == "warp":  # one shift for each trial, in segments
            self.where = nn.Sequential(nn.Conv1d(S, 8, 5, padding=2), nn.ReLU(), nn.Flatten(), nn.Linear(8 * W, 1))
            nn.init.zeros_(self.where[-1].weight), nn.init.zeros_(self.where[-1].bias)
        # "template": one pattern for each word, half as long as the trial. The onset is unknown, so we sum over all onsets.
        self.out = nn.Conv1d(S, classes, max(1, W // 2)) if pool == "template" else nn.Linear(wide, classes)
        self.heads = nn.ModuleDict({k: nn.Sequential(nn.Linear(S, 16), nn.ReLU(), nn.Linear(16, n)) for k, n in (heads or {}).items()})

    def forward(self, x, person=None, strength=None):
        B, p = len(x), self.p
        if self.personal is not None:
            M = self.personal[torch.zeros(B, dtype=torch.long) if person is None else person]
            x = x + M @ x
        if self.training and p["channel_drop"]:
            keep = (torch.rand(B, x.shape[1], 1) > p["channel_drop"]).float()
            x = x * keep / (1 - p["channel_drop"])
        if self.A is not None:
            x = x + torch.tanh(self.mix) * (torch.softmax(self.A, 1) @ x)
        if p["attention"]:
            x = x * 2 * torch.sigmoid(self.gate(torch.log(x.var(-1) + 1e-3)))[..., None]
        reps = x.shape[-1] // 160 if p["reps"] == "split" else 1
        if reps > 1:
            x = x.unflatten(-1, (reps, 160)).transpose(1, 2).flatten(0, 1)
        y = self.spatial.weight @ x
        parts = y.split([c.in_channels for c in self.temporal], 1)
        y = self.norm(torch.cat([filtered(c, a) for c, a in zip(self.temporal, parts)], 1)) ** 2
        base = self.norm2(torch.log(y.mean(-1) + 1e-3))
        if p["pool"] == "logvar":
            f = base
        else:
            z = torch.log(F.avg_pool1d(y, p["segment"], self.hop) + 1e-3)
            z = self.norm2(z.transpose(1, 2).flatten(0, 1)).unflatten(0, (len(y), -1)).transpose(1, 2)
            if p["pool"] == "attention":
                f = (z @ torch.softmax(self.score(z), -1).transpose(1, 2)).flatten(1)
            elif p["pool"] == "max":
                f = torch.cat([z.amax(-1), z.mean(-1)], 1)
            elif p["pool"] == "warp":
                at = torch.arange(self.W) + self.W / 4 * torch.tanh(self.where(z))
                at = at.clamp(0, self.W - 1)
                low = at.floor().long().clamp(max=max(0, self.W - 2))
                a = (at - low)[:, None]
                g = lambda i: z.gather(2, i.clamp(max=self.W - 1)[:, None].expand(-1, z.shape[1], -1))
                f = ((1 - a) * g(low) + a * g(low + 1)).flatten(1)
            else:
                f = z.flatten(1) if p["pool"] == "segments" else z
        out = self.out(self.drop(f))
        if p["pool"] == "template":
            out = torch.logsumexp(out, -1) - np.log(out.shape[-1])
        out = out.unflatten(0, (B, reps)).mean(1) if reps > 1 else out
        if strength is None:
            return out
        h = base.unflatten(0, (B, reps)).mean(1) if reps > 1 else base
        return out, {k: head(Reverse.apply(h, strength[k])) for k, head in self.heads.items()}


class Repeat(nn.Module):
    """A Braindecode network with shared weights over the repetitions of a trial."""

    def __init__(self, net, reps):
        super().__init__()
        self.net, self.reps = net, reps

    def forward(self, x, person=None):
        if self.reps == 1:
            return self.net(x)
        y = x.unflatten(-1, (self.reps, -1)).transpose(1, 2).flatten(0, 1)
        return self.net(y).unflatten(0, (len(x), self.reps)).mean(1)


class Graph(nn.Module):
    """Electrodes are nodes, log power in five bands are the node values. Two graph layers with a learned graph."""

    def __init__(self, channels, classes, p, A):
        super().__init__()
        t = torch.arange(65) - 32
        bank = []
        for low, high in ((3, 7), (7, 13), (13, 20), (20, 30), (30, 42)):
            h = 2 * high / SFREQ * torch.sinc(2 * high / SFREQ * t) - 2 * low / SFREQ * torch.sinc(2 * low / SFREQ * t)
            bank.append(h * torch.hann_window(65, periodic=False))
        self.register_buffer("bank", torch.stack(bank)[:, None])
        self.A = nn.Parameter(torch.log(A + 1e-4), requires_grad=p["graph"] != "fixed")
        self.norm, self.one, self.two = nn.BatchNorm1d(5 * channels), nn.Linear(5, 16), nn.Linear(16, 8)
        self.drop, self.out = nn.Dropout(p["drop"]), nn.Linear(8 * channels, classes)

    def features(self, x):  # no weights: computed once, before training
        with torch.no_grad():
            return torch.cat([torch.log(F.conv1d(b.flatten(0, 1)[:, None], self.bank).pow(2).mean(-1) + 1e-4).view(len(b), -1, 5) for b in x.split(16)])

    def forward(self, z, person=None):
        z = self.norm(z.flatten(1)).view(z.shape)
        A = torch.softmax(self.A, 1) + torch.eye(len(self.A))
        z = F.elu(self.one(A @ z))
        z = F.elu(self.two(A @ self.drop(z)))
        return self.out(self.drop(z.flatten(1)))


def make(p, channels, samples, classes, A, people=1, heads=None):
    if p["net"] == "backbone":
        return Backbone(channels, samples, classes, p, A, people, heads)
    if p["net"] == "gcn":
        return Graph(channels, classes, p, A)
    from braindecode.models import EEGNet, ShallowFBCSPNet

    reps = 5 if p["reps"] == "split" else 1
    size = dict(n_chans=channels, n_outputs=classes, n_times=samples)
    return Repeat(EEGNet(**size) if p["net"] == "eegnet" else ShallowFBCSPNet(**size), reps)


# ---------------------------------------------------------------- training


def shifted(x, limit):
    """Each trial moves by a random time. The empty part is zero."""
    s = torch.randint(-limit, limit + 1, (len(x), 1, 1))
    at = torch.arange(x.shape[-1]) - s
    return x.gather(2, at.clamp(0, x.shape[-1] - 1).expand(-1, x.shape[1], -1)) * ((at >= 0) & (at < x.shape[-1]))


def fit(net, X, y, p, val=None, person=None, targets=None, strength=None, epochs=None, lr=None, log=None):
    """Adam with class weights. With ``val`` = (X, y): keeps the weights of the epoch with the smallest validation loss."""
    classes = int(y.max()) + 1
    weight = len(y) / (classes * torch.bincount(y, minlength=classes).clamp(min=1).float())
    opt = torch.optim.AdamW([q for q in net.parameters() if q.requires_grad], lr or p["lr"], weight_decay=p["wd"])
    best, state, since = np.inf, None, 0
    limit = int(p["shift"] * SFREQ)
    for epoch in range(epochs or p["epochs"]):
        net.train()
        total, ramp = 0.0, min(1.0, epoch / 20)
        order = torch.randperm(len(y))
        for rows in order.split(p["batch"]):
            if len(rows) < 4:
                continue
            x = shifted(X[rows], limit) if limit else X[rows]
            who = None if person is None else person[rows]
            if targets:
                out, extra = net(x, who, {k: v * ramp for k, v in strength.items()})
                loss = F.cross_entropy(out, y[rows], weight)
                total += loss.item() * len(rows)
                for k, e in extra.items():
                    t = targets[k][rows]
                    loss = loss + (F.cross_entropy(e, t) if t.dtype == torch.long else F.mse_loss(e, t))
            else:
                loss = F.cross_entropy(net(x, who), y[rows], weight)
                total += loss.item() * len(rows)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if val is None:
            continue
        P = predict(net, val[0])
        v = F.nll_loss(torch.log(P + 1e-9), val[1], weight).item()
        if log is not None:
            log.append((epoch, total / len(y), v, balanced_accuracy_score(val[1], P.argmax(1))))
        if v < best - 1e-4:
            best, since, state = v, 0, {k: a.clone() for k, a in net.state_dict().items()}
        else:
            since += 1
            if since > p["patience"]:
                break
    if state:
        net.load_state_dict(state)
    return net.eval()


def predict(net, X):
    net.eval()
    with torch.no_grad():
        return torch.cat([torch.softmax(net(b), 1) for b in X.split(128)])


def artifact_size(task):
    """Log amplitude of eye and muscle signals in the TRAINING trials, standardised. Targets of a loss, never an input."""
    out = []
    for part in ("eog", "emg"):
        E, meta, _ = load(task.condition, task.subject, part)
        row = dict(zip(meta.trial_id, range(len(meta))))
        out.append(np.log(detrend(E[[row[i] for i in task.meta.trial_id]]).std(-1) + 1e-3))
    return np.concatenate(out, 1)


def nuisances(task, p, rows):
    """Targets and strengths of the adversarial (> 0) or auxiliary (< 0) losses, for the fit rows."""
    m, T, S = task.meta.iloc[rows], {}, {}
    for name, strength in p["adv"].items():
        if name == "session" and m.session.nunique() > 1:
            T[name] = torch.from_numpy(np.unique(m.session, return_inverse=True)[1])
        elif name == "time":  # four parts of each session, in recorded order
            T[name] = torch.from_numpy((m.groupby("session").order.rank(pct=True).to_numpy() * 3.999).astype(np.int64))
        elif name == "artifact" and task.condition in ("ds_inner", "araya_covert", "araya_overt"):
            a = artifact_size(task)[rows]
            T[name] = torch.tensor((a - a.mean(0)) / (a.std(0) + 1e-6), dtype=torch.float32)
        else:
            continue
        S[name] = float(strength)
    return T, S


_POOL = {}  # weights from other people: the same for all folds of a person


def from_others(task, p):
    """Backbone trained on other development people (araya: also the spoken and whispered trials of people 1 to 3)."""
    key = (task.condition, task.subject, task.seed)
    if key in _POOL or task.condition in ("agu_trad", "agu_game"):  # one word order for all people: no labels of others
        return _POOL.get(key)
    sets = [(X, y) for _, X, y, _, _ in task.others()]
    if task.condition == "araya_covert":
        for s in DEV["araya_covert"]:
            for c in ("araya_overt", "araya_minimallyovert"):
                X, meta, _ = load(c, s)
                sets.append((X, meta.label.to_numpy()))
    Z = torch.cat([Prepare(X, p["white"], p["clip"])(X) for X, _ in sets])
    y = torch.from_numpy(np.concatenate([y for _, y in sets]))
    who = torch.from_numpy(np.repeat(np.arange(len(sets)), [len(y) for _, y in sets]))
    adversary = p["adv"].get("person")
    net = make(p, Z.shape[1], Z.shape[2], task.classes, None, len(sets), {"person": len(sets)} if adversary else None)
    fit(net, Z, y, p, person=who, epochs=p["pretrain"], targets={"person": who} if adversary else None, strength={"person": adversary})
    _POOL[key] = {k: v for k, v in net.state_dict().items() if not k.startswith(("personal", "heads"))}
    return _POOL[key]


def fit_predict(task):
    torch.set_num_threads(1)
    p = DEFAULT | task.params
    p["reps"] = "split" if p["reps"] and task.condition.startswith("araya") else None
    y, P, log = torch.from_numpy(np.asarray(task.y, np.int64)), 0, []
    if p["shuffle"]:  # control: the training words are mixed between cue groups
        groups, first, of = np.unique(task.meta.cue_group, return_index=True, return_inverse=True)
        y = y[first][np.random.default_rng([task.seed, task.subject, task.fold]).permutation(len(groups))][of]
    samples = 160 if p["reps"] else task.X.shape[-1]
    splits = task.inner()
    for b in range(p["bag"]):
        torch.manual_seed(1000 * task.seed + 100 * task.subject + 10 * task.fold + b)
        # The validation part changes with the fold, so that no part of the session is always the validation part.
        a, v = splits[(task.fold + b) % len(splits)] if p["patience"] else (np.arange(len(y)), None)
        prepare = Prepare(task.X[a], p["white"], p["clip"])
        Z, T = prepare(task.X), prepare(task.X_test)
        A = neighbours(task.info, task.X[a], p["graph"]) if p["graph"] else None
        targets, strength = nuisances(task, p, a)
        heads = {k: int(t.max()) + 1 if t.dtype == torch.long else t.shape[1] for k, t in targets.items()}
        others = from_others(task, p) if p["pretrain"] else None
        torch.manual_seed(1000 * task.seed + 100 * task.subject + 10 * task.fold + b)
        net = make(p, Z.shape[1], samples, task.classes, A, 1, heads)
        if p["net"] == "gcn":
            Z, T = net.features(Z), net.features(T)
        if others:
            net.load_state_dict(others, strict=False)
        rows = []
        fit(net, Z[a], y[a], p, (Z[v], y[v]) if v is not None else None, targets=targets, strength=strength,
            lr=p["lr"] / 4 if others else None, log=rows)  # fmt: skip
        log += [(task.condition, task.subject, task.fold, *r, task.seed, b) for r in rows]
        P = P + predict(net, T).double().numpy() / p["bag"]
    if p["tag"] and log:
        CURVES.mkdir(parents=True, exist_ok=True)
        with open(CURVES / f"nets_{p['tag']}.csv", "a", newline="") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            w = csv.writer(f)
            if f.tell() == 0:
                w.writerow(["condition", "subject", "fold", "epoch", "train_loss", "val_loss", "val_acc", "seed", "bag"])
            w.writerows([x if isinstance(x, (int, str, np.integer)) else round(float(x), 5) for x in r] for r in log)
    if p["tag"] and task.seed == 0:
        WEIGHTS.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), WEIGHTS / f"{p['tag']}_{task.condition}_{task.subject}_{task.fold}.pt")
    return P


def check():
    c, x = nn.Conv1d(8, 8, 33, groups=8, padding=16, bias=False), torch.randn(4, 8, 180)
    assert (filtered(c, x) - c(x)).abs().max() < 1e-4
    r = torch.ones(2, requires_grad=True)
    Reverse.apply(3 * r, 0.5).sum().backward()
    assert (r.grad == -1.5).all()  # reversed and scaled
    for pool in ("logvar", "attention", "max", "segments", "warp", "template"):
        for reps, T in ((None, 180), ("split", 800)):
            p = DEFAULT | dict(pool=pool, reps=reps, graph="learn", attention=True, adapter=True, channel_drop=0.2, kernels=[17, 33, 65])
            net = make(p, 22, 160 if reps else T, 4, torch.eye(22), 1, {"time": 4})
            out, extra = net(torch.randn(6, 22, T), None, {"time": 1.0})
            assert out.shape == extra["time"].shape == (6, 4)
            (out.sum() + extra["time"].sum()).backward()
            assert all(q.grad is not None for q in net.parameters())
    print("ok")


# ---------------------------------------------------------------- positive controls (not imagined speech, not in the log)


def movement(job):
    """Imagined movement, four classes: train on day 1, test on day 2. Returns kappa."""
    fp, p, s, seed = job
    path = ROOT / f"data/tmp/nets/movement_{s}.npz"
    if not path.exists():
        from src.evaluation.phase3_control import load as control

        X, meta, info = control(s)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, X=X.astype(np.float32), names=info["ch_names"])
        meta.to_pickle(path.with_suffix(".pkl"))
    import pandas as pd

    with np.load(path) as z:
        X, meta, info = z["X"], pd.read_pickle(path.with_suffix(".pkl")), {"ch_names": z["names"].tolist()}
    a, b = np.flatnonzero(meta.session == 1), np.flatnonzero(meta.session == 2)
    y = meta.label.to_numpy()
    P = fp(Task("movement", s, 0, seed, X[a], y[a], meta.iloc[a].reset_index(drop=True), X[b], info, 4, dict(p)))
    return (balanced_accuracy_score(y[b], P.argmax(1)) - 0.25) / 0.75


def spoken(job):
    """Spoken words of people 1 to 3, the folds of the harness. Muscles help here. Returns kappa."""
    from src.phase4.harness import fold_mean

    fp, p, s, seed = job
    r = _person((fp, p, "araya_overt", s, seed, "eeg"))
    if r[8]:
        raise RuntimeError(r[8])
    return (fold_mean(r[3], r[4], r[5]) - 0.2) / 0.8


def control(job):
    return (spoken if job[0] == "spoken" else movement)(job[1:])


def controls(configs, seeds=(0,), workers=4, reference=False):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    from src.phase4.baselines import decoder

    items = [(n, fit_predict, p) for n, p in configs.items()]
    if reference:
        items += [(d, decoder, {"decoder": d}) for d in ("lda", "riemann", "fbcsp")]
    jobs = [(kind, f, p, s, seed) for _, f, p in items for kind, S in (("spoken", (1, 2, 3)), ("movement", range(1, 10))) for s in S for seed in seeds]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        k = np.array(list(pool.map(control, jobs))).reshape(len(items), 12, len(seeds)).mean(2) * 100
    for (n, _, p), row in zip(items, k):
        print(f"control {n:16s} spoken {row[:3].mean():+5.1f} {row[:3].round().astype(int).tolist()}  "
              f"movement {row[3:].mean():+5.1f} {row[3:].round().astype(int).tolist()}", flush=True)  # fmt: skip


CONFIGS = {
    "logvar": {},
    "eegnet": dict(net="eegnet", wd=1e-3),
    "shallow": dict(net="shallow", epochs=60, patience=15),
    "gcn": dict(net="gcn", graph="learn", lr=5e-3),
    # time
    "multiscale": dict(kernels=[17, 33, 65, 97]),
    "segments": dict(pool="segments"),
    "segments_shift": dict(pool="segments", shift=0.3),
    "attention": dict(pool="attention"),
    "max": dict(pool="max"),
    "warp": dict(pool="warp"),
    "template": dict(pool="template"),
    # space
    "graph": dict(graph="learn"),
    "graph_fixed": dict(graph="dist"),
    "gate": dict(attention=True),
    "chandrop": dict(channel_drop=0.2),
    "white": dict(white=True),
    # nuisance
    "adv_time": dict(adv=dict(time=0.3)),
    "adv_session": dict(adv=dict(session=0.3, time=0.3)),
    "adv_artifact": dict(adv=dict(artifact=0.3)),
    "aux_artifact": dict(adv=dict(artifact=-0.3)),
    # training
    "random_init": dict(gabor=False),
    "fixed_epochs": dict(patience=0, epochs=60),
    "bag4": dict(bag=4),
    "shuffled": dict(kernels=[17, 33, 65, 97], shuffle=True),
    # other people
    "pretrain": dict(pretrain=30, adapter=True),
    "pretrain_align": dict(pretrain=30, adapter=True, white=True),
    "pretrain_adv": dict(pretrain=30, adapter=True, white=True, adv=dict(person=0.3)),
}

# Sets where a switch has an effect. In all other sets the configuration is the same as the plain backbone (not for the last two).
EYES, OTHERS = ["ds_inner", "araya_covert"], ["ds_inner", "bcic", "coretto", "araya_covert"]
ONLY = {"adv_session": ["ds_inner"], "adv_artifact": EYES, "aux_artifact": EYES,
        "pretrain": OTHERS, "pretrain_align": OTHERS, "pretrain_adv": OTHERS,
        "eegnet": ["ds_inner", "agu_trad", "agu_game", "coretto"], "shallow": ["agu_trad", "agu_game", "coretto"]}  # fmt: skip
# shortcut: the two Braindecode networks skip the sets where they are too slow on this CPU, remove the limit on a faster machine


if __name__ == "__main__":
    what, names = sys.argv[1], sys.argv[2:]
    start = time.time()
    chosen = {n: CONFIGS[n] for n in names or CONFIGS}
    if what == "check":
        check()
    elif what == "controls":
        controls(chosen, reference=not names)
    else:
        for n, p in chosen.items():
            experiment(f"net_{n}", "control" if n == "shuffled" else "nets", fit_predict, p | {"tag": n}, ONLY.get(n), workers=4,
                       seeds=(0,) if what == "screen" else (1, 2))  # fmt: skip
    print(f"{time.time() - start:.0f} s")
