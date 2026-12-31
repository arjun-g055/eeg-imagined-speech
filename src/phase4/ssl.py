"""Phase 4: pretraining without labels. Small channel-position transformer, masked and contrastive losses, then a decoder.

    uv run python -m src.phase4.ssl store            # nm001812 windows (complete, verified recordings only)
    uv run python -m src.phase4.ssl pretrain <tag>   # two encoders: one for each half of the development people
    uv run python -m src.phase4.ssl score <stage>    # logged experiments
    uv run python -m src.phase4.ssl curves <tag>     # fine-tuning loss on an inner split
    uv run python -m src.phase4.ssl figures <tag>    # 2-D representation of held-out trials
    uv run python -m src.phase4.ssl check            # leak checks of the saved encoders

Leak rule: people are in two halves (index in DEV, odd or even; both agu sets give one person the same half). The encoder for a person
never saw that person: it learned from nm001812 and from the other half only. Research prototype. Not a medical device.
"""

import hashlib
import json
import sys
import time
from dataclasses import replace
from functools import cache

import mne
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from src.decoding.core import band_covariances, log_power
from src.decoding.models import ShrinkageLDA
from src.decoding.pretrained import standard_names
from src.phase4.data import DEV, RAW, ROOT, causal, load, windows
from src.phase4.harness import Task, experiment, folds_of

STORE, CKPT, CURVES = ROOT / "data/derived/phase4/ssl", ROOT / "checkpoints/phase4/ssl", ROOT / "results/phase4/curves"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
PATCH, WINDOW = 40, 448  # 0.31 s tokens; 3.5 s stored windows
MIX = {"nm": 0.4, "ds_inner": 0.14, "bcic": 0.14, "agu_trad": 0.07, "agu_game": 0.07, "coretto": 0.1, "araya_covert": 0.08}
NM = RAW / "nm001812"

# name: (loss, options). Fixed before the first score of each.
TAGS = {
    "mae_wave": dict(loss="mae", target="wave"),
    "mae_spec": dict(loss="mae", target="spec"),
    "mae_spec_nm": dict(loss="mae", target="spec", corpus="nm"),  # 15 people, no other set
    "mae_spec_15": dict(loss="mae", target="spec"),  # 15 people of nm001812; the encoders above had the 7 that were complete at 14:07
    "con_aug": dict(loss="con", pairs="aug"),        # two views of one window; batches mix people
    "con_hard": dict(loss="con", pairs="hard"),      # same, but the negatives are the neighbours in time of the same recording
    "con_near": dict(loss="con", pairs="near"),      # neighbours in time are positives (learns slow drift: the nuisance)
    "con_cross": dict(loss="con", pairs="cross"),    # positives: other time or session of the same person; negatives: other people
}
SHORT = ("con_aug", "con_near", "con_cross")  # half the steps of the others: the GPU time ran out


def half(condition, subject):
    return DEV[condition].index(subject) % 2


# ---------------------------------------------------------------- signals

def spread(p, k):
    """k rows of p that are far from each other (farthest point first), in the old order."""
    keep = [0]
    while len(keep) < min(k, len(p)):
        keep.append(int(np.linalg.norm(p[:, None] - p[keep], axis=-1).min(1).argmax()))
    return np.sort(keep)


@cache
def montage(condition):
    """(columns that are used, unit positions). Sets with 128 electrodes keep at most 62."""
    if condition == "araya_covert":
        t = pd.read_csv(RAW / "ds007591/sub-1/ses-20230511/eeg/sub-1_ses-20230511_electrodes.tsv", sep="\t")
        p = t[["x", "y", "z"]].to_numpy()
        keep = spread(p, 62)
        columns, p = keep, p[keep]
    else:
        names = nm_names() if condition == "nm" else load(condition, DEV[condition][0])[2]["ch_names"]
        columns, names = standard_names(names)
        where = mne.channels.make_standard_montage("colin27_1005").get_positions()["ch_pos"]
        p = np.array([where[n] for n in names])
    return columns, (p / np.linalg.norm(p, axis=1, keepdims=True)).astype(np.float32)


def nm_names():
    t = pd.read_csv(NM / "sub-01/eeg/sub-01_task-spokenimaginedspeech_channels.tsv", sep="\t")
    return t.name[t.type == "EEG"].tolist()


def prepare(X, condition):
    """Each window alone: no trend offset, average reference, one scale for all channels, limit of 10."""
    X = X[:, montage(condition)[0]].astype(np.float32)
    X = X - X.mean(-1, keepdims=True)
    X = X - X.mean(1, keepdims=True)
    return np.clip(X / (np.median(X.std(-1), axis=1)[:, None, None] + 1e-6), -10, 10)


def store():
    """nm001812 as float16 windows of 3.5 s, for each recording whose size and SHA-256 are right."""
    STORE.mkdir(parents=True, exist_ok=True)
    wanted = {r["path"]: r for r in json.loads((ROOT / "data/tmp/m1812.json").read_text())}
    for s in range(1, 16):
        out, rel = STORE / f"nm_{s:02d}.npy", f"sub-{s:02d}/eeg/sub-{s:02d}_task-spokenimaginedspeech_eeg.eeg"
        path = NM / rel
        if out.exists() or not path.exists() or path.stat().st_size != wanted[rel]["size"]:
            continue
        with open(path, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != wanted[rel]["checksum"]:
                print("bad checksum", rel)
                continue
        raw = mne.io.read_raw_brainvision(path.with_suffix(".vhdr"), preload=False, verbose="error")
        names, parts, n = nm_names(), [], raw.n_times
        for a in range(0, n, 500 * 600):  # ten minutes at a time: memory
            d = causal(raw.get_data(names, a, min(a + 500 * 600, n)) * 1e6, 500.0, 50)
            k = int((d.shape[1] / 500 - 2) // (WINDOW / 128))  # the first 2 s hold the filter start
            if k > 0:
                parts.append(prepare(windows(d, 500.0, 2 + np.arange(k) * WINDOW / 128, 0, WINDOW / 128), "nm").astype(np.float16))
        np.save(out, np.concatenate(parts))
        print(rel, np.concatenate(parts).shape, flush=True)


@cache
def corpus(h, only=None):
    """Sources for the encoder that serves half ``h``: [(set, person, X, session)]. No person of half h."""
    out = [("nm", p.stem, np.load(p, mmap_mode="r"), None) for p in sorted(STORE.glob("nm_*.npy"))]
    if only != "nm":
        for c in DEV:
            for s in DEV[c]:
                if half(c, s) != h:
                    X, meta, _ = load(c, s)
                    out.append((c, s, prepare(X, c).astype(np.float16), meta.session.to_numpy()))
    return out


# ---------------------------------------------------------------- model

class Encoder(nn.Module):
    """Tokens: 0.31 s of one electrode. The electrode position is an input, so all channel sets fit one model."""

    def __init__(self, d=128, depth=4, heads=4, drop=0.1):
        super().__init__()
        self.d = d
        self.wave, self.spec = nn.Linear(PATCH, d), nn.Linear(14, d)
        self.register_buffer("freq", torch.randn(3, 32, generator=torch.Generator().manual_seed(0)) * 2)
        self.place = nn.Sequential(nn.Linear(64, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(d, heads, 2 * d, drop, "gelu", batch_first=True, norm_first=True) for _ in range(depth))
        self.norm = nn.LayerNorm(d)

    def where(self, pos, patches):
        """(channels, patches, d)"""
        a = pos @ self.freq * torch.pi
        t = torch.arange(patches, device=pos.device)[:, None] / 100 ** (torch.arange(0, self.d, 2, device=pos.device) / self.d)
        return self.place(torch.cat([a.sin(), a.cos()], -1))[:, None] + torch.cat([t.sin(), t.cos()], -1)[None]

    @staticmethod
    def spectrum(p):
        return torch.log(torch.fft.rfft(p * torch.hann_window(PATCH, device=p.device), dim=-1).abs()[..., 1:15] ** 2 + 1e-2)

    def embed(self, x, pos):
        p = x.unflatten(-1, (-1, PATCH))
        return self.wave(p) + self.spec(self.spectrum(p)) + self.where(pos, p.shape[2]), p

    def run(self, z):
        for b in self.blocks:
            z = b(z)
        return self.norm(z)

    def forward(self, x, pos):
        """(batch, channels, samples) -> (batch, channels, patches, d)"""
        z, _ = self.embed(x, pos)
        return self.run(z.flatten(1, 2)).unflatten(1, z.shape[1:3])


class Masked(nn.Module):
    """Hide the electrodes on one side of the head, a new side for each patch, and predict them."""

    def __init__(self, target, d=128):
        super().__init__()
        self.encoder, self.target = Encoder(d), target
        self.hidden = nn.Parameter(torch.zeros(d))
        self.block = nn.TransformerEncoderLayer(d, 4, 2 * d, 0.0, "gelu", batch_first=True, norm_first=True)
        self.out = nn.Linear(d, PATCH if target == "wave" else 14)

    def forward(self, x, pos, share=0.6):
        e = self.encoder
        z, p = e.embed(x, pos)
        b, c, t, d = z.shape
        side = F.normalize(torch.randn(b, t, 3, device=x.device), dim=-1) @ pos.T  # (b, t, c)
        keep = c - round(share * c)
        rank = (side + 0.3 * torch.randn_like(side)).argsort(-1)  # noise: the border is not sharp
        rows = (rank * t + torch.arange(t, device=x.device)[None, :, None]).flatten(1)  # token = channel * t + patch
        seen, hid = (rank_part.flatten(1) for rank_part in rows.unflatten(1, (t, c)).split([keep, c - keep], -1))
        take = lambda v, i: v.gather(1, i[..., None].expand(-1, -1, v.shape[-1]))
        place = e.where(pos, t).flatten(0, 1).expand(b, -1, -1)
        known = e.run(take(z.flatten(1, 2), seen)) + take(place, seen)
        y = self.out(self.block(torch.cat([known, self.hidden + take(place, hid)], 1))[:, seen.shape[1]:])
        goal = take((p if self.target == "wave" else e.spectrum(p)).flatten(1, 2), hid)
        if self.target == "spec":
            goal = (goal - goal.mean((0, 1))) / (goal.std((0, 1)) + 1e-3)
        return F.mse_loss(y, goal) / goal.var().detach()  # 1 = the mean


class Contrast(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.encoder = Encoder(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 64))

    def forward(self, a, pa, b, pb):
        q = [F.normalize(self.head(self.encoder(x, p).mean((1, 2))), dim=-1) for x, p in ((a, pa), (b, pb))]
        s = q[0] @ q[1].T / 0.1
        n = torch.arange(len(s), device=s.device)
        return (F.cross_entropy(s, n) + F.cross_entropy(s.T, n)) / 2, (s.argmax(1) == n).float().mean()


# ---------------------------------------------------------------- pretraining



def augment(x):
    """On the device: electrode gains and one 5 Hz band-stop for each window."""
    x = x * (1 + 0.2 * torch.randn(*x.shape[:-1], 1, device=x.device))
    f = torch.fft.rfft(x, dim=-1)
    hz = torch.fft.rfftfreq(x.shape[-1], 1 / 128).to(x.device)
    low = 40 * torch.rand(len(x), *[1] * (x.ndim - 1), device=x.device)
    return torch.fft.irfft(f * ~((hz >= low) & (hz < low + 5)), n=x.shape[-1], dim=-1)


def pick(rng, src, pairs, size):
    """Rows of the first and second view. src: sources of one set. Returns two lists of (source, row)."""
    if pairs in ("hard", "near"):
        s = src[rng.integers(len(src))]
        n = len(s[2])
        start = rng.integers(0, max(1, n - size))
        r = np.arange(start, min(n, start + size)) if pairs == "hard" else rng.choice(n - 1, min(size, n - 1), replace=False)
        return [(s, i) for i in r], [(s, i + (pairs == "near")) for i in r]
    chosen = [src[i] for i in rng.integers(0, len(src), size)]
    first = [(s, int(rng.integers(len(s[2])))) for s in chosen]
    if pairs == "aug":
        return first, first
    second = []
    for s, i in first:  # another session where there is one, else at least a quarter of the recording away
        n = len(s[2])
        far = np.flatnonzero(s[3] != s[3][i]) if s[3] is not None and len(np.unique(s[3])) > 1 else np.flatnonzero(np.abs(np.arange(n) - i) > n // 4)
        second.append((s, int(rng.choice(far))))
    return first, second


def pretrain(tag, h, steps=3000, size=64, lr=5e-4):
    options = TAGS[tag]
    rng = np.random.default_rng([h, 7])
    torch.manual_seed(h)
    sources = corpus(h, options.get("corpus"))
    sets = {c: [s for s in sources if s[0] == c] for c in MIX}
    sets = {c: v for c, v in sets.items() if v}
    p = np.array([MIX[c] for c in sets])
    model = (Masked(options["target"]) if options["loss"] == "mae" else Contrast()).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    curve, bag, start = [], [], time.time()
    pairs = options.get("pairs", "aug")
    for step in range(steps):
        c = list(sets)[rng.choice(len(sets), p=p / p.sum())]
        pos = montage(c)[1]
        n, longest = len(pos), sets[c][0][2].shape[-1]
        length = int(rng.choice([v for v in (160, 320) if v <= longest]))
        one, two = pick(rng, sets[c], pairs, size)
        batch = []
        for rows in (one, two)[: 1 if options["loss"] == "mae" else 2]:
            some = np.sort(rng.choice(n, min(n, 32) if options["loss"] == "mae" else max(4, min(24, n * 2 // 3)), replace=False))
            x = []
            for s, i in rows:
                a = int(rng.integers(0, s[2].shape[-1] - length + 1))
                x.append(np.asarray(s[2][i])[some, a : a + length])
            x = np.stack(x).astype(np.float32)
            batch.append((torch.from_numpy(x).to(DEVICE), torch.from_numpy(pos[some]).to(DEVICE)))
        if options["loss"] == "mae":
            loss, extra = model(*batch[0]), None
        else:
            (a, pa), (b, pb) = batch
            loss, extra = model(augment(a), pa, augment(b), pb)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        plan.step()
        bag.append((c, loss.detach(), extra))
        if (step + 1) % 250 == 0:
            values = [(c, float(v), float(e) if e is not None else np.nan) for c, v, e in bag]
            t = pd.DataFrame(values, columns=["set", "loss", "top1"])
            row = {"tag": tag, "half": h, "step": step + 1, "windows": (step + 1) * size, "loss": t.loss.mean(), "top1": t.top1.mean(),
                   **{f"loss_{k}": v for k, v in t.groupby("set").loss.mean().items()}}  # fmt: skip
            curve.append(row)
            bag = []
            if (step + 1) % 1000 == 0:
                print(tag, h, step + 1, round(row["loss"], 4), round(row["top1"], 3), f"{time.time() - start:.0f} s", flush=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    CURVES.mkdir(parents=True, exist_ok=True)
    torch.save({"encoder": {k: v.cpu() for k, v in model.encoder.state_dict().items()}, "tag": tag, "options": options, "half": h, "steps": steps,
                "size": size, "lr": lr, "torch": str(torch.__version__), "device": DEVICE,
                "sources": [f"{s[0]}:{s[1]}:{len(s[2])}" for s in sources]}, CKPT / f"{tag}_h{h}.pt")  # fmt: skip
    pd.DataFrame(curve).to_csv(CURVES / f"ssl_pretrain_{tag}_h{h}.csv", index=False, float_format="%.5f")


# ---------------------------------------------------------------- decoders for the harness

SAVED = {}  # one cache of trial tokens in this process; a key is the hash of ONE trial, so no trial can change another


@cache
def encoder(tag, h, seed=0):
    """``tag`` "random" is the same network without pretraining."""
    torch.manual_seed(1000 + seed)
    model = Encoder()
    if tag != "random":
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):  # the first checkpoints hold this type
            model.load_state_dict(torch.load(CKPT / f"{tag}_h{h}.pt", weights_only=True)["encoder"])
    return model.eval().requires_grad_(False).to(DEVICE)


def pieces(X, condition):
    """(trials * repetitions, channels, samples), repetitions. Araya has five repetitions of 1.25 s in a trial."""
    if condition == "araya_covert":
        X = X.reshape(*X.shape[:2], 5, 160).swapaxes(1, 2)
        return prepare(X.reshape(-1, *X.shape[2:]), condition), 5
    return prepare(X, condition)[..., : X.shape[-1] // PATCH * PATCH], 1


def cached(X, key, compute, size=64):
    """compute(rows of X) -> one array for each trial. Results stay in SAVED for the next fold of the same person."""
    if SAVED.get("key") != key:
        SAVED.clear()
        SAVED["key"] = key
    ids = [hashlib.blake2b(x.tobytes(), digest_size=16).digest() for x in X]
    new = [i for i, k in enumerate(ids) if k not in SAVED]
    for a in range(0, len(new), size):
        rows = new[a : a + size]
        for i, z in zip(rows, compute(X[rows])):
            SAVED[ids[i]] = z
    return np.stack([SAVED[k] for k in ids])


def features(X, condition, subject, tag, seed=0):
    """(trials, channels, d): tokens of the frozen encoder, mean over time. Each trial alone."""
    model, pos = encoder(tag, half(condition, subject), seed), torch.tensor(montage(condition)[1], device=DEVICE)

    def compute(x):
        x, reps = pieces(x, condition)
        with torch.no_grad():
            z = torch.cat([model(b.to(DEVICE), pos).mean(2) for b in torch.from_numpy(x).split(16)])
        z = z.unflatten(0, (-1, reps)).mean(1).cpu().numpy()
        torch.mps.empty_cache()  # 16 GB is shared with other jobs
        return z

    return cached(X, (condition, subject, tag, seed), compute)


def frozen(task):
    """Frozen encoder + shrinkage LDA. pool: "chan" keeps the electrodes, "mean" is one vector for each trial."""
    p = task.params
    Z, V = (features(x, task.condition, task.subject, p["encoder"], task.seed) for x in (task.X, task.X_test))
    Z, V = (z.mean(1) if p["pool"] == "mean" else z.reshape(len(z), -1) for z in (Z, V))
    if p.get("power"):
        Z, V = (np.concatenate([z, power(x)], 1) for z, x in ((Z, task.X), (V, task.X_test)))
    return ShrinkageLDA().fit(Z, task.y).predict_proba(V)


def power(X):
    return log_power(band_covariances(X, 128))[:, :5].reshape(len(X), -1)


@cache
def other_power(condition, subject):
    """Unlabelled band power of the other development people, centred and scaled for each person."""
    out = []
    for s in DEV[condition]:
        if s != subject:
            L = power(load(condition, s)[0])
            out.append((L - L.mean(0)) / (L.std(0) + 1e-9))
    return np.concatenate(out)


def spatial(task):
    """Linear pretraining on band power: principal axes of other people. Whiten with them, or remove the largest ones.

    "whiten" is INVALID as whitening (experiments fd09df85c5, 7d06b15fe3): the LDA scales each column, which cancels the gain, so only the
    rotation stays. "zca" rotates back after the gain, so the gain has an effect.
    """
    A = other_power(task.condition, task.subject).astype(float)
    value, axis = np.linalg.eigh(A.T @ A / len(A))
    value, axis = value[::-1], axis[:, ::-1]
    p, L = task.params, power(task.X)
    centre, scale = L.mean(0), L.std(0) + 1e-9
    gain = 1 / np.sqrt((1 - p["ridge"]) * value + p["ridge"]) if p["use"] in ("whiten", "zca") else (np.arange(len(value)) >= p["drop"]).astype(float)
    Z, V = (((l - centre) / scale) @ axis * gain for l in (L, power(task.X_test)))
    if p["use"] == "zca":
        Z, V = Z @ axis.T, V @ axis.T
    if p["use"] == "drop":  # the dropped columns are zero
        Z, V = Z[:, p["drop"]:], V[:, p["drop"]:]
    return ShrinkageLDA().fit(Z, task.y).predict_proba(V)


class Head(nn.Module):
    """tokens (batch, channels, patches, d) -> classes"""

    def __init__(self, d, channels, classes, drop=0.5):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Dropout(drop / 2), nn.Linear(d, 16), nn.GELU(), nn.Flatten(), nn.Dropout(drop),
                                 nn.Linear(16 * channels, classes))  # fmt: skip

    def forward(self, z):
        return self.net(z.mean(2))


def train(body, head, X, y, V, classes, p, seed, curve=None, extra=None):
    """Fixed number of epochs; the test trials have no influence. ``curve`` gets a row for each epoch (inner validation only)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW([{"params": body.parameters(), "lr": p["lr"]}, {"params": head.parameters(), "lr": 1e-3}], weight_decay=0.05)
    count = np.bincount(y, minlength=classes)
    weight = torch.tensor(len(y) / classes / np.maximum(count, 1), dtype=torch.float32, device=DEVICE)
    X, V, target = torch.from_numpy(X), torch.from_numpy(V), torch.from_numpy(y).to(DEVICE)

    def scores(A):
        body.eval(), head.eval()
        with torch.no_grad():
            return torch.cat([head(body(a.to(DEVICE).float())) for a in A.split(32)])

    for epoch in range(p["epochs"]):
        body.train(), head.train()
        total = 0.0
        order = rng.permutation(len(y))
        for a in range(0, len(y) - 1, 32):
            rows = torch.from_numpy(order[a : a + 32])
            x = X[rows].to(DEVICE).float()
            if p.get("augment"):
                x = augment(x)
            loss = F.cross_entropy(head(body(x)), target[rows.to(DEVICE)], weight, label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([*body.parameters(), *head.parameters()], 1.0)
            opt.step()
            total += float(loss) * len(rows)
        if curve is not None:
            s, t = scores(V), torch.from_numpy(extra).to(DEVICE)
            curve.append({"epoch": epoch + 1, "train_loss": total / len(y), "val_loss": float(F.cross_entropy(s, t)),
                          "val_accuracy": float((s.argmax(1) == t).float().mean()), "chance": 1 / classes})  # fmt: skip
    return scores(V).softmax(1).cpu().numpy()


class Body(nn.Module):
    """Our encoder with fixed positions; repetitions are averaged."""

    def __init__(self, model, pos):
        super().__init__()
        self.model = model
        self.register_buffer("pos", pos, persistent=False)

    def forward(self, x):  # (batch, repetitions, channels, samples)
        z = self.model(x.flatten(0, 1), self.pos).unflatten(0, x.shape[:2])
        return z.mean(1)


def new_encoder(tag, h, seed):
    model = Encoder(drop=0.2)
    model.load_state_dict(encoder(tag, h, seed).state_dict())
    return model


def tuned(task, curve=None, extra=None):
    """All weights of the encoder and a new head."""
    p, (Z, V) = task.params, (pieces(x, task.condition) for x in (task.X, task.X_test))
    Z, V = (z.reshape(-1, reps, *z.shape[1:]) for z, reps in (Z, V))
    pos = montage(task.condition)[1]
    some = spread(pos, p["channels"])
    Z, V, pos = Z[:, :, some], V[:, :, some], torch.tensor(pos[some], device=DEVICE)
    seed = 100 * task.seed + task.fold
    torch.manual_seed(seed)
    body = Body(new_encoder(p["encoder"], half(task.condition, task.subject), task.seed), pos).to(DEVICE)
    return train(body, Head(128, len(pos), task.classes).to(DEVICE), Z, task.y, V, task.classes, p, seed, curve, extra)


# ---------------------------------------------------------------- foundation models: last block

@cache
def foundation(name, condition, random):
    from src.decoding.pretrained import build

    names = load(condition, DEV[condition][0])[2]["ch_names"]
    torch.manual_seed(0)
    n = {"ds_inner": 600, "bcic": 800, "agu_trad": 400, "agu_game": 400, "coretto": 800}[condition]
    model = build(name, standard_names(names)[1], n)
    if random:  # the same network with new weights
        for m in model.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
    return model.requires_grad_(False).to(DEVICE)


def last_blocks(name, model):
    return (model.encoder.layers if name == "cbramod" else model.transformer.layers)[-1]


class Block(nn.Module):
    def __init__(self, block, name, channels):
        super().__init__()
        self.block, self.name, self.channels = block, name, channels

    def forward(self, x):
        if self.name == "cbramod":
            return self.block(x)
        x = self.block[0](x) + x
        x = self.block[1](x) + x
        return x.unflatten(1, (self.channels, -1))


def block_inputs(X, name, condition, subject, random):
    """Tokens that enter the last block of the frozen network. Each trial alone."""
    from scipy.signal import resample_poly

    model = foundation(name, condition, random)
    block = last_blocks(name, model)
    first = block if name == "cbramod" else block[0]
    columns = montage(condition)[0]

    def compute(x):
        x = x[:, columns] - x[:, columns].mean(-1, keepdims=True)
        x = np.clip(x / x.std((1, 2), keepdims=True), -15, 15) if name == "reve" else x / 100  # as in phase 3
        x = resample_poly(x, 25, 16, axis=-1)
        x = np.pad(x, ((0, 0), (0, 0), (0, -x.shape[-1] % 200)))
        got = []
        hook = first.register_forward_pre_hook(lambda m, a: got.append(a[0].detach()))
        with torch.no_grad():
            model(torch.tensor(x, dtype=torch.float32, device=DEVICE), return_features=True)
        hook.remove()
        return got[0].half().cpu().numpy()

    return cached(X, (name, condition, subject, random), compute, 32)


def last_block(task, curve=None, extra=None):
    """Foundation model: the last block and a new head learn. All earlier blocks are frozen."""
    import copy

    p = task.params
    name, random = p["model"], p["init"] == "random"
    Z, V = (block_inputs(x, name, task.condition, task.subject, random) for x in (task.X, task.X_test))
    model, seed = foundation(name, task.condition, random), 100 * task.seed + task.fold
    channels = len(montage(task.condition)[0])
    block = Block(copy.deepcopy(last_blocks(name, model)), name, channels).requires_grad_(True).to(DEVICE)
    torch.manual_seed(seed)
    head = Head(200 if name == "cbramod" else 512, channels, task.classes).to(DEVICE)
    return train(block, head, Z, task.y, V, task.classes, p, seed, curve, extra)


# ---------------------------------------------------------------- stages

OLD = ["ds_inner", "bcic", "agu_trad", "agu_game", "coretto"]  # the foundation models need 10-20 names: not araya


def score(stage, *names):
    if stage == "zca":
        for ridge in (0.1, 0.5):
            experiment("ssl_spatial_zca", "ssl", spatial, {"use": "zca", "ridge": ridge}, workers=2)
    elif stage == "spatial":
        for p in ({"use": "drop", "drop": 5}, {"use": "drop", "drop": 20}, {"use": "zca", "ridge": 0.1}, {"use": "zca", "ridge": 0.5}):
            experiment("ssl_spatial_" + p["use"], "ssl", spatial, p, workers=2)
    elif stage == "frozen":
        for tag in names:
            for pool in ("chan", "mean"):
                experiment("ssl_frozen", "ssl", frozen, {"encoder": tag, "pool": pool})
    elif stage == "random":  # more draws of the random network: how much does the ablation move by luck?
        for pool in ("chan", "mean"):
            experiment("ssl_frozen", "ssl", frozen, {"encoder": "random", "pool": pool}, seeds=(1, 2))
    elif stage == "tuned":
        for tag in names:
            experiment("ssl_tuned", "ssl", tuned, {"encoder": tag, "lr": 1e-4, "epochs": 10, "channels": 32, "augment": True})
    elif stage == "foundation":
        for name in names:
            for init in ("pretrained", "random"):
                experiment("foundation_last_block", "ssl", last_block, {"model": name, "init": init, "lr": 1e-4, "epochs": 15}, conditions=OLD)


def first_split(condition, subject, params):
    """Training data of fold 0, cut again by task.inner(): the outer test trials are not used."""
    X, meta, info = load(condition, subject)
    y, (rows, _) = meta.label.to_numpy(), folds_of(meta, condition)[0]
    task = Task(condition, subject, 0, 0, X[rows], y[rows], meta.iloc[rows].reset_index(drop=True), None, info, int(y.max()) + 1, params)
    fit, val = task.inner()[0]
    return replace(task, X=task.X[fit], y=task.y[fit], meta=task.meta.iloc[fit].reset_index(drop=True), X_test=task.X[val]), task.y[val]


def curves(*tags):
    """Loss against epoch on an inner split of two people of each set. A diagnosis, not a score."""
    rows = []
    for tag in tags:
        for c in DEV:
            for s in DEV[c][:2]:
                task, truth = first_split(c, s, {"encoder": tag, "lr": 1e-4, "epochs": 30, "channels": 32, "augment": True})
                out = []
                tuned(task, out, truth)
                rows += [{"encoder": tag, "condition": c, "subject": s, **r} for r in out]
        pd.DataFrame(rows).to_csv(CURVES / "ssl_finetune.csv", index=False, float_format="%.5f")


def check():
    """No encoder saw a person that it serves; features of a trial do not depend on the other trials."""
    for path in sorted(CKPT.glob("*.pt")):
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            c = torch.load(path, weights_only=True)
        seen = {tuple(s.split(":")[:2]) for s in c["sources"]}
        served = {(k, str(s)) for k in DEV for s in DEV[k] if half(k, s) == c["half"]}
        allowed = {(k, str(s)) for k in DEV for s in DEV[k]}
        assert not seen & served and all(k == "nm" or (k, s) in allowed for k, s in seen), path
        assert all(half("agu_trad", s) == half("agu_game", s) for s in DEV["agu_trad"])
        print("ok", path.name, len(seen), "sources")
    X = load("coretto", 1)[0][:6]
    both = features(X, "coretto", 1, "random")
    SAVED.clear()
    assert np.allclose(both[2:3], features(X[2:3], "coretto", 1, "random"), atol=1e-3)


def figures(tag):
    """2-D t-SNE without labels. The encoder never saw these people. Each person is centred."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    out = []
    for c in ("coretto", "ds_inner"):
        Z, metas = [], []
        for s in DEV[c]:
            X, meta, _ = load(c, s)
            z = features(X, c, s, tag).reshape(len(X), -1)
            Z.append(z - z.mean(0))
            metas.append(meta[["trial_id", "label"]].assign(condition=c, subject=s))
        xy = TSNE(2, random_state=0).fit_transform(PCA(50, random_state=0).fit_transform(np.concatenate(Z)))
        out.append(pd.concat(metas, ignore_index=True).assign(x=xy[:, 0], y=xy[:, 1]))
    pd.concat(out)[["condition", "subject", "trial_id", "x", "y", "label"]].to_csv(ROOT / "results/phase4/embedding_ssl.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    torch.set_num_threads(2)
    if sys.argv[1] == "store":
        store()
    elif sys.argv[1] == "pretrain":
        for tag in sys.argv[2:]:
            for h in (0, 1):
                pretrain(tag, h, steps=1500 if tag in SHORT else 3000)
    elif sys.argv[1] == "score":
        score(*sys.argv[2:])
    elif sys.argv[1] == "curves":
        curves(*sys.argv[2:])
    elif sys.argv[1] == "check":
        check()
    elif sys.argv[1] == "figures":
        figures(sys.argv[2])
