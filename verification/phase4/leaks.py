"""Check 2: perturbation tests of the three finalists, and labels, windows and duplicates of the new sets against the raw files.
PHASE4_UNLOCK=sealed OMP_NUM_THREADS=1 uv run python verification/phase4/leaks.py perturb|labels|windows . Research prototype. Not a medical device."""

import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import mne
import numpy as np
import pandas as pd
from scipy import signal

from src.phase4 import data, harness, nets
from src.phase4.finalists import FINALISTS

RAW, HERE = ROOT / "data/raw", ROOT / "verification/phase4"


def perturb():
    from sklearn.linear_model import LogisticRegression

    from src.decoding.models import ShrinkageLDA

    nets.CURVES = nets.WEIGHTS = Path(tempfile.mkdtemp())  # keep the project files unchanged
    fitted = []
    for cls in (LogisticRegression, ShrinkageLDA):
        def fit(self, X, y, *a, _old=cls.fit, **k):
            _old(self, X, y, *a, **k)
            fitted.append(np.r_[self.coef_.ravel(), self.intercept_.ravel()])
            return self
        cls.fit = fit
    old_fit = nets.fit

    def net_fit(*a, **k):
        net = old_fit(*a, **k)
        fitted.append(np.concatenate([v.numpy().ravel() for v in net.state_dict().values()]))
        return net

    nets.fit = net_fit
    real, rows = data.load, []
    for name, c, s in (("reference", "areeg", 0), ("reference", "ds_inner", 2), ("riemann16", "areeg", 0), ("riemann16", "ds_inner", 2), ("riemann16", "araya_covert", 4),
                       ("reference", "araya_covert", 4), ("multiscale_net", "ds_inner", 2), ("multiscale_net", "coretto", 2)):  # fmt: skip
        X, meta, info = real(c, s)
        fold = np.full(len(X), -1)
        for f, (_, te) in enumerate(harness_folds(meta, c)):
            fold[te] = f
        te = np.flatnonzero(fold == 1)
        noisy, kept = te[::2], te[1::2]
        rng = np.random.default_rng(3)

        def run(change_x=False, change_y=False):
            fitted.clear()
            Z, m = X.copy(), meta.copy()
            if change_x:
                Z[noisy] = rng.normal(size=Z[noisy].shape) * 1e4
            if change_y:
                m.loc[te, "label"] = rng.permutation(m.label.to_numpy()[te])
            only = list(harness_folds(meta, c))[1:2]  # the split of the true labels, one fold
            harness.folds_of = lambda *_: only
            harness.load = lambda *_: (Z, m, info)
            out = harness._person((FINALISTS[name]["fit_predict"], FINALISTS[name]["params"], c, s, 0, "eeg"))
            assert not out[-1], out[-1]
            return out[4], np.concatenate(fitted)

        P0, F0 = run()
        P1, F1 = run(change_x=True)
        P2, F2 = run(change_y=True)
        rows.append(dict(method=name, condition=c, subject=s, parameters=len(F0), noise_param=np.abs(F0 - F1).max(), noise_kept=np.abs(P0[kept] - P1[kept]).max(),
                         noise_changed=np.abs(P0[noisy] - P1[noisy]).max(), label_param=np.abs(F0 - F2).max(), label_pred=np.abs(P0[te] - P2[te]).max()))  # fmt: skip
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(HERE / "perturbation.csv", index=False)


harness_folds = harness.folds_of


def raw_labels(c, s):
    if c == "areeg":
        out = []
        for d in sorted((RAW / f"ds005262/sub-{s}").glob("ses-*"), key=lambda p: int(p.name[4:])):
            text = next(d.glob("eeg/*.vmrk")).read_text(errors="replace")
            for m in re.finditer(r"^Mk\d+=([^,]*),([^,]*),(\d+),", text, re.M):
                out.append((int(d.name[4:]), m[2].strip().split("/")[-1], int(m[3])))
        t = pd.DataFrame(out, columns=["session", "word", "sample"])
        return t[t.word.isin(data.ARROWS)].reset_index(drop=True), t
    out = []
    for p in sorted((RAW / f"ds007591/sub-{s}").glob(f"ses-*/eeg/*_task-{c[6:]}_*_events.tsv")):
        t = pd.read_csv(p, sep="\t")
        out.append(t[t.trial_type.isin(data.COLOURS)].assign(file=p.name, word=lambda d: d.trial_type))
    return pd.concat(out, ignore_index=True), None


def labels():
    log = pd.read_csv(ROOT / "results/phase4/experiments.csv", keep_default_na=False)
    for name in ("riemann16", "reference"):
        ident = log[(log.family == "final") & (log.people == "sealed") & (log.name == name)].experiment.iloc[0]
        z = np.load(ROOT / f"results/phase4/predictions/{ident}.npz")
        for c, s in [("araya_covert", s) for s in range(4, 10)] + [("areeg", s) for s in range(12)]:
            t, _ = raw_labels(c, s)
            voc = data.COLOURS if c != "areeg" else data.ARROWS
            y = [voc[i] for i in z[f"{c}|{s}|0|y"]]
            w = t.word.tolist()
            # a few trials at the end of a file can be cut, so align the loader's words inside the file's words
            j = 0
            for word in w:
                j += j < len(y) and word == y[j]
            X, meta, _ = data.load(c, s)
            same = len({x.tobytes() for x in X}) == len(X)
            print(name, c, s, "raw words", len(w), "scored", len(y), "equal in order" if w == y else f"subsequence {j == len(y)}", "| meta equal", meta.word.tolist() == y, "| no equal trials", same,
                  "| words", pd.Series(y).value_counts().tolist())  # fmt: skip
    seen = {}
    for s in range(12):
        X, meta, _ = data.load("areeg", s)
        for i, x in enumerate(X):
            seen.setdefault(x[:, 100:400].tobytes(), []).append((s, meta.session[i], i))
    print("areeg trials with equal signals in any person or session:", sum(len(v) > 1 for v in seen.values()))


def windows():
    """Spoken trials: lip-muscle envelope from -8 to +12 s of the marker. ds005262: spacing of the markers and the evoked response."""
    rows = []
    for s in range(1, 10):
        for p in sorted((RAW / f"ds007591/sub-{s}").glob("ses-*/eeg/*_task-overt_*_events.tsv"))[:1]:
            stem = str(p).removesuffix("_events.tsv")
            f = next(Path(stem + "_eeg" + e) for e in (".edf", ".set") if Path(stem + "_eeg" + e).exists())
            raw = mne.io.read_raw(f, preload=False, verbose="error")
            ch = pd.read_csv(stem + "_channels.tsv", sep="\t")
            d = raw.get_data(ch[ch.type.str.upper() == "EMG"].name.tolist())
            fs, on = raw.info["sfreq"], pd.read_csv(p, sep="\t").onset.to_numpy()
            e = np.abs(signal.sosfiltfilt(signal.butter(4, [25, 100], "bandpass", fs=fs, output="sos"), d[::2] - d[1::2], axis=1)).mean(0)
            t = np.arange(-8, 12, 0.25)
            M = np.array([[e[int((o + a) * fs) : int((o + a + 0.25) * fs)].mean() if 0 <= (o + a) * fs < len(e) - fs else np.nan for a in t] for o in on])
            m = np.nanmean(M / np.nanmedian(M, 1, keepdims=True), 0)
            size = lambda a, b: m[(t >= a) & (t < b)].mean()
            inside = (t >= 0) & (t < 6.25) if s > 3 else (t >= -6.25) & (t < 0)
            starts = {a: m[(t >= a) & (t < a + 6.25)].mean() for a in np.arange(-8, 5.6, 0.25)}
            rows.append(dict(subject=s, run=p.name[:60], before=size(-6.25, 0), after=size(0, 6.25), loader_window=m[inside].mean(), best_start=max(starts, key=starts.get)))
            print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    pd.DataFrame(rows).to_csv(HERE / "windows_araya.csv", index=False)
    for s in range(12):
        t, every = raw_labels("areeg", s)
        gap = t.groupby("session")["sample"].diff().dropna() / 250
        X, _, _ = data.load("areeg", s)
        E = np.median(X[:, 5:8] - X[:, 5:8, :1], 0).mean(0)
        amp = np.abs(np.diff(np.r_[0, signal.lfilter(np.ones(4) / 4, 1, E)])) * 128
        print("areeg", s, "gap (250 Hz) median", round(gap.median(), 2), "min", round(gap.min(), 2), "| markers", every.word.value_counts().head(9).to_dict() if s == 0 else "",
              "| posterior evoked: median uV at 0-0.1 s", np.round(np.abs(E[:13]).max(), 1), "0.1-0.5 s", np.round(np.abs(E[13:64]).max(), 1), "peak s", round(np.abs(E[:128]).argmax() / 128, 2))  # fmt: skip


if __name__ == "__main__":
    globals()[sys.argv[1]]()
