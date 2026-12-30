"""Word orders, eye-electrode signs, timing and counts quoted in dataset.md, and how far a cue response reaches into the
later windows. No classifier is trained on recordings here: the classifier part uses simulated noise only."""
import sys; sys.path.insert(0, "/Users/arjun/Documents/mitthink/verification"); sys.path.insert(1, "/Users/arjun/Documents/mitthink")
from check_raw import *
import mne
from collections import defaultdict
from scipy.signal import fftconvolve
from scipy import stats
T = pd.read_csv(D / "events.csv", keep_default_na=False, na_values={"action": "", "relax": ""})
o = defaultdict(list)
for k, g in T.groupby(["subject", "session", "run"]): o[tuple(g.label)].append(tuple(map(int, k)))
same = [v for v in o.values() if len(v) > 1]; pairs = defaultdict(list)
for v in same: pairs[tuple(sorted(x[0] for x in v))].append([x[1:] for x in v])
for k, v in pairs.items(): print("same word order:", k, len(v), "runs; same session and run number:", all(a == b for a, b in v), v if len(v) < 10 else "")
# partly equal orders: longest agreement by position between any two participants
runs = {tuple(map(int, k)): g.label.to_numpy() for k, g in T.groupby(["subject", "session", "run"])}; best = []
for a in runs:
    for b in runs:
        if a[0] < b[0] and a[1:] == b[1:] and (a[0], b[0]) not in ((5, 9), (4, 6)):
            n = min(len(runs[a]), len(runs[b])); best.append(((runs[a][:n] == runs[b][:n]).mean(), a, b))
print("other pairs, same session/run, highest position agreement", max(best), "mean %.3f" % np.mean([q[0] for q in best]))
bal = T.groupby(["subject", "session", "run"]).label.value_counts().unstack(); print("every run balanced over words:", (bal.nunique(axis=1) == 1).all(), "| first words of runs", np.bincount([r[0] for r in runs.values()]))
print("counts", T.groupby("condition").size().to_dict(), "emg flags", T[T.emg_flag_authors].groupby("condition").size().to_dict() if T.emg_flag_authors.dtype == bool else T[T.emg_flag_authors.astype(str) == "True"].groupby("condition").size().to_dict(), "bad_flag", T[T.bad_flag.astype(str) == "True"].groupby("condition").size().to_dict())
ok = T.onset_repaired.astype(str) == "False"
for c in ("cue", "action", "relax"): q = ((T[c].astype(float) - T.onset) / 1024)[ok].dropna(); print(c, "%.3f %.3f %.3f" % (q.min(), q.median(), q.max()), end=" | ")
print()
print("eye signs from raw BDF: blink average of EXG6-EXG5 at Fpz peaks; slope of (EXG3-EXG4) on (C7-D7) after removing C17; mean gaze shift right minus left cue, visualized+pronounced")
bp = signal.butter(2, (.5, 10), "band", fs=128, output="sos")
from src.preprocessing.loader import HEOG_SIGN, VEOG_SIGN
for sub in range(1, 11):
    v, h, w = [], [], []
    for ses in (1, 2, 3):
        b = Bdf(sub, ses); g = {}
        for n in ("EXG3", "EXG4", "EXG5", "EXG6", "C17", "C7", "D7", "EXG1", "EXG2"):
            y = b.uv(n); y = y[: len(y) // 8 * 8].reshape(-1, 8).mean(1); g[n] = signal.sosfiltfilt(bp, y - y.mean())
        r = (g["EXG1"] + g["EXG2"]) / 2; f = g["C17"] - r; t = T[(T.subject == sub) & (T.session == ses)]
        pk, _ = signal.find_peaks(f, height=max(60, 5 * np.median(abs(f)) / .67), distance=40); ve = g["EXG6"] - g["EXG5"]; v.append((ve[pk].mean() / f[pk].mean(), len(pk)))
        he, sc = g["EXG3"] - g["EXG4"], g["C7"] - g["D7"]; mask = np.zeros(len(f), bool); mask[int(t.onset.min() / 8):int(t.onset.max() / 8)] = 1; mask &= (abs(he) < 300) & (abs(sc) < 300)
        X = np.c_[sc, f][mask]; h.append(np.corrcoef(he[mask] - X[:, 1] * (X[:, 1] @ he[mask]) / (X[:, 1] @ X[:, 1]), sc[mask] - X[:, 1] * (X[:, 1] @ sc[mask]) / (X[:, 1] @ X[:, 1]))[0, 1])
        t = t[t.condition != "inner"]; k = (t.onset.to_numpy() // 8)[:, None]; a = he[k + np.arange(90, 180)].mean(1) - he[k + np.arange(0, 64)].mean(1); a = np.clip(a, -200, 200); w += [(a[t.label == 2]), (a[t.label == 3])]
    R_, L_ = np.concatenate(w[::2]), np.concatenate(w[1::2]); gz = R_.mean() - L_.mean()
    print(sub, "VEOG", [f"{q[0]:.2f} (n={q[1]})" for q in v], "HEOG r", np.round(h, 2), "gaze R-L %.1f uV p=%.3f" % (gz, stats.mannwhitneyu(R_, L_).pvalue), "| agree:", all(np.sign(q[0]) == VEOG_SIGN[sub] for q in v), (np.sign(h) == HEOG_SIGN[sub]).tolist(), np.sign(gz) == HEOG_SIGN[sub])

# Aftermath of a response that exists ONLY while the triangle is shown
from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(0); fs = 128; H = mne.filter.create_filter(None, fs, .5, 40, verbose="error")
sosH = signal.butter(2, .5, "high", fs=fs, output="sos")
def sim(amp, filt, nses=6, ntr=80, nch=8):
    XX, yy, gg = [], [], []
    top = np.random.default_rng(9).normal(size=(4, nch)); top /= abs(top).max(1, keepdims=True)
    for s in range(nses):
        n = int(6.5 * fs) * ntr + 20 * fs; f = np.fft.rfftfreq(n, 1 / fs); f[0] = f[1]
        e = np.fft.irfft(np.fft.rfft(rng.normal(size=(nch, n))) / np.sqrt(f), n); e *= 10 / e.std()
        y = rng.permutation(np.arange(ntr) % 4); on = 10 * fs + np.arange(ntr) * int(6.5 * fs)
        for i, q in zip(on, y): e[:, i + int(.55 * fs): i + int(1.08 * fs)] += amp * top[q][:, None]
        e = fftconvolve(e, H[None], "same", axes=1) if filt == "model" else signal.sosfilt(sosH, e) if filt == "causal" else e
        XX.append(e[:, on[:, None] + np.arange(-fs, round(3.5 * fs))].transpose(1, 0, 2)); yy.append(y); gg += [s] * ntr
    return np.concatenate(XX), np.concatenate(yy), np.array(gg)
win = dict(precue=(0, 1.5), late_action=(2.5, 4.5), after_2s=(3, 4.5))
from sklearn.metrics import balanced_accuracy_score
for amp in (5, 10, 20):
    for filt in ("none", "model", "causal"):
        out = {k: [] for k in win}
        for rep in range(4):
            X, y, g = sim(amp, filt)
            for k, (a, b) in win.items():
                F = X[:, :, int(a * fs):int(b * fs)]; F = F[..., : F.shape[2] // 32 * 32].reshape(len(F), 8, -1, 32).mean(-1).reshape(len(F), -1)
                p = np.zeros(len(y), int)
                for s in np.unique(g): p[g == s] = make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=500)).fit(F[g != s], y[g != s]).predict(F[g == s])
                out[k].append(balanced_accuracy_score(y, p))
        print(f"simulated cue-only response {amp} uV, 10 uV noise, filter {filt}:", {k: round(np.mean(v), 3) for k, v in out.items()})
from src.models.classical import bandpower_lr, log_bandpower, tuned_logreg
print("same simulation, model filter: bandpower_lr of the project, signed logistic regression, EEGNet (cpu, 1 repeat)")
from src.training import deep; import torch; torch.set_num_threads(2)
for amp in (5, 10):
    X, y, g = sim(amp, "model", nses=6); X = X.astype(np.float32)
    for k, a in (("late_action from 1.5 s", 2.5), ("from 2.0 s", 3.0), ("from 2.5 s", 3.5)):
        W = X[:, :, int(a * fs):]; F = log_bandpower(W, 128.0); p = np.zeros(len(y), int); q = p.copy(); Fs = W[..., : W.shape[2] // 32 * 32].reshape(len(W), 8, -1, 32).mean(-1).reshape(len(W), -1)
        for s in np.unique(g):
            p[g == s] = tuned_logreg(5).fit(F[g != s], y[g != s], groups=g[g != s]).predict(F[g == s]); q[g == s] = make_pipeline(StandardScaler(), LogisticRegression(C=.01)).fit(Fs[g != s], y[g != s]).predict(Fs[g == s])
        net, st, _ = deep.fit("eegnet", W, y, np.flatnonzero(g < 4), np.flatnonzero(g == 4), 0, "cpu", 16, 40, 10); e = deep.predict_proba(net, st, W[g == 5], "cpu").argmax(1)
        print(f"  {amp} uV {k}: bandpower_lr {balanced_accuracy_score(y, p):.3f}, signed {balanced_accuracy_score(y, q):.3f}, eegnet {balanced_accuracy_score(y[g == 5], e):.3f}")
x = np.zeros(30 * fs); x[15 * fs + int(.55 * fs):15 * fs + int(1.08 * fs)] = 1; yy = fftconvolve(x, H, "same"); yc = signal.sosfilt(sosH, x)
print("unit pulse 0.55-1.08 s, value left at", {t: (round(float(yy[int((15 + t) * fs)]), 3), round(float(yc[int((15 + t) * fs)]), 3)) for t in (1.5, 2, 2.5, 3)}, "(model, causal)")
