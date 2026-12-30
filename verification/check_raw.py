"""Rebuild labels, onsets and epochs from the BDF files with an own BDF reader (no MNE, no project code) and compare with
data/derived. Labels and onsets: all 30 sessions. Signals: the sessions named on the command line, default 4 of them."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import signal
R = Path("/Users/arjun/Documents/mitthink"); D = R / "data/derived"

class Bdf:
    def __init__(s, sub, ses):
        p = R / f"data/raw/ds003626/sub-{sub:02d}/ses-{ses:02d}/eeg/sub-{sub:02d}_ses-{ses:02d}_task-innerspeech_eeg.bdf"
        b = open(p, "rb").read(256)
        head, s.nrec, dur, ns = int(b[184:192]), int(b[236:244]), float(b[244:252]), int(b[252:256])
        h = open(p, "rb").read(head)[256:]
        col = lambda start, w: [h[ns * start + i * w : ns * start + (i + 1) * w].decode("latin1").strip() for i in range(ns)]
        s.names, s.unit = col(0, 16), col(96, 8)
        pmin, pmax, dmin, dmax = (np.array(col(k, 8), float) for k in (104, 112, 120, 128))
        s.n = int(col(216, 8)[0]); s.fs = s.n / dur
        s.gain = (pmax - pmin) / (dmax - dmin)
        a = np.memmap(p, np.uint8, "r", offset=head); k = len(a) // (ns * s.n * 3); s.m = a[: k * ns * s.n * 3].reshape(k, ns, s.n, 3)
        assert len(s.m) in (s.nrec, s.nrec - 1)  # sub-01 ses-03 lacks the last 1,803 bytes
    def raw(s, name):
        x = np.asarray(s.m[:, s.names.index(name)]).reshape(-1, 3).astype(np.int32)
        return x[:, 0] | x[:, 1] << 8 | x[:, 2] << 16
    def uv(s, name):
        i = s.names.index(name); assert s.unit[i] in ("uV", "\xb5V"), s.unit[i]
        x = s.raw(name); x = np.where(x >= 1 << 23, x - (1 << 24), x)
        return x * s.gain[i]

def triggers(b):
    c = b.raw("Status") & 0xFFFF
    at = np.flatnonzero(np.diff(c, prepend=0) != 0); at = at[c[at] != 0]
    return at, c[at]

def trials(b):
    at, code = triggers(b); out, run, cond = [], 0, -1
    for i, k in enumerate(code):
        if k == 15: run += 1
        elif k in (21, 22, 23): cond = k - 21
        elif 31 <= k <= 34:
            prev = [j for j in range(max(0, i - 3), i) if code[j] == 42 and at[i] - at[j] < 1024]
            out.append((at[i], k - 31, cond, run, at[prev[-1]] if prev else -1))
    return pd.DataFrame(out, columns="cue label cond run onset".split())

if __name__ == "__main__":
    T = pd.read_csv(D / "events.csv", keep_default_na=False)
    names = ["pronounced", "inner", "visualized"]; tot = dict(trials=0, nocue=0, noonset=0, label=0, cond=0, run=0, onset=0)
    for sub in range(1, 11):
        for ses in (1, 2, 3):
            b = Bdf(sub, ses); m = trials(b); t = T[(T.subject == sub) & (T.session == ses)].reset_index(drop=True)
            assert b.fs == 1024 and b.names[:128] == [f"{k}{i}" for k in "ABCD" for i in range(1, 33)], "channel order"
            tot["trials"] += len(t); used = set()
            for _, r in t.iterrows():
                j = int(np.argmin(abs(m.cue - r.cue)))
                if abs(m.cue[j] - r.cue) > 2: tot["nocue"] += 1; continue
                used.add(j); q = m.loc[j]
                if q.label != r.label: tot["label"] += 1; print("label", r.trial_id)
                if names[q.cond] != r.condition:
                    tot["cond"] += 1; last = (sub, ses, r.run)
                if q.run != r.run: tot["run"] += 1; print("run", r.trial_id, q.run, r.run)
                if q.onset < 0: tot["noonset"] += 1
                elif abs(q.onset - r.onset) > 0: tot["onset"] += 1; print("onset", r.trial_id, q.onset, r.onset)
            if len(used) != len(m): print("cue triggers not in the table", sub, ses, len(m) - len(used))
    print(tot, "condition differs only in", last)

    pick = [(3, 1), (6, 2), (8, 1), (10, 3)]
    ch = ["A1", "A32", "B16", "B29", "C17", "C21", "D7", "D23", "D32"]; ex = [f"EXG{i}" for i in range(3, 9)]
    hp = signal.butter(2, .5, "high", fs=1024, output="sos"); lp = signal.butter(4, 45, fs=1024, output="sos")
    no = signal.tf2sos(*signal.iirnotch(50, 30, fs=1024)); ch2 = signal.cheby2(8, 60, 60, fs=1024, output="sos")
    for sub, ses in pick:
        b = Bdf(sub, ses); t = T[(T.subject == sub) & (T.session == ses)].reset_index(drop=True)
        ref = (b.uv("EXG1") + b.uv("EXG2")) / 2
        z = {c: np.load(D / c / f"sub-{sub:02d}_ses-{ses:02d}.npz") for c in ("model", "causal", "broad")}
        assert all((z[c]["trial_id"] == t.trial_id.to_numpy()).all() for c in z)
        res = {c: [] for c in z}; E = {c: (z[c]["eeg"], z[c]["exg"]) for c in z}
        for n in ch + ex:
            x = b.uv(n) - ref
            y0 = signal.sosfiltfilt(lp, signal.sosfiltfilt(hp, signal.sosfiltfilt(no, x)))
            yb = signal.sosfiltfilt(signal.butter(4, 105, fs=1024, output="sos"), signal.sosfiltfilt(hp, signal.sosfiltfilt(no, signal.sosfiltfilt(signal.tf2sos(*signal.iirnotch(100, 30, fs=1024)), x))))
            yc = x - 0
            for s in (hp, no, ch2): yc = signal.sosfilt(s, yc, zi=signal.sosfilt_zi(s) * yc[0])[0]
            for c, y, fs in (("model", y0, 128), ("causal", yc, 128), ("broad", yb, 256)):
                step = 1024 // fs; on = t.onset.to_numpy()
                if c == "causal": on = np.round(on / 8).astype(int) * 8
                d = (E[c][0][:, b.names.index(n)] if n[0] != "E" or n[1] != "X" else E[c][1][:, ex.index(n)]).astype(float)
                k = np.arange(-fs, round(4.5 * fs)) * step; best = []
                for lag in range(-16, 17, 2 if c != "causal" else 8):
                    m = y[on[:, None] + k + lag]; best.append((np.corrcoef(m.ravel(), d.ravel())[0, 1], lag, (m * d).sum() / (m * m).sum(), abs(m - d).max()))
                res[c].append(max(best))
        for c, r in res.items():
            r = np.array(r); print(f"sub-{sub:02d} ses-{ses:02d} {c}: min r {r[:,0].min():.4f}, best lag raw samples {sorted(set(r[:,1].astype(int)))}, slope {r[:,2].min():.3f}-{r[:,2].max():.3f}, max |diff| {r[:,3].max():.3g} uV; {E[c][0].shape} times {z[c]['times'][0]:.4f}..{z[c]['times'][-1]:.4f}")
