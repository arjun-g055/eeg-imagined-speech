"""nm000174 raw events: word order, spacing, end of windows, causal filter, impulse response; positive decoder check."""
import sys, pathlib; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from src.preprocessing.unified import load, filter_agu, read_agu
from src.decoding.core import band_covariances
W = {"agu_trad": 1, "agu_game": 2}
for c, ses in W.items():
    seq, gap, long, after, names = [], [], [], [], set()
    for s in range(1, 16):
        e = pd.read_csv(ROOT / f"data/raw/nm000174/sub-{s}/ses-{ses}/eeg/sub-{s}_ses-{ses}_task-imagery_run-0_events.tsv", sep="\t", encoding="utf-8-sig")
        names |= set(e.trial_type); k = e[e.trial_type.isin(["avanzar", "retroceder", "derecha", "izquierda"])].reset_index(drop=True).iloc[:120]
        seq.append(tuple(k.trial_type)); d = np.diff(k.onset); (gap if c == "agu_trad" else long).extend(d if c == "agu_game" else d[np.arange(119) % 3 != 2])
        if c == "agu_trad": long.extend(d[2::3])
        m = load(c, s)[1]; assert tuple(m.word) == seq[-1]
        t = e.onset.to_numpy(); after += [(t[t > o + 1e-6] - o).min() for o in k.onset if (t > o + 1e-6).any()]
    print(c, "distinct word orders", len(set(seq)), "| event names", sorted(names)[:12], "| rep gap min/med/max", np.quantile(gap, [0, .5, 1]).round(3) if gap else "-",
          "| between cues min/med/max", np.quantile(long, [0, .5, 1]).round(3), "| next event of any kind, min", round(min(after), 3))
    X, m, i = load(c, 1); print("   window", i["times"][0], i["times"][-1], X.shape, m.word.value_counts().to_dict())
    d, n, sf, ev = read_agu(c, 1); a = filter_agu(d[:, :60000], sf); b = d[:, :60000].copy(); b[:, 30000:] += 1e4; b = filter_agu(b, sf)
    print("   a change after sample 30000 changes earlier output by", abs(a[:, :30000] - b[:, :30000]).max())
imp = np.zeros((1, 5000)); imp[0, 1000] = 1; h = filter_agu(imp, 500.0)[0]; e = np.cumsum(h**2) / (h**2).sum()
print("impulse: ms to 50/95/99 % energy", [int((np.searchsorted(e, q) - 1000) * 2) for q in (.5, .95, .99)])
st = np.zeros((1, 5000)); st[0, 1000:] = 1; h = filter_agu(st, 500.0)[0]; print("step (blink-like) left after 0.2/0.5/1.0/1.4 s", [round(float(h[1000 + int(x * 500)]), 3) for x in (.2, .5, 1, 1.4)])
