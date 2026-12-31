"""Own search for shared samples in the nm000113 EDF files, compared with bcic_cue_groups.csv; and a test on the REAL gaps."""
import sys, pathlib; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import mne, numpy as np, pandas as pd
from src.preprocessing import cue_groups as G
T = 795
def raw(s):
    X, w, r, st = [], [], [], []
    for k in range(3):
        b = ROOT / f"data/raw/nm000113/sub-{s:02d}/eeg/sub-{s:02d}_task-imaginedSpeech_run-{k:02d}"
        e = mne.io.read_raw_edf(f"{b}_eeg.edf", preload=True, verbose="error"); v = pd.read_csv(f"{b}_events.tsv", sep="\t", encoding="utf-8-sig")
        d = e.get_data() * 1e6; st += [np.array([np.diff(np.unique(c)).min() for c in d])] * len(v)
        X += [d[:, a:a + T] for a in v["sample"]]; w += list(v.trial_type); r += [k] * len(v)
    return np.stack(X), np.array(w), np.array(r), np.stack(st)
def links(X, step):
    """(i, j, lag): the start of epoch j equals epoch i from lag on, in all 64 channels, to one EDF step of each channel."""
    out = []; F = X.astype(np.float32); probe = [0, 13, 26, 39, 52, 63]
    for j in range(len(X)):
        c = np.ones((len(X), T), bool)
        for ch in probe: c &= abs(F[:, ch] - F[j, ch, 0]) <= (step[:, ch, None] + step[j, ch]) * 1.01
        c[j] = False; c[:, T - 5:] = False
        for i, lag in np.argwhere(c):
            if (abs(X[i, :, lag:] - X[j, :, :T - lag]).max(1) <= (step[i] + step[j]) * 1.01).all(): out.append((i, j, lag))
    return out
table = pd.read_csv(ROOT / "results/phase2/bcic_cue_groups.csv"); rows, lags = [], []
for s in map(int, sys.argv[1:] or range(1, 16)):
    X, w, r, step = raw(s); L = links(X, step); t = table[table.subject == s].reset_index(drop=True)
    theirs = {(int(a), int(b)) for a, b in t[t.evidence == "exact"][["previous_epoch", "epoch"]].to_numpy()}
    mine = {(i, j) for i, j, _ in L}; lags += [l for *_, l in L]; g, ch = t.cue_group.to_numpy(), t.chain.to_numpy()
    # REAL gaps: keep the exact links, join the rest without any use of the word, then ask how often the word agrees
    n = len(X); d0 = G.edge_distance(X, np.arange(n), np.full(n, T), np.arange(n))
    ex = sorted(mine); after = G.assemble(n, ex, d0, np.zeros(n, int))[0]
    inf = [(i, j) for i, j in after.items() if (i, j) not in mine]; strong = [(i, j) for i, j in inf if d0[i, j] < G.STRONG]
    real = t[t.evidence == "inferred"].edge_distance; hid = d0[[i for i, _ in ex], [j for _, j in ex]]
    hidden_cut = []
    rng = np.random.default_rng(s); stop = np.full(n, T)
    for i, j, l in L: stop[i] = l - rng.integers(1, 26)
    dh = G.edge_distance(X, np.arange(n), stop, np.arange(n)); hidden_cut = [dh[i, j] for i, j, _ in L]
    rows.append(dict(s=s, mine=len(mine), theirs=len(theirs), same=len(mine & theirs), cross=sum(r[i] != r[j] for i, j in mine), same_word=np.mean([w[i] == w[j] for i, j in mine]).round(3),
      split_by_group=sum(g[i] != g[j] for i, j in mine), split_by_chain=sum(ch[i] != ch[j] for i, j in mine),
      real_gap=len(inf), real_strong=len(strong), real_strong_same_word=sum(w[i] == w[j] for i, j in strong),
      strong_split_by_group=sum(g[i] != g[j] for i, j in strong),
      real_med=real.median(), real_q90=real.quantile(.9), hid_med=np.median(hidden_cut), hid_q90=np.quantile(hidden_cut, .9), low=(t.confidence == "low").sum(), chain4=(t.chain_length == 4).mean(), merged=t.merged.mean().round(3), biggest=t.cue_group.value_counts().max()))
f = pd.DataFrame(rows); print(f.round(2).to_string(index=False)); print(f.sum(numeric_only=True)[["mine", "theirs", "same", "cross", "split_by_group", "real_gap", "real_strong", "real_strong_same_word", "strong_split_by_group", "low"]].to_dict())
print("start to start (s) of exact links: quantiles", np.quantile(np.array(lags) / 256, [0, .05, .25, .5, .75, .95, 1]).round(3), "share of links that can be exact if uniform 2.8-3.2:", round((T / 256 - 2.8) / .4, 3))
