"""Replay: later samples cannot change an earlier output; held-out trials only. Practice: symbol balance, EOG/EMG refusal. Evidence on a planted signal."""
import sys, pathlib; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from src.streaming import replay as RP
from src.streaming.recordings import load_participant
from src.neurofeedback.schedule import make_schedule, check_balance
from src.neurofeedback.decoder import eeg_only

for c, ses in (("agu_trad", 1), ("agu_game", 2), ("bcic", 1), ("ds_inner", 1)):
    p = load_participant(c, 1); dec, tot = RP.calibrate(p, "personal")
    assert all(not d.train_ids & d.test_ids for d in dec)
    def go(noise_from=None):
        e = RP.open_replay(p, dec, ses, clock=lambda: 0.0); src, out = e.source, []
        stop = min(p.n_samples[ses], e.trials[-1]["onset"] + int(4.6 * p.sfreq_in)); pos = e.position if e.position is not None else src.first if hasattr(src, "first") else e.started
        rng = np.random.default_rng(0)
        while pos < stop:
            x = np.array(p.read(ses, pos, min(pos + 512, stop)), float)
            if noise_from is not None and pos + x.shape[1] > noise_from: k = max(0, noise_from - pos); x[:, k:] += rng.normal(0, 500, x[:, k:].shape)
            out += [(pos + x.shape[1], m["trial_id"], tuple(m["probabilities"])) for m in e.push(pos, x) if m["type"] == "observation"]; pos += x.shape[1]
        return out
    a = go(); cut = a[len(a) // 2][0]; b = go(cut)
    early = [x for x in a if x[0] <= cut]; assert early == [x for x in b if x[0] <= cut] and a != b
    print(c, "observations", len(a), "unchanged before the cut", len(early), "| app held-out", round(tot["held_out"], 3))
w = max(max(check_balance(make_schedule(s, ["up", "down", "left"][:k])).values()) for s in range(200) for k in (2, 3)); print("symbol or delay predicts word above chance, worst of 400 schedules:", w)
for bad in (("EXG1", "eeg"), ("Cz", "emg"), ("VEOG", "eeg")):
    try: eeg_only([bad[0], "Fz"], [bad[1], "eeg"], [bad[0]]); print("ACCEPTED", bad)
    except ValueError: pass
from src.evidence import run as E
from src.decoding.models import make_decoder
from src.preprocessing.unified import load
for amp in (.35, .5):
    rows = []
    for s in range(1, 16):
        X, m, i = load("bcic", s); m = m.reset_index(drop=True); X = X.astype(float); ch = [i["ch_names"].index(k) for k in i["fixed8"][4:]]; t = np.arange(X.shape[-1]) / 128; rng = np.random.default_rng(s); on = (m.label == 0).to_numpy()
        X[np.ix_(on, ch)] += amp * np.sqrt(2) * X[:, ch].std() * .5 * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6.28, (on.sum(), 1, 1)))
        cfg = [dict(words=[0, 1], band="broad", channels=list(i["fixed8"]), decoder="lda", ch_names=list(i["ch_names"]))] * 5; C, row, seqs, _ = E.make_sequences("bcic", X, m)
        for k, (o, (P, y, q)) in enumerate(E.nested(m, "bcic", cfg, C, row, seqs, make_decoder)):
            rows += [pd.DataFrame(dict(subject=s, fold=k, y=y, arm=a, count=n, decision=d)) for a, (n, d) in E.decide(*o, P)[1].items()]
    g = E.subject_table(pd.concat(rows), E.TIMING["bcic"]).pivot(index="subject", columns="arm", values="score"); d = g.adaptive_matched - g.fixed_matched
    print("planted bcic amp", amp, g[["single", "fixed_count", "adaptive_matched", "fixed_matched"]].mean().round(3).to_dict(), "p", round(wilcoxon(np.round(d, 9), alternative="greater").pvalue, 4))
D = ROOT / "results/phase2/decoding"; per = pd.read_csv(D / "per_subject.csv")
for c in ("ds_inner", "bcic", "agu_trad", "agu_game"):
    h = pd.read_csv(D / f"parts/shuffled__{c}.csv"); h = h[h.arm == "stability"]; g = h.groupby("shuffle").score.mean(); r = per[(per.condition == c) & (per.arm == "stability")].score.mean()
    print(c, "shuffled group mean", round(g.mean(), 4), "sd", round(g.std(), 4), "real", round(r, 4), "p", (1 + (g >= r - 1e-9).sum()) / (1 + len(g)), "inner score after shuffling", round(h.inner_score.mean(), 3), "real inner", round(per[(per.condition == c) & (per.arm == "stability")].inner_score.mean(), 3))
