"""Follow-up checks on the movement test. Research prototype.   uv run python -m verification.phase3.movement_extra"""

from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from scipy.stats import wilcoxon
from sklearn.covariance import ledoit_wolf

from src.evaluation.metrics import signed_rank_p
from src.evaluation.phase3_control import load as repo_load
from verification.phase3.movement import EEG, NAMES, OUT, ROOT, approach, held, load_mat, log_bandpower


class Pooled:
    """LDA with one pooled within-class covariance, Ledoit-Wolf on scaled residuals, equal priors."""

    def fit(self, X, y):
        self.c = np.unique(y)
        m = np.array([X[y == c].mean(0) for c in self.c])
        R = X - m[(y == self.c[1]).astype(int)]
        sd = R.std(0)
        self.w = np.linalg.solve(ledoit_wolf(R / sd, assume_centered=True)[0], (m[1] - m[0]) / sd) / sd
        self.b = -self.w @ m.mean(0)
        return self

    def predict(self, X):
        return self.c[(X @ self.w + self.b > 0).astype(int)]


def scores(X, y, day, pair):
    F = log_bandpower(X, 250)
    each = [held(F, y, day, (a, b), Pooled) for a in range(4) for b in range(a + 1, 4)]
    return np.mean(each), held(F, y, day, pair, Pooled)


def person(s):
    raw, y, day = load_mat(s)
    old = pd.read_csv(ROOT / "results/phase3/movement_people.csv").set_index("subject").loc[s]
    pair = [NAMES.index(n) for n in old.pair.split("|")]
    c = raw - raw.mean(-1, keepdims=True)
    e, g = (np.concatenate(list(c[day == 1][:, k]), 1) for k in (slice(22, 25), slice(0, 22)))
    W = np.linalg.lstsq(e.T, g.T, rcond=None)[0]
    clean = c[:, :22] - np.einsum("net,ec->nct", c[:, 22:], W)
    late = load_mat(s, 3.5, 6.0)[0][:, :22]
    out = {"subject": s, "words": "|".join(old.pair.split("|"))}
    # the repo's own array and electrode order, for the exact p of M2
    X, meta, info = repo_load(s)
    r = approach(X, meta.label.to_numpy(), meta.session.to_numpy(), info["ch_names"])[0]
    out |= {"m2": r["adaptive_matched"] - r["fixed_matched"], "approach": r["adaptive"]}
    for name, Z in (("full", raw[:, :22]), ("eog_removed", clean), ("late", late)):
        out["standard_" + name], out["same_pair_" + name] = scores(Z, y, day, pair)
        if name != "full":
            score, cfg, *_ = approach(resample_poly(Z, 64, 125, axis=-1), y, day)
            own = held(log_bandpower(Z, 250), y, day, cfg["words"], Pooled)
            out |= {"approach_" + name: score["adaptive"], "own_pair_standard_" + name: own, "pair_" + name: "|".join(NAMES[w] for w in cfg["words"]) + " " + cfg["band"]}
    return out


if __name__ == "__main__":
    with Pool(8) as pool:
        t = pd.DataFrame(pool.map(person, range(1, 10), chunksize=1))
    t.to_csv(OUT / "movement_extra.csv", index=False, float_format="%.6f")
    print(t.T.to_string())
    print((100 * t.select_dtypes("number").drop(columns="subject").mean()).round(2).to_string())
    print("M2 p, full precision:", signed_rank_p(t.m2, "greater"), t.m2.tolist())
    p = lambda a, b: float(wilcoxon(np.round(t[a] - t[b], 12), alternative="greater").pvalue)
    for n in ("full", "eog_removed", "late"):
        a = "approach" if n == "full" else "approach_" + n
        q = "same_pair_full" if n == "full" else "own_pair_standard_" + n
        for b in ("standard_" + n, q):
            print(f"{a} > {b}: {100 * (t[a] - t[b]).mean():+.2f}, p {p(a, b):.4f}, better {(t[a] > t[b]).sum()}/9")
