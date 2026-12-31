"""Folds of all people; corrupted test data must not change any choice, calibration, discount or threshold."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from multiprocessing import Pool
import numpy as np
from src.decoding import personalize as P
from src.decoding.core import outer_folds, inner_folds
from src.decoding.models import make_decoder
from src.evidence import run as E
from src.preprocessing.unified import SUBJECTS, load

def one(job):
    c, s = job
    X, meta, info = load(c, s); meta = meta.reset_index(drop=True); n = 0; cover = np.zeros(len(meta), int)
    for tr, te in outer_folds(meta, c):
        cover[te] += 1; pairs = [(tr, te)] + [(a, b) for a, b in inner_folds(meta, tr, c)]
        for i, (a, b) in enumerate(pairs):
            n += 1
            for k in ("trial_id", "cue_group"): assert not set(meta[k].iloc[a]) & set(meta[k].iloc[b]), (job, k)
            assert not set(a) & set(b) and (i == 0 or not (set(a) | set(b)) & set(te))
            assert meta.label.iloc[b].nunique() == meta.label.nunique()
    assert (cover == 1).all()
    if s > 3: return c, s, n, "folds"
    L = P.log_power(P.band_covariances(X, 128)).astype(float); fixed = P.positions(info, info["fixed8"]); rng = np.random.default_rng(s)
    folds = outer_folds(meta, c); clean = P.analyse(L, meta, c, fixed, folds); moved = 0
    for f, (tr, te) in enumerate(folds):
        B, m = L.copy(), meta.copy(); B[te] = rng.normal(0, 50, B[te].shape); lab = m.label.to_numpy().copy(); lab[te] = rng.permutation(lab[te]); m["label"] = lab
        # analyse this fold only; the tie-break seed uses the fold number, so score the choice with the same seed
        S = P.inner_scores(B, m, tr, c, fixed); assert np.array_equal(S, clean[f]["inner"]) and P.select(S, L.shape[2], [P.SEED, f]) == clean[f]["chosen"]
        el = P.analyse(B, m, c, fixed, [(tr, te)])[0]["electrodes"]
        assert all(np.array_equal(x, y) for a, b in zip(el, clean[f]["electrodes"]) for x, y in zip(a, b))
        moved += 1
    cfg = [{"words": np.sort(meta.label.unique())[:2].tolist(), "band": "broad", "channels": list(info["fixed8"]), "decoder": "lda", "ch_names": list(info["ch_names"])}] * len(folds)
    C, row, seqs, _ = E.make_sequences(c, X, meta)
    ref = [E.fit(*o) for o, _ in E.nested(meta, c, cfg, C, row, seqs, make_decoder)]
    f = 0; te = folds[f][1]; C2 = C.copy(); C2[np.isin(row, te)] *= rng.uniform(.01, 100, (np.isin(row, te).sum(), 1, 1, 1))
    m = meta.copy(); lab = m.label.to_numpy().copy(); lab[te] = rng.permutation(lab[te]); m["label"] = lab
    E.outer_folds = lambda *_: folds  # keep the same split although the test words moved
    got = E.fit(*next(iter(E.nested(m, c, cfg, C2, row, seqs, make_decoder)))[0]); E.outer_folds = outer_folds
    assert got == ref[0], (got, ref[0])
    return c, s, n, f"folds + {moved} corrupted folds + evidence fit"

if __name__ == "__main__":
    with Pool(2) as pool:
        t = pool.map(one, [(c, s) for c in SUBJECTS for s in SUBJECTS[c]], chunksize=1)
    print("people", len(t), "train/test pairs", sum(x[2] for x in t)); print([x for x in t if x[1] <= 3])
