"""Audit of the movement test (nm000139). Research prototype. Not a medical device.

    uv run python -m verification.phase3.movement

Own loader from the original .mat files, own band power + scikit-learn LDA. The repo code is used only where named.
"""

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, periodogram, resample_poly, sosfiltfilt
from scipy.stats import wilcoxon
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "verification/phase3"
NAMES = ["left_hand", "right_hand", "feet", "tongue"]
EEG = "Fz FC3 FC1 FCz FC2 FC4 C5 C3 C1 Cz C2 C4 C6 CP3 CP1 CPz CP2 CP4 P1 Pz P2 POz".split()
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 40), "broad": (4, 40)}


def load_mat(subject, start=2.5, stop=6.0):
    """(trials, 25 channels, samples) at 250 Hz, label 0-3, day. Seconds count from the ``trial`` index of the file."""
    X, y, day = [], [], []
    for d, letter in enumerate("TE", 1):
        runs = loadmat(ROOT / f"data/raw/nm000139/sourcedata/A{subject:02d}{letter}.mat", squeeze_me=True, struct_as_record=False)["data"]
        for r in runs:
            if np.size(r.trial) == 0:
                continue
            assert [c.replace(" ", "_") for c in r.classes] == NAMES and r.fs == 250
            for t, label in zip(r.trial, r.y):
                a = int(t) - 1 + round(start * 250)
                X.append(r.X[a : a + round((stop - start) * 250)].T)
                y.append(label - 1)
                day.append(d)
    return np.array(X), np.array(y), np.array(day)


def log_bandpower(X, fs, low=4, high=40):
    f, P = periodogram(X, fs, window="hann", detrend="linear")
    return np.log(P[..., (f >= low) & (f < high)].sum(-1))


def lda():
    return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5]))


def held(F, y, day, pair, model=lda):
    use = np.isin(y, pair)
    tr, te = use & (day == 1), use & (day == 2)
    return balanced_accuracy_score(y[te], model().fit(F[tr], y[tr]).predict(F[te]))


def csp():
    from pyriemann.estimation import Covariances
    from pyriemann.spatialfilters import CSP

    return make_pipeline(Covariances("scm"), CSP(6), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))


def all_pairs(F, y, day, model=lda):
    return np.mean([held(F, y, day, (a, b), model) for a in range(4) for b in range(a + 1, 4)])


def approach(X22, y, day, names=EEG):
    """The repo's frozen approach on my arrays (128 Hz). Returns scores, config, stop-rule parameters and decoder weights."""
    import src.decoding.models as models
    import src.evidence.controls as controls
    from src.decoding.core import band_covariances, log_power
    from src.evidence.run import make_sequences

    fitted, params = [], []
    make, decide = models.make_decoder, controls.decide

    def spy_make(name):
        fitted.append(make(name))
        return fitted[-1]

    def spy_decide(*a):
        p, arms = decide(*a)
        params.append(p)
        return p, arms

    models.make_decoder, controls.decide = spy_make, spy_decide
    try:
        n = np.arange(len(y))
        meta = pd.DataFrame({"session": day, "label": y, "word": [NAMES[i] for i in y], "trial_id": n, "cue_group": n, "order": n})
        C, row, seqs, _ = make_sequences("coretto", X22, meta)
        folds = [(np.flatnonzero(day == 1), np.flatnonzero(day == 2))]
        info = {"ch_names": list(names), "fixed8": None}
        s, (c,) = controls.one_draw(log_power(band_covariances(X22, 128)).astype(float), C, row, seqs, meta, info, "coretto", folds, None)
    finally:
        models.make_decoder, controls.decide = make, decide
    weights = [v for m in fitted for v in vars(m[-1] if hasattr(m, "steps") else m).values() if isinstance(v, np.ndarray)]
    return s, c, params[0], weights


def same(a, b):
    return (a[1] == b[1] and json.dumps(a[2], sort_keys=True) == json.dumps(b[2], sort_keys=True)
            and len(a[3]) == len(b[3]) and all(np.array_equal(u, v) for u, v in zip(a[3], b[3])))  # fmt: skip


def person(s):
    from src.evaluation.phase3_control import load as repo_load

    rng = np.random.default_rng(s)
    old = pd.read_csv(ROOT / "results/phase3/movement_people.csv").set_index("subject").loc[s]
    raw, y, day = load_mat(s)
    X22 = resample_poly(raw[:, :22], 64, 125, axis=-1)
    Xr, meta, info = repo_load(s)
    order = [info["ch_names"].index(c) for c in EEG]  # the two routes store the electrodes in different orders
    out = {"subject": s, "trials_day1": int((day == 1).sum()), "trials_day2": int((day == 2).sum()),
           "labels_equal": bool(np.array_equal(meta.label, y) and np.array_equal(meta.session, day)),
           "max_signal_difference_uV": float(np.abs(Xr[:, order] - X22).max()), "signal_sd_uV": float(X22.std())}  # fmt: skip

    pair = [NAMES.index(n) for n in old.pair.split("|")]
    chosen = [EEG.index(c) for c in old.electrodes.split()]
    broad = log_bandpower(raw[:, :22], 250)
    out |= {"standard": all_pairs(broad, y, day), "standard_same_pair": held(broad, y, day, pair),
            "selected_band_electrodes_same_pair": held(log_bandpower(raw[:, chosen], 250, *BANDS[old.band]), y, day, pair)}  # fmt: skip

    # not planned: the usual decoder for this data set, 8-30 Hz CSP + LDA
    sos = butter(4, [8, 30], "bandpass", fs=250, output="sos")
    B = sosfiltfilt(sos, raw[:, :22] - raw[:, :22].mean(-1, keepdims=True))
    out |= {"csp_all_pairs": all_pairs(B, y, day, csp), "csp_same_pair": held(B, y, day, pair, csp)}

    # controls: eye channels only, before the arrow, after the arrow is off the screen, eye part removed with day 1 weights
    E = raw[:, 22:]
    slow = resample_poly(sosfiltfilt(butter(4, 8, fs=250, output="sos"), E, axis=-1), 1, 25, axis=-1)
    eog_all = np.concatenate([log_bandpower(E, 250, *b) for b in BANDS.values()], 1)
    pre = load_mat(s, 0.0, 2.0)[0]
    late = load_mat(s, 3.5, 6.0)[0]
    out |= {"eog_broad": held(log_bandpower(E, 250), y, day, pair), "eog_all_bands": held(eog_all, y, day, pair),
            "eog_slow_course": held(slow.reshape(len(y), -1), y, day, pair),
            "eog_slow_course_all_pairs": all_pairs(slow.reshape(len(y), -1), y, day),
            "pre_arrow_same_pair": held(log_bandpower(pre[:, :22], 250), y, day, pair)}  # fmt: skip
    centred = raw - raw.mean(-1, keepdims=True)
    e1, g1 = (np.concatenate(list(centred[day == 1][:, k]), 1) for k in (slice(22, 25), slice(0, 22)))
    W = np.linalg.lstsq(e1.T, g1.T, rcond=None)[0]
    clean = centred[:, :22] - np.einsum("net,ec->nct", centred[:, 22:], W)

    real = approach(X22, y, day)
    out |= {"approach": real[0]["adaptive"], "fixed_matched": real[0]["fixed_matched"],
            "same_choices_as_repo": bool(real[1]["words"] == pair and real[1]["band"] == old.band and set(real[1]["channels"]) == set(old.electrodes.split()))}  # fmt: skip
    for name, X in (("late", late[:, :22]), ("eog_removed", clean), ("pre_arrow", pre[:, :22])):
        out["approach_" + name] = approach(resample_poly(X, 64, 125, axis=-1), y, day)[0]["adaptive"]

    # a. perturbation: destroy day 2 completely, then one day 1 change
    two = day == 2
    Xd, yd = X22.copy(), y.copy()
    Xd[two] = rng.normal(0, 1e4, Xd[two].shape)
    yd[two] = rng.permutation(yd[two])
    broken = approach(Xd, yd, day)
    Xo = X22.copy()
    Xo[~two] = Xo[~two] * rng.uniform(0.2, 5, (int((~two).sum()), 22, 1))
    changed = approach(Xo, y, day)
    out |= {"day2_destroyed_all_identical": same(real, broken), "day2_destroyed_score": broken[0]["adaptive"],
            "day1_changed_identical": same(real, changed), "arrays_compared": len(real[3])}  # fmt: skip

    # window check without a decoder: |evoked| at POz from the trial index, and hand laterality of 8-13 Hz (C3 minus C4)
    long, _, _ = load_mat(s, 0.0, 6.0)
    evoked = long[:, EEG.index("POz")] - long[:, EEG.index("POz"), 450:500].mean(-1, keepdims=True)
    side = {}
    for w in np.arange(0, 6, 0.5):
        a = round(w * 250)
        p = log_bandpower(long[..., a : a + 125], 250, 8, 13)
        d = p[:, EEG.index("C3")] - p[:, EEG.index("C4")]
        side[f"{w:.1f}"] = float(d[y == 0].mean() - d[y == 1].mean())
    return out, evoked.mean(0), side


def main():
    with Pool(8) as pool:
        parts = pool.map(person, range(1, 10), chunksize=1)
    t = pd.DataFrame([p[0] for p in parts])
    t.to_csv(OUT / "movement_audit.csv", index=False, float_format="%.5f")
    old = pd.read_csv(ROOT / "results/phase3/movement_people.csv")
    pd.set_option("display.width", 250, "display.max_columns", 50)
    print(t.T.to_string())
    print("\nmeans\n", (100 * t.drop(columns=["subject"]).select_dtypes("number").mean()).round(2).to_string())
    print("max |approach - repo|, |standard - repo|, |same pair - repo|:",
          *(float(np.abs(t[c] - old[c]).max().round(5)) for c in ("approach", "standard", "standard_same_pair")))  # fmt: skip
    test = lambda a, b: float(wilcoxon(np.round(a - b, 12), alternative="greater").pvalue)
    for a, b in (("approach", "standard"), ("approach", "standard_same_pair"), ("approach", "selected_band_electrodes_same_pair"),
                 ("selected_band_electrodes_same_pair", "standard_same_pair"), ("approach", "csp_same_pair"), ("csp_same_pair", "approach"),
                 ("approach", "eog_slow_course"), ("approach", "eog_all_bands"), ("standard_same_pair", "standard")):  # fmt: skip
        print(f"{a} > {b}: {100 * (t[a] - t[b]).mean():+.2f} points, one-sided p {test(t[a], t[b]):.4f}, better {(t[a] > t[b]).sum()}/9")
    for c in ("eog_broad", "eog_all_bands", "eog_slow_course", "pre_arrow_same_pair", "approach_pre_arrow"):
        print(f"{c} > 0.5: p {test(t[c], 0.5):.4f}")
    m = np.mean([p[1] for p in parts], 0)
    noise = np.abs(m[375:500]).max()
    print("mean response at POz: largest |uV| in 1.5-2.0 s:", noise.round(2), "| 2.0-3.0 s:", np.abs(m[500:750]).max().round(2),
          "| first sample > 2 x noise after 2 s:", 2 + float(np.argmax(np.abs(m[500:]) > 2 * noise)) / 250, "s")  # fmt: skip
    print("mean response at POz by 0.25 s, mean |uV|:", [round(float(np.abs(m[i : i + 62]).mean()), 2) for i in range(0, 1488, 62)])
    print("8-13 Hz C3-C4, left minus right hand, by start second:", pd.DataFrame([p[2] for p in parts]).mean().round(3).to_dict())


if __name__ == "__main__":
    main()
