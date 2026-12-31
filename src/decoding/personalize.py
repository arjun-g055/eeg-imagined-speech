"""Personal selection of words, band and electrodes (documentation/phase2/plan.md, sections 4 and 7).

    uv run python -m src.decoding.personalize main ds_inner         # arms, ablations, held-out grid, selected.json
    uv run python -m src.decoding.personalize controls ds_inner     # other windows and electrode groups
    uv run python -m src.decoding.personalize shuffled ds_inner     # words shuffled between cue groups, all steps repeated
    uv run python -m src.decoding.personalize shift agu_trad        # plan, amendment 1: the word sequence moved in a circle
    uv run python -m src.decoding.personalize transfer              # train on one nm000174 paradigm, test on the other
    uv run python -m src.decoding.personalize summary               # per_subject, summary, controls, selected.json

``select`` gets rows of the outer training set only. Each inner score is a table (pairs, bands, electrode choices).
"""

import json
import platform
import subprocess
import sys
from functools import partial
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from src.decoding.core import BANDS, assert_no_leak, band_covariances, grouped_folds, inner_folds, log_power, outer_folds
from src.decoding.models import lda_fit

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/phase2/decoding"
BAND_NAMES, KS = list(BANDS), (4, 8, 16, "all", "fixed8")  # fixed8 is scored but is never part of the selection grid
GRID = 4  # the first four entries of KS
BROAD, ALL, FIXED8 = BAND_NAMES.index("broad"), 3, 4
SHUFFLES, SHIFTS, SEED, PROCESSES = 100, 20, 0, 4
TERMS = {"stability": (1, 1, 1), "no_sd": (0, 1, 1), "no_cost": (1, 0, 1), "no_electrodes": (1, 1, 0)}


def rank_channels(X, y):
    """Channels by falling F value between two words. X (bands, n, ch), training rows only."""
    a, b = X[:, y == 0], X[:, y == 1]
    within = a.var(1) * a.shape[1] + b.var(1) * b.shape[1]
    return np.argsort(-((a.mean(1) - b.mean(1)) ** 2) / (within + 1e-12), axis=1, kind="stable")


def fit_grid(X, y, fixed):
    """One LDA for each band and electrode choice: [(electrodes (bands, k), W (bands, k), b (bands,))] in the order of KS."""
    n_bands, _, n_ch = X.shape
    order = rank_channels(X, y)
    out = []
    for k in KS:
        if k == "fixed8" and fixed is None:
            continue
        idx = np.tile(fixed, (n_bands, 1)) if k == "fixed8" else order[:, : n_ch if k == "all" else min(k, n_ch)]
        W, b = lda_fit(np.take_along_axis(X, idx[:, None], 2), y, 2)
        out.append((idx, W[:, 1] - W[:, 0], b[:, 1] - b[:, 0]))
    return out


def decide(models, X):
    """Log odds of the second word: (choices, bands, n)."""
    return np.stack([(np.take_along_axis(X, i[:, None], 2) @ w[..., None])[..., 0] + b[:, None] for i, w, b in models])


def score(z, y):
    """Balanced accuracy over the last axis."""
    return ((z[..., y == 1] > 0).mean(-1) + (z[..., y == 0] <= 0).mean(-1)) / 2


def take(L, label, rows, pair):
    rows = rows[np.isin(label[rows], pair)]
    return rows, L[rows].transpose(1, 0, 2), (label[rows] == pair[1]).astype(int)


def pairs_of(label):
    return list(combinations(np.unique(label).tolist(), 2))


def half_of(meta, rows):
    """Every second cue group of each word, in recorded order: half of the calibration data."""
    keep = []
    for _, g in meta.iloc[rows].groupby("label"):
        keep += g.sort_values("order").cue_group.drop_duplicates().tolist()[::2]
    return rows[np.isin(meta.cue_group.to_numpy()[rows], keep)]


def inner_scores(L, meta, train, condition, fixed):
    """Inner balanced accuracy (inner folds, full or half training, pairs, bands, choices). Reads rows in ``train`` only."""
    label = meta.label.to_numpy()
    pairs = pairs_of(label)
    out = []
    for fit_rows, val in inner_folds(meta, train, condition):
        assert_no_leak(meta, fit_rows, val)
        out.append([])
        for rows in (fit_rows, half_of(meta, fit_rows)):
            table = []
            for pair in pairs:
                _, X, y = take(L, label, rows, pair)
                _, V, v = take(L, label, val, pair)
                table.append(score(decide(fit_grid(X, y, fixed), V), v).T)
            out[-1].append(table)
    return np.array(out)


def selection_scores(S, n_ch):
    """{arm: (pairs, bands, 4)} from the inner scores of one outer training set (plan section 4)."""
    S = S[..., :GRID]
    mean, half = S[:, 0].mean(0), S[:, 1].mean(0)
    sd = S[:, 0].std(0, ddof=1)
    cost = np.maximum(0, mean - half)
    electrodes = np.log2(np.minimum([4, 8, 16, n_ch], n_ch) / 4)
    out = {a: mean - 0.5 * s * sd - 0.25 * c * cost - 0.005 * e * electrodes for a, (s, c, e) in TERMS.items()}
    return {"peak": mean, **out}


def select(S, n_ch, seed):
    """{arm: (pair, band, choice)}. Equal scores are common in small folds: a seeded draw breaks them."""
    noise = np.random.default_rng(seed).random(S.shape[2:4] + (GRID,)) * 1e-9
    return {a: tuple(int(i) for i in np.unravel_index((s + noise).argmax(), s.shape))
            for a, s in selection_scores(S, n_ch).items()}  # fmt: skip


def shuffle_words(meta, rng, rows):
    """Deal the words of ``rows`` again between whole cue groups. Other rows keep their word."""
    meta = meta.copy()
    sub = meta.iloc[rows]
    first = sub.drop_duplicates("cue_group")
    new = dict(zip(first.cue_group, rng.permutation(first.label.to_numpy())))
    label = meta.label.to_numpy().copy()
    label[rows] = sub.cue_group.map(new).to_numpy()
    return meta.assign(label=label)


def analyse(L, meta, condition, fixed, folds, seed=SEED, shuffle=None):
    """All that one participant needs: per outer fold the inner scores, choices, and held-out grid.

    With ``shuffle`` (a list of seeds) the words of the outer training rows are shuffled first and the test rows are not.
    """
    out = []
    for f, (train, test) in enumerate(folds):
        assert_no_leak(meta, train, test)
        m = meta if shuffle is None else shuffle_words(meta, np.random.default_rng([*shuffle, f]), train)
        S = inner_scores(L, m, train, condition, fixed)
        pairs = pairs_of(meta.label)
        truth, words = meta.label.to_numpy(), m.label.to_numpy()
        z, idx, held = [], [], np.zeros((len(pairs), len(BANDS), len(KS) - (fixed is None)))
        for p, pair in enumerate(pairs):
            _, X, y = take(L, words, train, pair)
            rows, V, v = take(L, truth, test, pair)
            models = fit_grid(X, y, fixed)
            odds = decide(models, V)
            held[p] = score(odds, v).T
            z.append((rows, v, odds))
            idx.append([i for i, _, _ in models])
        out.append({"fold": f + 1, "pairs": pairs, "inner": S, "held": held, "odds": z, "electrodes": idx,
                    "chosen": select(S, L.shape[2], [seed, f])})  # fmt: skip
    return out


# ---------------------------------------------------------------------------------------------------------------- runs
def data(condition, subject, window="main"):
    from src.preprocessing.unified import load

    X, meta, info = load(condition, subject, window=window, sfreq=128)
    return band_covariances(X, info["sfreq"]), meta.reset_index(drop=True), info


def positions(info, names):
    return np.array([info["ch_names"].index(c) for c in names])


def main_subject(condition, subject):
    C, meta, info = data(condition, subject)
    L = log_power(C).astype(float)
    folds = outer_folds(meta, condition)
    keep = meta[["trial_id", "label", "word", "cue_group", "order", "session"]]
    return {"subject": subject, "folds": analyse(L, meta, condition, positions(info, info["fixed8"]), folds),
            "L": L, "meta": keep, "tests": [t for _, t in folds], "info": info}  # fmt: skip


def fixed_pair(inner_means, subject):
    """Pair index with the best mean inner score (broad, fixed 8) of the other participants. inner_means {subject: (pairs,)}"""
    return int(np.mean([v for s, v in inner_means.items() if s != subject], 0).argmax())


def broad_fixed8(folds):
    return np.mean([f["inner"][:, 0, :, BROAD, FIXED8].mean(0) for f in folds], 0)


def cells(folds, pair):
    """{arm: per-fold list of grid cells (pair, band, choice)} for the arms of one participant."""
    return {"fixed": [[(pair, BROAD, FIXED8)]] * len(folds),
            "conventional": [[(p, BROAD, ALL) for p in range(len(folds[0]["pairs"]))]] * len(folds),
            **{a: [[f["chosen"][a]] for f in folds] for a in ("peak", *TERMS)}}  # fmt: skip


def held_and_inner(folds, chosen):
    """(test score, inner score of the same cells): mean over cells, then over folds."""
    held = np.mean([np.mean([f["held"][c] for c in cs]) for f, cs in zip(folds, chosen)])
    inner = np.mean([np.mean([f["inner"][:, 0][(slice(None), *c)].mean() for c in cs]) for f, cs in zip(folds, chosen)])
    return held, inner


def predictions(result, arm, chosen):
    meta, names, rows = result["meta"], word_names(result["meta"]), []
    for f, cs in zip(result["folds"], chosen):
        for p, b, k in cs:
            index, _, odds = f["odds"][p]
            pair = f["pairs"][p]
            for i, z in zip(index, odds[k, b]):
                rows.append((meta.trial_id[i], result["subject"], f["fold"], arm, meta.label[i], pair[int(z > 0)],
                             1 / (1 + np.exp(-z)), "|".join(names[w] for w in pair)))  # fmt: skip
    return rows


def word_names(meta):
    return meta.drop_duplicates("label").set_index("label").word.to_dict()


def cross_subject(results, i, pair):
    """Train broad, fixed 8 on every other participant; the test participant's rows are only scored."""
    def rows(r):
        label = r["meta"].label.to_numpy()
        fixed = positions(r["info"], r["info"]["fixed8"])
        return take(r["L"][:, [BROAD]][..., fixed], label, np.arange(len(label)), pair)

    parts = [rows(r) for j, r in enumerate(results) if j != i]
    W, b = lda_fit(np.concatenate([x for _, x, _ in parts], 1), np.concatenate([y for *_, y in parts]), 2)
    index, X, y = rows(results[i])
    z = X[0] @ (W[0, 1] - W[0, 0]) + b[0, 1] - b[0, 0]
    return index, y, z


def run_main(condition, pool):
    from src.preprocessing.unified import SUBJECTS

    results = pool.map(partial(main_subject, condition), SUBJECTS[condition], chunksize=1)
    means = {r["subject"]: broad_fixed8(r["folds"]) for r in results}
    pred, scores, configs, grid = {}, [], [], []
    for i, r in enumerate(results):
        s, folds, names = r["subject"], r["folds"], word_names(r["meta"])
        pair = fixed_pair(means, s)
        arms = cells(folds, pair)
        for arm, chosen in arms.items():
            held, inner = held_and_inner(folds, chosen)
            rows = predictions(r, arm, chosen)
            pred.setdefault(arm, []).extend(rows)
            scores.append((condition, arm, s, held, len({x[0] for x in rows}), 0.5, inner))
            for f, cs in zip(folds, chosen):
                for c in cs if arm != "conventional" else ():
                    p, b, k = c
                    configs.append({"condition": condition, "subject": s, "fold": f["fold"], "arm": arm,
                                    "words": [names[w] for w in f["pairs"][p]], "band": BAND_NAMES[b],
                                    "channels": [r["info"]["ch_names"][j] for j in f["electrodes"][p][k][b]],
                                    "decoder": "lda", "inner_score": float(f["inner"][:, 0][(slice(None), *c)].mean()),
                                    "test_score": float(f["held"][c])})  # fmt: skip
        labels = folds[0]["pairs"][pair]
        index, y, z = cross_subject(results, i, labels)
        text, fold_scores = "|".join(names[w] for w in labels), []
        for f, test in zip(folds, r["tests"]):
            m = np.isin(index, test)
            fold_scores.append(score(z[m], y[m]))
            for j, v in zip(index[m], z[m]):
                pred.setdefault("cross_subject", []).append((r["meta"].trial_id[j], s, f["fold"], "cross_subject",
                    r["meta"].label[j], labels[int(v > 0)], 1 / (1 + np.exp(-v)), text))  # fmt: skip
        scores.append((condition, "cross_subject", s, np.mean(fold_scores), len(index), 0.5, np.nan))
        for f in folds:
            for (p, b, k), v in np.ndenumerate(f["held"]):
                grid.append((condition, s, f["fold"], "|".join(names[w] for w in f["pairs"][p]), BAND_NAMES[b], KS[k],
                             f["inner"][:, 0, p, b, k].mean(), v))  # fmt: skip
    (OUT / "predictions").mkdir(parents=True, exist_ok=True)
    columns = ["trial_id", "subject", "fold", "arm", "y_true", "y_pred", "p_1", "pair"]
    for arm, rows in pred.items():
        pd.DataFrame(rows, columns=columns).to_csv(OUT / f"predictions/{condition}__{arm}.csv", index=False, float_format="%.6g")
    table = pd.DataFrame(scores, columns=["condition", "arm", "subject", "score", "n_test", "chance", "inner_score"])
    table.to_csv(part("main", condition), index=False)
    pd.DataFrame(grid, columns=["condition", "subject", "fold", "pair", "band", "electrodes", "inner", "held_out"]).to_csv(
        OUT / f"parts/grid__{condition}.csv.gz", index=False, float_format="%.5f")  # fmt: skip
    (OUT / f"parts/configs__{condition}.json").write_text(json.dumps(configs))
    print(table.groupby("arm").score.agg(["mean", "std", "min", "max"]).round(3).to_string())


def part(kind, condition):
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    return OUT / f"parts/{kind}__{condition}.csv"


def shift_words(meta, k):
    """Move the word sequence by k cues in a circle; the signals and the cue groups stay."""
    first = meta.sort_values("order").drop_duplicates("cue_group")
    label = meta.cue_group.map(dict(zip(first.cue_group, np.roll(first.label.to_numpy(), k)))).to_numpy()
    return meta.assign(label=label, word=[word_names(meta)[w] for w in label])


def shift_values(meta):
    n = meta.cue_group.nunique()
    return [round(i * n / (SHIFTS + 1)) for i in range(1, SHIFTS + 1)]


def slim(folds):
    return [{k: f[k] for k in ("pairs", "inner", "held", "chosen")} for f in folds]


def shifted_subject(condition, subject):
    C, meta, info = data(condition, subject)
    L, fixed, out = log_power(C).astype(float), positions(info, info["fixed8"]), {}
    for k in shift_values(meta):
        m = shift_words(meta, k)
        out[k] = slim(analyse(L, m, condition, fixed, outer_folds(m, condition)))
    return subject, out


def shuffled_subject(condition, subject):
    C, meta, info = data(condition, subject)
    L, folds = log_power(C).astype(float), outer_folds(meta, condition)
    fixed = positions(info, info["fixed8"])
    out = []
    for i in range(SHUFFLES):
        done = analyse(L, meta, condition, fixed, folds, shuffle=[SEED, subject, i])
        out.append(slim(done))
    return subject, dict(enumerate(out))


def run_null(kind, condition, pool):
    """All arms again after ``shuffled`` or ``shifted`` words; the pair of ``fixed`` comes from the other people's same draw."""
    from src.preprocessing.unified import SUBJECTS

    job = {"shuffled": shuffled_subject, "shift": shifted_subject}[kind]
    results = dict(pool.imap_unordered(partial(job, condition), SUBJECTS[condition], chunksize=1))
    rows = []
    for i in next(iter(results.values())):
        means = {s: broad_fixed8(r[i]) for s, r in results.items()}
        for s, r in results.items():
            for arm, chosen in cells(r[i], fixed_pair(means, s)).items():
                rows.append((condition, arm, s, i, *held_and_inner(r[i], chosen)))
    table = pd.DataFrame(rows, columns=["condition", "arm", "subject", "shuffle" if kind == "shuffled" else "shift", "score", "inner_score"])
    table.to_csv(part(kind, condition), index=False, float_format="%.5f")
    print(table.groupby("arm")[["score", "inner_score"]].mean().round(4).to_string())


CONTROLS = {c: ["control", "position", "frontal", "temporal"] for c in ("agu_trad", "agu_game")}
CONTROLS["bcic"] = ["frontal", "temporal"]  # the release has no signal before the speech
CONTROLS["ds_inner"] = ["control", "eog", "emg", "frontal", "temporal"]


def position_features(meta):
    """Smooth functions of the trial position alone (plan, amendment 1), shaped like log power: (n, bands, functions)."""
    t = meta.order.to_numpy() / meta.order.max()
    waves = [f(2 * np.pi * m * t) for m in (1, 2, 3) for f in (np.sin, np.cos)]
    return np.repeat(np.stack([t, t**2, t**3, *waves], 1)[:, None], len(BANDS), 1)


def control_subject(condition, job):
    control, subject = job
    C, meta, info = data(condition, subject, control if control in ("control", "eog", "emg") else "main")
    L, fixed = log_power(C).astype(float), None
    if control in ("frontal", "temporal"):
        L = L[..., positions(info, info[control])]
    if control == "position":
        L = position_features(meta)
    if condition == "agu_trad" and control == "control":  # the repetitions of a cue share one rest period
        keep = np.flatnonzero(meta.rep == 0)
        L, meta = L[keep], meta.iloc[keep].reset_index(drop=True)
    folds = analyse(L, meta, condition, fixed, outer_folds(meta, condition))
    arms = {a: v for a, v in cells(folds, 0).items() if a in ("conventional", "stability", "peak")}
    return [(condition, control, a, subject, *held_and_inner(folds, v), L.shape[2], len(meta)) for a, v in arms.items()]


def run_controls(condition, pool):
    from src.preprocessing.unified import SUBJECTS

    jobs = [(c, s) for c in CONTROLS[condition] for s in SUBJECTS[condition]]
    rows = [r for rs in pool.imap(partial(control_subject, condition), jobs, chunksize=1) for r in rs]
    table = pd.DataFrame(rows, columns=["condition", "control", "arm", "subject", "score", "inner_score", "n_channels", "n_trials"])
    table.to_csv(part("controls", condition), index=False)
    print(table.groupby(["control", "arm"]).score.agg(["mean", "std"]).round(3).to_string())


def transfer_subject(subject):
    """Choose and train on all of one nm000174 paradigm, test on all of the other. Exploratory; the same recording day."""
    loaded = {c: data(c, subject) for c in ("agu_trad", "agu_game")}
    rows = []
    for a, b in (("agu_trad", "agu_game"), ("agu_game", "agu_trad")):
        (Ca, ma, ia), (Cb, mb, ib) = loaded[a], loaded[b]
        if ia["ch_names"] != ib["ch_names"] or word_names(ma) != word_names(mb):
            raise ValueError("the two paradigms have different electrodes or words")
        La, Lb = log_power(Ca).astype(float), log_power(Cb).astype(float)
        fixed, pairs, every = positions(ia, ia["fixed8"]), pairs_of(ma.label), np.arange(len(ma))
        S = inner_scores(La, ma, every, a, fixed)
        chosen = select(S, La.shape[2], [SEED, 0])
        arms = {"conventional": [(p, BROAD, ALL) for p in range(len(pairs))], "peak": [chosen["peak"]],
                "stability": [chosen["stability"]]}  # fmt: skip
        held = []
        for pair in pairs:
            _, X, y = take(La, ma.label.to_numpy(), every, pair)
            _, V, v = take(Lb, mb.label.to_numpy(), np.arange(len(mb)), pair)
            held.append(score(decide(fit_grid(X, y, fixed), V), v).T)
        for arm, cs in arms.items():
            rows.append((f"{a}->{b}", arm, subject, np.mean([held[p][b_, k] for p, b_, k in cs]),
                         np.mean([S[:, 0][(slice(None), *c)].mean() for c in cs])))  # fmt: skip
    return rows


def run_transfer(pool):
    from src.preprocessing.unified import SUBJECTS

    rows = [r for rs in pool.map(transfer_subject, SUBJECTS["agu_trad"], chunksize=1) for r in rs]
    table = pd.DataFrame(rows, columns=["condition", "arm", "subject", "score", "inner_score"])
    table.to_csv(OUT / "transfer.csv", index=False)
    print(table.groupby(["condition", "arm"]).score.agg(["mean", "std"]).round(3).to_string())


# ------------------------------------------------------------------------------------------------------------- summary
def interval(x):
    x = np.asarray(x)
    return np.quantile(np.random.default_rng(0).choice(x, (10000, len(x))).mean(1), [0.025, 0.975])


def summarise(table, by, extra=()):
    rows = []
    for key, g in table.groupby(by, sort=False):
        low, high = interval(g.score)
        rows.append({**dict(zip(by, key)), "n": len(g), "mean": g.score.mean(), "sd": g.score.std(), "ci_low": low,
                     "ci_high": high, "min": g.score.min(), "max": g.score.max(), **{c: g[c].mean() for c in extra}})  # fmt: skip
    return pd.DataFrame(rows)


LIMITS = {"ds_inner": "each word had one arrow direction", "bcic": "time order of cues unknown: slow drift not excluded (amendment 2)",
          "agu_trad": "one word order for all people: cross_subject is not evidence (amendment 1)",
          "agu_game": "one word order for all people: cross_subject is not evidence (amendment 1)"}  # fmt: skip


def run_summary():
    parts = OUT / "parts"
    main = pd.concat(map(pd.read_csv, sorted(parts.glob("main__*.csv"))))
    main["optimism"] = main.inner_score - main.score
    main.to_csv(OUT / "per_subject.csv", index=False, float_format="%.6f")
    summary = summarise(main, ["condition", "arm"], ["inner_score", "optimism", "chance"])
    null = sorted(parts.glob("shuffled__*.csv"))
    if null:
        null = pd.concat(map(pd.read_csv, null))
        group = null.groupby(["condition", "arm", "shuffle"]).score.mean().reset_index()
        for i, r in summary.iterrows():
            g = group[(group.condition == r.condition) & (group.arm == r.arm)].score
            if len(g):
                summary.loc[i, ["shuffled_mean", "shuffled_95", "p_shuffle"]] = (g.mean(), g.quantile(0.95), (1 + (g >= r["mean"]).sum()) / (1 + len(g)))
        null.groupby(["condition", "arm", "subject"])[["score", "inner_score"]].agg(["mean", "std"]).round(5).to_csv(OUT / "shuffled.csv")
    summary["limit"] = summary.condition.map(LIMITS)
    summary.to_csv(OUT / "summary.csv", index=False, float_format="%.5f")
    controls = sorted(parts.glob("controls__*.csv"))
    if controls:
        controls = pd.concat(map(pd.read_csv, controls))
        controls.to_csv(OUT / "controls_per_subject.csv", index=False, float_format="%.6f")
        paired = controls.merge(main[["condition", "arm", "subject", "score"]], on=["condition", "arm", "subject"], suffixes=("_control", ""))
        paired["score"] -= paired.score_control  # main minus control, for each person
        summarise(paired, ["condition", "control", "arm"]).to_csv(OUT / "control_differences.csv", index=False, float_format="%.5f")
        table = [summarise(controls, ["condition", "control", "arm"], ["inner_score", "n_channels"])]
        shifts = sorted(parts.glob("shift__*.csv"))
        if shifts:
            table.append(summarise(pd.concat(map(pd.read_csv, shifts)), ["condition", "arm", "shift"], ["inner_score"]).assign(control="shift"))
        table = pd.concat(table)
        real = summary.set_index(["condition", "arm"])["mean"]
        table["real_mean"] = [real.get((c, a)) for c, a in zip(table.condition, table.arm)]
        table["real_is_higher"] = table.real_mean > table["mean"]
        table.to_csv(OUT / "controls.csv", index=False, float_format="%.5f")
    configs = [c for p in sorted(parts.glob("configs__*.json")) for c in json.loads(p.read_text())]
    (OUT / "configurations.json").write_text(json.dumps(configs))
    keys = ("condition", "subject", "fold", "words", "band", "channels", "decoder")
    (OUT / "selected.json").write_text(json.dumps([{k: c[k] for k in keys} for c in configs if c["arm"] == "stability"], indent=1))
    (OUT / "config.json").write_text(json.dumps(environment(), indent=1))
    print(summary.round(3).to_string(index=False))


def environment():
    import pyriemann
    import scipy
    import sklearn

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"seed": SEED, "shuffles": SHUFFLES, "git_commit": commit, "note": "phase 2 files were not committed when this ran",
            "device": "cpu", "machine": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "pyriemann": pyriemann.__version__,
            "pandas": pd.__version__, "sfreq": 128, "bands": BANDS, "electrode_choices": KS}  # fmt: skip


def cli():
    step, *conditions = sys.argv[1:]
    if step == "summary":
        return run_summary()
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(PROCESSES) as pool:
        if step == "transfer":
            return run_transfer(pool)
        for c in conditions:
            print(f"== {step} {c}", flush=True)
            {"main": run_main, "shuffled": partial(run_null, "shuffled"), "shift": partial(run_null, "shift"), "controls": run_controls}[step](c, pool)


if __name__ == "__main__":
    cli()
