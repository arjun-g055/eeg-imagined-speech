"""Nested evaluation of evidence accumulation (plan section 5). Research prototype. Not a medical device.

    uv run python -m src.evidence.run default                    # fixed8, broad, lda, first two words
    uv run python -m src.evidence.run personalised               # results/phase2/decoding/selected.json
    uv run python -m src.evidence.run default --shuffle 20       # control: training words shuffled between cue groups
    uv run python -m src.evidence.run default --only bcic        # one condition
    uv run python -m src.evidence.run summary                    # tables from the saved predictions

Fixed before the first score: the confirmatory arms `adaptive_matched` and `fixed_matched` use the default configuration;
the same comparison with selected.json has the prefix `personalised_`. Adaptive stopping is forced at the maximum there.
"""

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.decoding.core import BANDS, CONDITIONS, assert_no_leak, band_covariances, inner_folds, outer_folds
from src.evaluation.metrics import bootstrap_ci
from src.evidence.accumulate import RULES, Accumulator, fit, posterior_paths, stop_counts, threshold_for_count

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/phase2/evidence"
SELECTED = ROOT / "results/phase2/decoding/selected.json"
REPEATS = {"bcic": 4, "agu_trad": 3}  # real repetitions of one cue; else an observation is a sliding window in one trial
WINDOW, STEP = 128, 32  # samples at 128 Hz: 1 s and 0.25 s
SWEEP = 9  # points of each exploratory threshold curve

# Seconds for a decision after n observations: (imagery, one full protocol cycle with cue, cross marks and rests).
TIMING = {
    "ds_inner": lambda n: (0.75 + 0.25 * n, 3.98 + 0.75 + 0.25 * n),  # 6.48 s median cycle in the recordings
    "bcic": lambda n: (2.0 * n, 2 + 3.0 * n + 3),  # cue 2 s, n starts 3 s apart (cross 0.8-1.2 s + imagery 2 s), rest 3 s; PMC9354666
    # 9.0 s from the last onset of a cue to the first recorded onset of the next: the rest and the 4 unrecorded
    # repetitions are in the protocol time. Imagery counts only the recorded repetitions (5 to 7 after the cue).
    "agu_trad": lambda n: (1.4 * n, 7.6 + 1.4 * n),
    "agu_game": lambda n: (0.75 + 0.25 * n, 4.0 + 0.75 + 0.25 * n),  # 5.4 s median cycle in the events files
    "coretto": lambda n: (0.75 + 0.25 * n, 8.5 + 0.75 + 0.25 * n),  # phase 3: ready 2 s, word 2 s, first 0.5 s, rest 4 s
}


def make_sequences(condition, X, meta):
    """Covariances of each observation, its row in ``meta`` and the observation indices (sequences, T) in time order."""
    if condition in REPEATS:
        # A group of another size is incomplete, or two cues that the loader could not separate (bcic, participant 11).
        # It still trains the decoder, but it is not a sequence. The last value counts the cues that are left out.
        T = REPEATS[condition]
        groups = [g.sort_values("rep").index.to_numpy() for _, g in meta.groupby("cue_group", sort=False)]
        seqs = np.array([g for g in groups if len(g) == T])
        return band_covariances(X, 128), np.arange(len(meta)), seqs, int(np.ceil(len(meta) / T)) - len(seqs)
    starts = range(0, X.shape[-1] - WINDOW + 1, STEP)
    C = np.stack([band_covariances(X[..., s : s + WINDOW], 128) for s in starts], 1)
    n, T = C.shape[:2]
    return C.reshape(n * T, *C.shape[2:]), np.repeat(np.arange(n), T), np.arange(n * T).reshape(n, T), 0


def fold_predictions(meta, label, c, train, test, inner, C, row, seqs, make_decoder):
    """One outer fold: out-of-fold training sequences and test sequences, as (P, y, inner fold or first observation)."""
    assert_no_leak(meta, train, test)
    channels = [c["ch_names"].index(x) for x in c["channels"]]
    F = C[np.ix_(range(len(C)), [list(BANDS).index(c["band"])], channels, channels)]
    in_pair, y = np.isin(label, c["words"]), (label == c["words"][1]).astype(int)

    def predict(fit_rows, rows):
        use = np.isin(row, fit_rows) & in_pair[row]
        model = make_decoder(c["decoder"]).fit(F[use], y[row[use]])
        s = seqs[np.isin(row[seqs[:, 0]], rows) & in_pair[row[seqs[:, 0]]]]
        return model.predict_proba(F[s.ravel()]).reshape(*s.shape, 2), y[row[s[:, 0]]], s[:, 0]

    parts = []
    for i, (a, b) in enumerate(inner):
        assert_no_leak(meta, a, b)
        P, t, _ = predict(a, b)
        parts.append((P, t, np.full(len(t), i)))
    return [np.concatenate(x) for x in zip(*parts)], predict(train, test)


def nested(meta, condition, configs, C, row, seqs, make_decoder, rng=None):
    """``fold_predictions`` for each outer fold. ``rng`` shuffles the two words between the training cue groups."""
    for c, (train, test) in zip(configs, outer_folds(meta, condition), strict=True):
        label = meta.label.to_numpy().copy()
        if rng is not None:
            hit = train[np.isin(label[train], c["words"])]
            g = meta.iloc[hit].drop_duplicates("cue_group")
            label[hit] = meta.cue_group.iloc[hit].map(dict(zip(g.cue_group, rng.permutation(g.label))))
        yield fold_predictions(meta, label, c, train, test, inner_folds(meta, train, condition), C, row, seqs, make_decoder)


def decide(P_oof, y_oof, fold, P):
    """Fit on training sequences, then decide test sequences. Returns params and {arm: (counts, decisions)}; -1 = none."""
    params, arms, T = fit(P_oof, y_oof, fold), {}, P.shape[1]
    for rule in RULES:
        for abstain in (False, True)[: 1 + (rule == "adaptive")]:
            acc, out = Accumulator(params, rule, abstain), []
            for sequence in P:
                acc.reset()
                for p in sequence:
                    state = acc.update(p)
                    if acc.done:
                        break
                out.append((state.count, -1 if state.decision is None else state.decision))
            arms[{"fixed": "fixed_count"}.get(rule, rule) + "_abstain" * abstain] = tuple(np.array(out).T)
    train_best, post = posterior_paths(P_oof, params).max(-1), posterior_paths(P, params)
    best, choice, each = post.max(-1), post.argmax(-1), np.arange(len(P))
    for n in range(1, T + 1):
        arms[f"count_{n}"] = np.full(len(P), n), choice[:, n - 1]
    for i, target in enumerate(np.linspace(1, T, SWEEP)):
        n = stop_counts(best, threshold_for_count(train_best, target))
        arms[f"speed_{i}"] = n, choice[each, n - 1]
    for i, q in enumerate(np.linspace(0, 0.9, SWEEP)):
        t = np.quantile(train_best.max(1), q)
        n = stop_counts(best, t)
        arms[f"coverage_{i}"] = n, np.where((best >= t).any(1), choice[each, n - 1], -1)
    return params, arms


def scores(d, timing):
    """Metrics of one participant and arm. ``d``: fold, y, count, decision (-1 = abstained). Accuracy is per decision."""
    made = d[d.decision >= 0]
    folds = [g for _, g in made.groupby("fold")]
    right = (made.y == made.decision).sum()
    imagery, protocol = (np.asarray(t, float) for t in timing(d["count"].to_numpy()))
    return {
        "score": np.mean([g.assign(ok=g.y == g.decision).groupby("y").ok.mean().mean() for g in folds]) if folds else np.nan,
        "n_test": len(d), "chance": 0.5,
        "macro_f1": np.mean([f1_score(g.y, g.decision, average="macro", labels=[0, 1], zero_division=0) for g in folds])
        if folds else np.nan,
        "mean_count": d["count"].mean(), "coverage": len(made) / len(d), "abstention": 1 - len(made) / len(d),
        "latency_imagery_s": imagery.mean(), "latency_protocol_s": protocol.mean(),
        "correct_per_min_imagery": right / imagery.sum() * 60, "wrong_per_min_imagery": (len(made) - right) / imagery.sum() * 60,
        "correct_per_min_protocol": right / protocol.sum() * 60,
        "wrong_per_min_protocol": (len(made) - right) / protocol.sum() * 60,
    }  # fmt: skip


def subject_table(decisions, timing):
    """One row per participant and arm, plus the matched pair: fixed count interpolated at the adaptive mean count."""
    t = pd.DataFrame([{"arm": a, "subject": s} | scores(d, timing) for (a, s), d in decisions.groupby(["arm", "subject"])])
    pairs = []
    for s, g in t.groupby("subject"):
        g = g.set_index("arm")
        T = sum(g.index.str.startswith("count_"))
        a = g.loc["adaptive"]
        fixed = {c: np.interp(a.mean_count, range(1, T + 1), [g.loc[f"count_{n}", c] for n in range(1, T + 1)])
                 for c in g.columns.drop(["subject", "n_test", "chance"])}  # fmt: skip
        pairs += [{"arm": "adaptive_matched"} | a.to_dict() | {"subject": s},
                  {"arm": "fixed_matched", "subject": s, "n_test": a.n_test, "chance": 0.5} | fixed]  # fmt: skip
    return pd.concat([t, pd.DataFrame(pairs)], ignore_index=True)


def ece_brier(p, y, subject, n_boot=2000):
    """Pooled ECE (10 equal bins of the highest probability, 0.5 to 1) and Brier score, CI over participants."""
    conf, ok = np.maximum(p, 1 - p), (p > 0.5) == y
    bins = np.minimum(((conf - 0.5) * 20).astype(int), 9)
    who = np.unique(subject, return_inverse=True)[1]
    n = who.max() + 1
    gap, brier, size = np.zeros((n, 10)), np.zeros(n), np.bincount(who)
    np.add.at(gap, (who, bins), ok - conf)
    np.add.at(brier, who, (p - y) ** 2)
    w = np.r_[np.ones((1, n)), np.random.default_rng(0).multinomial(n, np.ones(n) / n, n_boot)]
    out = {}
    for name, v in (("ece", np.abs(w @ gap).sum(1)), ("brier", w @ brier)):
        v = v / (w @ size)
        out |= {name: v[0], f"{name}_low": np.quantile(v[1:], 0.025), f"{name}_high": np.quantile(v[1:], 0.975)}
    return out


def observation_table(P, y, seq, params):
    n, T = P.shape[:2]
    cal = posterior_paths(P[:, :, None], params | {"discount": 1.0})[:, :, 0, 1]  # each observation alone
    return pd.DataFrame({
        "sequence": np.repeat(seq, T), "count": np.tile(np.arange(1, T + 1), n), "y": np.repeat(y, T),
        "p_raw": P[..., 1].ravel(), "p_calibrated": cal.ravel(),
        "posterior_undiscounted": posterior_paths(P, params | {"discount": 1.0})[..., 1].ravel(),
        "posterior": posterior_paths(P, params)[..., 1].ravel()})  # fmt: skip


def run_subject(args):
    condition, subject, config, shuffle = args
    from src.decoding.models import make_decoder
    from src.preprocessing.unified import load

    X, meta, info = load(condition, subject)
    meta = meta.reset_index(drop=True)
    names = list(info["ch_names"])
    folds = len(outer_folds(meta, condition))
    words = np.sort(meta.label.unique())[:2].tolist()
    configs = [{"words": words, "band": "broad", "channels": list(info["fixed8"]), "decoder": "lda"}] * folds
    if config == "personalised":
        rows = {c["fold"]: c for c in json.loads(SELECTED.read_text()) if (c["condition"], c["subject"]) == (condition, subject)}
        to_label = dict(zip(meta.word, meta.label)) | {v: v for v in meta.label.unique()}
        if sorted(rows) != list(range(1, folds + 1)):  # a wrong fold number would select words on test data
            raise ValueError(f"{condition} {subject}: folds in selected.json are {sorted(rows)}")
        configs = [rows[k + 1] | {"words": [to_label[w] for w in rows[k + 1]["words"]]} for k in range(folds)]
    configs = [c | {"ch_names": names} for c in configs]
    C, row, seqs, excluded = make_sequences(condition, X, meta)
    decisions, observations, params = [], [], []
    for r in range(shuffle or 1):
        rng = np.random.default_rng([subject, r]) if shuffle else None
        for k, ((Po, yo, fo), (P, y, seq)) in enumerate(nested(meta, condition, configs, C, row, seqs, make_decoder, rng)):
            p, arms = decide(Po, yo, fo, P)
            decisions += [pd.DataFrame({"subject": subject, "shuffle": r, "fold": k + 1, "sequence": seq, "y": y, "arm": a,
                                        "count": n, "decision": d}) for a, (n, d) in arms.items()]  # fmt: skip
            observations.append(observation_table(P, y, seq, p).assign(subject=subject, fold=k + 1))
            params.append(p | {"condition": condition, "subject": subject, "fold": k + 1, "shuffle": r,
                               "words": np.asarray(configs[k]["words"]).tolist(), "band": configs[k]["band"],
                               "channels": configs[k]["channels"], "decoder": configs[k]["decoder"]})  # fmt: skip
    return pd.concat(decisions), pd.concat(observations), params, excluded


def run(config, shuffle=0, conditions=CONDITIONS):
    from src.preprocessing.unified import SUBJECTS

    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    OUT.mkdir(parents=True, exist_ok=True)
    for condition in conditions:
        with ProcessPoolExecutor(2) as pool:
            parts = list(pool.map(run_subject, [(condition, s, config, shuffle) for s in SUBJECTS[condition]]))
        name = f"{condition}__{config}" + "__shuffled" * bool(shuffle)
        pd.concat([p[0] for p in parts]).to_csv(OUT / f"decisions__{name}.csv.gz", index=False)
        if not shuffle:
            pd.concat([p[1] for p in parts]).to_csv(OUT / f"observations__{name}.csv.gz", index=False, float_format="%.6g")
            (OUT / f"params__{name}.json").write_text(json.dumps([q for p in parts for q in p[2]], indent=1))
        excluded = [int(p[3]) for p in parts]
        code = b"".join(f.read_bytes() for d in ("evidence", "decoding", "preprocessing") for f in sorted((ROOT / "src" / d).glob("*.py")))
        (OUT / f"config__{name}.json").write_text(json.dumps({
            "command": sys.argv, "git_commit": git("rev-parse", "HEAD"), "code_sha256": hashlib.sha256(code).hexdigest(),
            "uncommitted": git("status", "--porcelain", "src").split("\n"), "shuffles": shuffle, "device": "cpu",
            "seed": "numpy default_rng([subject, repeat]) for shuffles; no other randomness in the fit",
            "cue_groups_left_out_per_subject": excluded, "window_samples": WINDOW, "step_samples": STEP,
            "packages": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "pandas")}}, indent=1))  # fmt: skip
        print(name, "done; incomplete or uncertain cue groups left out:", sum(excluded), flush=True)


def with_ci(t, keys):
    """Mean and 95 % bootstrap interval over participants of every metric."""
    out = []
    for key, g in t.groupby(keys, sort=False):
        row = dict(zip(keys, key)) | {"n_subjects": g.subject.nunique(), "chance": 0.5}
        for c in g.columns.drop([*keys, "subject", "chance", "n_test"]):
            v = g[c].dropna()
            row |= {c: v.mean(), f"{c}_low": np.nan, f"{c}_high": np.nan}
            if len(v) > 1:
                row[f"{c}_low"], row[f"{c}_high"] = bootstrap_ci(v)
        out.append(row)
    return pd.DataFrame(out)


def summary():
    tables, cal, shuffled = [], [], []
    for path in sorted(OUT.glob("decisions__*.csv.gz")):
        condition, config, *control = path.name.removeprefix("decisions__").removesuffix(".csv.gz").split("__")
        d = pd.read_csv(path)
        if control:
            d = d[~d.arm.str.contains("speed|coverage")]
            for r, g in d.groupby("shuffle"):
                shuffled.append(subject_table(g, TIMING[condition]).assign(condition=condition, config=config, shuffle=r))
            continue
        t = subject_table(d, TIMING[condition]).assign(condition=condition)
        t["arm"] = "personalised_" * (config == "personalised") + t.arm
        tables.append(t)
        o = pd.read_csv(OUT / f"observations__{condition}__{config}.csv.gz")
        last = o[o["count"] == o["count"].max()]
        for stage, x, column in (("one observation, raw", o, "p_raw"), ("one observation, calibrated", o, "p_calibrated"),
                                 ("all observations, plain sum", last, "posterior_undiscounted"),
                                 ("all observations, discounted", last, "posterior")):  # fmt: skip
            cal.append({"condition": condition, "config": config, "stage": stage, "n": len(x)}
                       | ece_brier(x[column].to_numpy(), x.y.to_numpy(), x.subject.to_numpy()))  # fmt: skip
    t = pd.concat(tables)
    curve = t.arm.str.contains(r"(?:count|speed|coverage)_\d+$")
    first = ["condition", "arm", "subject", "score", "n_test", "chance"]
    t = t[first + [c for c in t.columns if c not in first]]
    t[~curve].to_csv(OUT / "per_subject.csv", index=False)
    s = with_ci(t[~curve], ["condition", "arm"])
    c = with_ci(t[curve], ["condition", "arm"])
    # Speed at matched accuracy: smallest fixed count whose group mean reaches the adaptive group mean.
    for i, r in s[s.arm.str.endswith("adaptive")].iterrows():
        f = c[(c.condition == r.condition) & c.arm.str.fullmatch(r.arm.replace("adaptive", "") + r"count_\d+")].score.to_numpy()
        fine = np.linspace(1, len(f), 1001)
        hit = fine[np.interp(fine, np.arange(1, len(f) + 1), f) >= r.score]
        s.loc[i, "fixed_count_with_same_accuracy"] = hit[0] if len(hit) else np.inf  # inf: no fixed count reaches it
    s.to_csv(OUT / "summary.csv", index=False)
    c.to_csv(OUT / "curves.csv", index=False)
    pd.DataFrame(cal).to_csv(OUT / "calibration.csv", index=False)
    if shuffled:
        x = pd.concat(shuffled)
        x = x[x.arm.isin(["single", "fixed_count", "adaptive", "adaptive_matched", "fixed_matched"])]
        x.groupby(["condition", "config", "arm", "shuffle"]).score.mean().groupby(level=[0, 1, 2]).describe().to_csv(OUT / "controls.csv")
    return s


if __name__ == "__main__":
    if sys.argv[1] != "summary":
        value = dict(zip(sys.argv[2::2], sys.argv[3::2]))
        run(sys.argv[1], int(value.get("--shuffle", 0)), value["--only"].split(",") if "--only" in value else CONDITIONS)
    print(summary()[["condition", "arm", "score", "score_low", "score_high", "mean_count", "coverage"]].round(3).to_string())
