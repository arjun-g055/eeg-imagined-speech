"""Six decoders on the ``fixed`` pair and on all words, the bcic split comparison, and the replay decoders.

    uv run python -m src.decoding.decoders classical ds_inner bcic      # after ``personalize main``
    uv run python -m src.decoding.decoders leak                         # bcic: whole-cue, official and random split
    uv run python -m src.decoding.decoders extras ds_inner              # learning curve and Haufe patterns
    uv run python -m src.decoding.decoders final ds_inner               # checkpoints/phase2/
    uv run python -m src.decoding.decoders deep ds_inner                # EEGNet and EEG-TCNet, 3 seeds
    uv run python -m src.decoding.decoders summary

The four covariance decoders get the five narrow bands of all electrodes. The networks get the same window as a signal.
"""

import json
import sys
import time
from functools import partial
from importlib.metadata import version
from multiprocessing import Pool

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from src.decoding.core import BANDS, assert_no_leak, inner_folds, log_power, outer_folds
from src.decoding.models import lda_fit, make_decoder
from src.decoding.personalize import (ALL, BAND_NAMES, BROAD, FIXED8, KS, OUT, PROCESSES, ROOT, data, decide, environment,
                                      fit_grid, interval, pairs_of, positions, score, summarise, take, word_names)  # fmt: skip

CLASSICAL, DEEP, SEEDS = ("lda", "logreg", "fbcsp", "riemann"), ("eegnet", "eegtcnet"), 3
NARROW = [i for i, b in enumerate(BAND_NAMES) if b != "broad"]
FRACTIONS, DRAWS = (0.25, 0.5, 0.75, 1.0), 10
# Device, processes and training settings of the networks, fixed before any network was scored. The settings are the
# phase 1 ones for one person; bcic has 3 to 4 times more data, so it gets larger batches and a shorter patience.
WITHIN = {"batch_size": 16, "max_epochs": 200, "patience": 30}
NETWORK_RUNS = {"agu_trad": ("cpu", 4, WITHIN), "agu_game": ("cpu", 4, WITHIN), "ds_inner": ("mps", 2, WITHIN),
                "bcic": ("mps", 3, {"batch_size": 64, "max_epochs": 100, "patience": 15})}  # fmt: skip
CHECKPOINTS = ROOT / "checkpoints/phase2"
LABEL = "Research prototype. Not a medical device. Not evaluated for safety on people."


def subjects(condition):
    from src.preprocessing.unified import SUBJECTS

    return SUBJECTS[condition]


def chosen(condition, arm, subject):
    """The configurations of one person and arm that ``personalize main`` wrote, by fold."""
    configs = json.loads((OUT / f"parts/configs__{condition}.json").read_text())
    return {c["fold"]: c for c in configs if c["arm"] == arm and c["subject"] == subject}


def tasks(condition, subject, meta):
    label_of = {w: k for k, w in word_names(meta).items()}
    return {"pair": sorted(label_of[w] for w in chosen(condition, "fixed", subject)[1]["words"]), "all": sorted(label_of.values())}


def rows_for(meta, rows, words):
    label = meta.label.to_numpy()
    rows = rows[np.isin(label[rows], words)]
    return rows, np.searchsorted(words, label[rows])


def output(meta, subject, fold, name, rows, words, P, seed=0):
    frame = pd.DataFrame({"trial_id": meta.trial_id.to_numpy()[rows], "subject": subject, "fold": fold, "arm": name, "seed": seed,
                          "y_true": meta.label.to_numpy()[rows], "y_pred": np.array(words)[P.argmax(1)], "p_1": P[:, 1],
                          "pair": "|".join(word_names(meta)[w] for w in words)})  # fmt: skip
    if len(words) > 2:
        frame[[f"p{w}" for w in words]] = P
        frame["p_1"] = np.nan  # defined for two words only
    return frame


def classical_subject(condition, subject):
    C, meta, _ = data(condition, subject)
    C, out = C[:, NARROW], []
    for task, words in tasks(condition, subject, meta).items():
        for f, (train, test) in enumerate(outer_folds(meta, condition), 1):
            assert_no_leak(meta, train, test)
            (a, y), (b, _) = rows_for(meta, train, words), rows_for(meta, test, words)
            for name in CLASSICAL:
                P = make_decoder(name).fit(C[a], y).predict_proba(C[b])
                out.append(output(meta, subject, f, f"{name}_{task}", b, words, P))
    return pd.concat(out)


def write_predictions(condition, frames):
    for arm, g in pd.concat(frames).groupby("arm"):
        path = OUT / f"predictions/{condition}__decoder_{arm}.csv"
        g.dropna(axis=1, how="all").to_csv(path, index=False, float_format="%.6g")


# --------------------------------------------------------------------------------------------------- leak in the release
def leak_subject(subject):
    C, meta, info = data("bcic", subject)
    L, label, group = log_power(C).astype(float), meta.label.to_numpy(), meta.cue_group.to_numpy()
    fixed, every, out = positions(info, info["fixed8"]), np.arange(len(meta)), []
    official = meta.official_split.to_numpy()
    splits = {"whole_cues": outer_folds(meta, "bcic"),
              "random": [(a, b) for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(every, label)],
              "official": [(every[official != "test"], every[official == "test"])]}  # fmt: skip
    if not len(splits["official"][0][1]):
        raise ValueError(f"no test rows in the official split: {np.unique(official)}")
    for name, folds in splits.items():
        for f, (train, test) in enumerate(folds, 1):
            shared = np.isin(group[test], group[train]).mean()
            row = {"split": name, "subject": subject, "fold": f, "n_train": len(train), "n_test": len(test), "test_with_cue_in_train": shared}
            pairs = []
            for pair in pairs_of(label):
                _, X, y = take(L, label, train, pair)
                _, V, v = take(L, label, test, pair)
                pairs.append(score(decide(fit_grid(X, y, fixed), V), v)[ALL, BROAD])
            out.append({**row, "decoder": "lda, mean of all pairs", "chance": 0.5, "score": np.mean(pairs)})
            for d in ("lda", "riemann"):
                pred = make_decoder(d).fit(C[train][:, NARROW], label[train]).predict(C[test][:, NARROW])
                out.append({**row, "decoder": f"{d}, five words", "chance": 0.2, "score": balanced_accuracy_score(label[test], pred)})
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------- curves and patterns
def extras_subject(condition, subject):
    """Learning curve of two arms, and activation patterns (Haufe) of broad LDA on all electrodes for the fixed pair."""
    C, meta, info = data(condition, subject)
    L, label = log_power(C).astype(float), meta.label.to_numpy()
    rng, curve = np.random.default_rng([0, subject]), []
    for arm in ("fixed", "stability"):
        for f, (train, test) in enumerate(outer_folds(meta, condition), 1):
            c = chosen(condition, arm, subject)[f]
            pair = [k for w in c["words"] for k, v in word_names(meta).items() if v == w]
            use = L[:, [BAND_NAMES.index(c["band"])]][..., positions(info, c["channels"])]
            _, V, v = take(use, label, test, pair)
            for share in FRACTIONS:
                for _ in range(DRAWS if share < 1 else 1):
                    groups = [meta[(meta.label == w)].cue_group[lambda g: g.isin(meta.cue_group.iloc[train])].unique() for w in pair]
                    n = [max(2, round(share * len(g))) for g in groups]
                    keep = np.concatenate([rng.permutation(g)[:k] for g, k in zip(groups, n)])
                    _, X, y = take(use, label, train[np.isin(meta.cue_group.to_numpy()[train], keep)], pair)
                    W, b = lda_fit(X, y, 2)
                    z = V[0] @ (W[0, 1] - W[0, 0]) + b[0, 1] - b[0, 0]
                    curve.append((condition, arm, subject, f, share, sum(n) / 2, score(z, v)))
    pair = tasks(condition, subject, meta)["pair"]
    _, X, y = take(L, label, np.arange(len(meta)), pair)
    _, w, _ = fit_grid(X[[BROAD]], y, None)[ALL]
    centred = X[BROAD] - np.stack([X[BROAD][y == c].mean(0) for c in (0, 1)])[y]  # within-word covariance
    source = centred @ w[0]
    pattern = centred.T @ source / len(source) / centred.std(0) / source.std()  # correlation of electrode and decoder output
    names = word_names(meta)
    patterns = [(condition, subject, "|".join(names[p] for p in pair), n, v, *xyz)
                for n, v, xyz in zip(info["ch_names"], pattern, info["positions"])]  # fmt: skip
    return curve, patterns


# ------------------------------------------------------------------------------------------------------ replay decoders
def final_subject(condition, subject):
    """The stability choice of the last outer fold, trained on that fold's training rows. The last fold stays unseen."""
    C, meta, info = data(condition, subject)
    folds = outer_folds(meta, condition)
    train, test = folds[-1]
    c = chosen(condition, "stability", subject)[len(folds)]
    words = [k for w in c["words"] for k, v in word_names(meta).items() if v == w]
    ch = positions(info, c["channels"])
    part = C[:, [BAND_NAMES.index(c["band"])]][:, :, ch][..., ch]
    (a, y), (b, truth) = rows_for(meta, train, words), rows_for(meta, test, words)
    model = make_decoder("lda").fit(part[a], y)
    P = model.predict_proba(part[b])
    held = balanced_accuracy_score(truth, P.argmax(1))
    if abs(held - c["test_score"]) > 1e-9:
        raise ValueError(f"{condition} {subject}: replay decoder scores {held}, the main run {c['test_score']}")
    saved = pd.read_csv(OUT / f"predictions/{condition}__stability.csv", dtype={"trial_id": str})
    saved = saved[(saved.subject == subject) & (saved.fold == len(folds))].set_index("trial_id").p_1
    np.testing.assert_allclose(P[:, 1], saved[meta.trial_id.iloc[b].astype(str)], atol=1e-4)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    base = CHECKPOINTS / f"{condition}_{subject:02d}"
    joblib.dump(model, base.with_suffix(".joblib"))
    note = {"ds_inner": "ds003626, CC0"}.get(condition, "see documentation/phase2/datasets.md")
    if condition.startswith("agu"):
        note = "Derived from nm000174. Its licence forbids sharing derivatives: keep this file on this computer."
    base.with_suffix(".json").write_text(json.dumps({
        "label": LABEL, "licence": note, **{k: c[k] for k in ("condition", "subject", "fold", "words", "band", "channels", "decoder")},
        "input": "band_covariances(X, 128)[:, [band]] of the listed electrodes in this order, shape (n, 1, k, k)",
        "band_hz": BANDS[c["band"]], "sfreq": 128, "window_s": [float(info["times"][0]), float(info["times"][-1] + 1 / 128)],
        "class_order": c["words"], "inner_score": c["inner_score"], "held_out_score": held, "n_held_out_of_pair": len(b),
        "train_trial_ids": meta.trial_id.iloc[a].tolist(), "held_out_trial_ids": meta.trial_id.iloc[test].tolist(),
        "environment": environment()}, indent=1))  # fmt: skip
    return condition, subject, held


# ----------------------------------------------------------------------------------------------------------- networks
def deep_subject(condition, subject):
    import torch

    from src.models.networks import NETWORKS
    from src.preprocessing.unified import load
    from src.training import deep

    torch.set_num_threads(1)
    device, _, settings = NETWORK_RUNS[condition]
    X, meta, _ = load(condition, subject, window="main", sfreq=128)
    out = []
    for task, words in tasks(condition, subject, meta).items():
        for name in DEEP:  # the phase 1 builder has four outputs: register the same network with the number of words
            cls, *layers = NETWORKS[name]
            NETWORKS[f"{name}-{len(words)}"] = (partial(sized, cls, len(words)), *layers)
        for f, (train, test) in enumerate(outer_folds(meta, condition), 1):
            assert_no_leak(meta, train, test)
            b, _ = rows_for(meta, test, words)
            for seed in range(SEEDS):  # each seed also takes another inner fold for early stopping
                fit_rows, val_rows = inner_folds(meta, train, condition)[seed]
                (a, _), (v, _) = rows_for(meta, fit_rows, words), rows_for(meta, val_rows, words)
                assert_no_leak(meta, np.concatenate([a, v]), b)
                assert_no_leak(meta, a, v)
                y = np.searchsorted(words, np.where(np.isin(meta.label, words), meta.label, words[0]))
                for name in DEEP:
                    net, stats, history = deep.fit(f"{name}-{len(words)}", X, y, a, v, seed, device, **settings)
                    P = deep.predict_proba(net, stats, X[b], device)
                    out.append(output(meta, subject, f, f"{name}_{task}", b, words, P, seed).assign(epochs=len(history), device=device))
    return pd.concat(out)


def sized(cls, n_words, n_chans, n_outputs, n_times):
    return cls(n_chans=n_chans, n_outputs=n_words, n_times=n_times)


# ------------------------------------------------------------------------------------------------------------ command
def run_summary():
    rows = []
    for path in sorted((OUT / "predictions").glob("*__decoder_*.csv")):
        condition, arm = path.stem.split("__decoder_")
        decoder, task = arm.rsplit("_", 1)
        frame = pd.read_csv(path)
        for s, g in frame.groupby("subject"):
            scores = [balanced_accuracy_score(k.y_true, k.y_pred) for _, k in g.groupby(["fold", "seed"])]
            rows.append((condition, task, decoder, s, np.mean(scores), 0.5 if task == "pair" else 1 / g.y_true.nunique()))
    table = pd.DataFrame(rows, columns=["condition", "task", "decoder", "subject", "score", "chance"])
    table.to_csv(OUT / "decoders_per_subject.csv", index=False, float_format="%.6f")
    summary = summarise(table, ["condition", "task", "decoder"], ["chance"])
    summary.to_csv(OUT / "decoders.csv", index=False, float_format="%.5f")
    print(summary[["condition", "task", "decoder", "mean", "ci_low", "ci_high", "chance"]].round(3).to_string(index=False))


def cli():
    step, *conditions = sys.argv[1:]
    if step == "summary":
        return run_summary()
    start = time.time()
    if step == "deep":
        for c in conditions:
            with Pool(NETWORK_RUNS[c][1]) as pool:
                write_predictions(c, pool.map(partial(deep_subject, c), subjects(c), chunksize=1))
            print(step, c, f"{time.time() - start:.0f} s", flush=True)
        settings = {**environment(), "networks": NETWORK_RUNS, "seeds": list(range(SEEDS)), "learning_rate": 1e-3,
                    "validation": "inner fold number = seed", "torch": version("torch"), "braindecode": version("braindecode")}  # fmt: skip
        (OUT / "networks_config.json").write_text(json.dumps(settings, indent=1))
        return
    with Pool(PROCESSES) as pool:
        if step == "leak":
            table = pd.concat(pool.map(leak_subject, subjects("bcic"), chunksize=1))
            table.to_csv(OUT / "bcic_leak_folds.csv", index=False, float_format="%.6f")
            table = table.groupby(["split", "decoder", "subject"], as_index=False)[["score", "n_train", "test_with_cue_in_train", "chance"]].mean()
            table.to_csv(OUT / "bcic_leak_per_subject.csv", index=False, float_format="%.6f")
            table = summarise(table, ["decoder", "split"], ["n_train", "test_with_cue_in_train", "chance"])
            table.to_csv(OUT / "bcic_leak.csv", index=False, float_format="%.5f")
            print(table.round(3).to_string(index=False))
        for c in conditions:
            if step == "classical":
                write_predictions(c, pool.map(partial(classical_subject, c), subjects(c), chunksize=1))
            elif step == "final":
                print(pool.map(partial(final_subject, c), subjects(c), chunksize=1))
            elif step == "extras":
                curves, patterns = zip(*pool.map(partial(extras_subject, c), subjects(c), chunksize=1))
                pd.DataFrame(sum(curves, []), columns=["condition", "arm", "subject", "fold", "share", "cues_per_word", "score"]).to_csv(
                    OUT / f"parts/curve__{c}.csv", index=False, float_format="%.5f")  # fmt: skip
                pd.DataFrame(sum(patterns, []), columns=["condition", "subject", "pair", "electrode", "pattern", "x", "y", "z"]).to_csv(
                    OUT / f"parts/patterns__{c}.csv", index=False, float_format="%.5f")  # fmt: skip
            print(step, c, f"{time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    cli()
