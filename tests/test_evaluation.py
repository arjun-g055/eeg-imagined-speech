"""Checks of the metrics and figures on made-up prediction files in a temporary folder."""

import itertools

import numpy as np
import pandas as pd
import pytest

from src.evaluation import metrics, ml_figures

MODELS = ("dummy_most_frequent", "dummy_stratified", *metrics.MODELS)
ALL_RUNS = (
    [(m, s, "inner", "action", "eeg", "") for m, s in itertools.product(MODELS, metrics.SPLITS)]
    + [(m, s, "inner", "action", "eeg", "__shuffled") for m, s in itertools.product(metrics.MODELS, metrics.SPLITS)]
    + [(m, s, "inner", "late_action", "eeg", "") for m, s in itertools.product(metrics.MODELS, metrics.SPLITS)]
    + [(m, s, "inner", "end_action", "eeg", "") for m, s in itertools.product(metrics.MODELS, metrics.SPLITS)]
    + [(m, "within", "visualized", "action", "eeg-from-inner", "") for m in metrics.MODELS]
    + [("bandpower_lr", s, "inner", w, "eeg", "") for s in metrics.SPLITS for w in ("precue", "cue")]
    + [("bandpower_lr", s, "inner", "action", p, "") for s in metrics.SPLITS for p in ("eog", "emg", "eeg-noflag")]
    + [("signed_eog_lr", s, "inner", w, "eog", "") for s in metrics.SPLITS for w in ("cue", "action", "late_action")]
    + [(m, "loso", "inner", "action", p, "") for m in metrics.MODELS for p in ("eeg-notwin", "eeg-noother")]
    + [("bandpower_lr", s, c, "action", p, "") for s in metrics.SPLITS for c in ("inner", "pronounced")
       for p in ("eeg", "eeg64", "eeg32", "eeg16", "eeg8")]
)  # fmt: skip


def predictions(split, skill, seeds, rng, n_sub=10):
    """Predictions that copy the truth in a share ``skill`` of the trials and guess otherwise."""
    rows = [(f"sub-{s:02d}_ses-{e:02d}_t{t:03d}", s, e, f"sub-{s:02d}" + (f"_ses-{e:02d}" if split == "within" else ""), k, t % 4)
            for k in range(seeds) for s in range(1, n_sub + 1) for e in (1, 2, 3) for t in range(20)]  # fmt: skip
    d = pd.DataFrame(rows, columns=["trial_id", "subject", "session", "fold", "seed", "y_true"])
    logits = rng.normal(size=(len(d), 4))
    hit = rng.random(len(d)) < skill
    logits[hit, d["y_true"][hit]] += 5
    proba = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    return d.assign(y_pred=proba.argmax(1), **{f"p{i}": proba[:, i] for i in range(4)})


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root, rng = tmp_path_factory.mktemp("project"), np.random.default_rng(0)
    (root / "results/predictions").mkdir(parents=True)
    (root / "results/permutations").mkdir()
    for model, split, condition, window, picks, tail in ALL_RUNS:
        name = f"{model}__{split}__{condition}__{window}__{picks}{tail}"
        skill = 0.3 if model == "eegnet" and split == "within" and not tail else 0.0
        pred = predictions(split, skill, 3 if "net" in model else 1, rng)
        if picks in ("eeg-notwin", "eeg-noother"):
            pred = pred[pred["subject"].isin([4, 5, 6, 9])]
        pred.to_csv(root / f"results/predictions/{name}.csv", index=False)
        if "net" in model:
            folder = root / "experiments" / name
            folder.mkdir(parents=True)
            h = pd.DataFrame([(f, s, e, 1.4 - e / 50, 1.4 + (e - 8) ** 2 / 900, 0.25) for f in "ab" for s in (0, 1) for e in range(1, 21)],
                             columns=["fold", "seed", "epoch", "train_loss", "val_loss", "val_bacc"])  # fmt: skip
            h.to_csv(folder / "history.csv", index=False)
    null = [(i, s, v) for i in range(99) for s, v in zip(range(1, 11), rng.normal(0.25, 0.03, 10))]
    pd.DataFrame(null, columns=["permutation", "subject", "bacc"]).to_csv(
        root / "results/permutations/bandpower_lr__within__inner__action__eeg.csv", index=False)  # fmt: skip
    return root, *metrics.main(root)


def test_planted_skill_is_the_only_primary_success(project):
    _, tables, stats = project
    primary = stats["primary_tests"]
    assert len(primary) == 6
    supported = [r for r, v in primary.items() if v["p_holm"] < 0.05]
    assert supported == ["eegnet__within__inner__action__eeg"]
    s = tables["summary"].set_index("run_id")
    assert s.loc[supported[0], "mean"] == pytest.approx(0.3 + 0.7 * 0.25, abs=0.04)
    assert s.loc["dummy_most_frequent__loso__inner__action__eeg", "n_subjects"] == 10
    assert stats["training"][supported[0]]["best_epoch_median"] == 8


def test_every_score_stands_next_to_every_control(project):
    root = project[0]
    controls = pd.read_csv(root / "results/controls.csv")
    count = controls.groupby(["model", "split"])["control"].nunique()
    assert (count.xs("within", level="split") == 13).all() and (count.xs("loso", level="split") == 12).all()
    own = controls[controls["control"].isin(["primary", "end_action 2.5-3.5 s", "shuffled labels"])]
    assert all(r.run_id.startswith(r.model) for r in own.itertuples())
    twins = pd.read_csv(root / "results/twins.csv")
    assert twins.groupby("model")["subject"].apply(list).tolist() == [["4", "5", "6", "9", "mean"]] * 3
    assert "possible_decoding" not in (root / "results/stats.json").read_text()


def test_scores_follow_the_plan(project):
    root, tables, _ = project
    run = "eegnet__within__inner__action__eeg"
    pred = pd.read_csv(root / f"results/predictions/{run}.csv")
    one = pred[pred["subject"] == 3]
    by_hand = np.mean([
        np.mean([(g["y_pred"] == g["y_true"])[g["y_true"] == c].mean() for c in range(4)])
        for _, g in one.groupby(["fold", "seed"])
    ])  # fmt: skip
    per = tables["per_subject"].set_index(["run_id", "subject"])
    assert per.loc[(run, 3), "balanced_accuracy"] == pytest.approx(by_hand)
    lr = per.loc["bandpower_lr__within__inner__action__eeg"]
    null = pd.read_csv(root / "results/permutations/bandpower_lr__within__inner__action__eeg.csv")
    expected = (1 + (null[null["subject"] == 3]["bacc"] >= lr.loc[3, "balanced_accuracy"]).sum()) / 100
    assert lr.loc[3, "permutation_p"] == pytest.approx(expected)
    counts = tables["confusion"].groupby("run_id")["count"].sum()
    assert counts[run] == len(pred)


def test_statistics_helpers():
    assert metrics.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert metrics.signed_rank_p(np.zeros(10), "greater") == 1
    assert metrics.signed_rank_p(np.arange(1, 11) / 100, "greater") == pytest.approx(1 / 1024)
    low, high = metrics.bootstrap_ci(np.arange(10.0))
    assert low < 4.5 < high
    sure = pd.DataFrame({"y_true": [0, 1, 2, 3], "y_pred": 0, "p0": 1.0, "p1": 0.0, "p2": 0.0, "p3": 0.0})
    assert metrics.calibration(sure)[0]["ece"] == pytest.approx(0.75)


def test_repeated_predictions_are_refused(tmp_path):
    folder = tmp_path / "results/predictions"
    folder.mkdir(parents=True)
    d = predictions("loso", 0, 1, np.random.default_rng(0))
    pd.concat([d, d[:1]]).to_csv(folder / "eegnet__loso__inner__action__eeg.csv", index=False)
    with pytest.raises(ValueError, match="exactly once"):
        metrics.main(tmp_path)


def test_all_figures_are_drawn(project, monkeypatch, capsys):
    root = project[0]

    def fake_trials(subjects, window, picks):
        ids = [f"sub-{subjects[0]:02d}_ses-{e:02d}_t{t:03d}" for e in (1, 2, 3) for t in range(20)]
        X = np.random.default_rng(0).normal(size=(60, 8, 512)).cumsum(-1)
        return X, pd.DataFrame({"trial_id": ids}), {"times": np.arange(512) / 128}

    monkeypatch.setattr(ml_figures, "load_trials", fake_trials)
    ml_figures.main(root)
    assert "13 of 13 figures written" in capsys.readouterr().out
    assert len(list((root / "figures/ml").glob("*.png"))) == len(list((root / "figures/ml").glob("*.svg"))) == 13
