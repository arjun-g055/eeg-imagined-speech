"""Checks of the models, splits and runner on synthetic data. Synthetic data never enters results/."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score

from src.models.classical import BANDS, C_GRID, bandpower_lr, log_bandpower
from src.training import deep, permute, run
from src.training.splits import check_folds, make_folds, shuffle_labels

SFREQ, N_CH, N_T = 128.0, 6, 192


def synthetic(signal, n_sub=5, n_ses=3, n_run=2, n_trial=16, seed=0):
    """Noise EEG shaped like the loader's output; ``signal`` adds a 10 Hz rhythm on one channel per class."""
    rng = np.random.default_rng(seed)
    rows = [
        (f"sub-{s:02d}_ses-{e:02d}_t{(r - 1) * n_trial + t:03d}", s, e, r, label)
        for s in range(1, n_sub + 1)
        for e in range(1, n_ses + 1)
        for r in range(1, n_run + 1)
        for t, label in enumerate(rng.permutation(np.arange(n_trial) % 4))
    ]
    meta = pd.DataFrame(rows, columns=["trial_id", "subject", "session", "run", "label"])
    meta["emg_flag_authors"] = np.arange(len(meta)) % 10 == 0
    X = rng.normal(scale=10, size=(len(meta), N_CH, N_T)).astype(np.float32)
    rhythm = 10 * np.sin(2 * np.pi * 10 * np.arange(N_T) / SFREQ)
    X[np.arange(len(meta)), meta["label"]] += signal * rhythm.astype(np.float32)
    return X, meta


@pytest.fixture
def runner(tmp_path, monkeypatch):
    """Run src.training.run on synthetic data in a temporary folder and return (predictions, folder)."""

    def go(X, meta, *argv):
        info = {"sfreq": SFREQ, "ch_names": [], "times": []}
        monkeypatch.setattr(run, "load_data", lambda a: (X, meta, info))
        monkeypatch.setitem(deep.SETTINGS, "loso", {"batch_size": 16, "max_epochs": 20, "patience": 10})
        argv = ["--condition", "pronounced", "--jobs", "1", *argv]
        run.main(argv, out=tmp_path)
        name = run.run_id(run.parse(argv))
        return pd.read_csv(tmp_path / f"results/predictions/{name}.csv"), tmp_path, name

    return go


def score(pred):
    return balanced_accuracy_score(pred["y_true"], pred["y_pred"])


# Learning


@pytest.mark.parametrize("split", ["within", "loso"])
def test_bandpower_lr_learns_planted_signal_but_not_noise_or_shuffled_labels(runner, split):
    args = ("--model", "bandpower_lr", "--split", split)
    assert score(runner(*synthetic(1.0), *args)[0]) > 0.9
    assert abs(score(runner(*synthetic(1.0), *args, "--shuffled")[0]) - 0.25) < 0.1
    # Noise needs its own folder name, so use another window label.
    assert abs(score(runner(*synthetic(0.0), *args, "--window", "cue")[0]) - 0.25) < 0.08


@pytest.mark.parametrize("model", ["eegnet", "eegtcnet"])
def test_networks_learn_planted_signal_but_not_noise(runner, model):
    args = ("--model", model, "--split", "loso")
    assert score(runner(*synthetic(1.5), *args)[0]) > 0.6
    assert abs(score(runner(*synthetic(0.0), *args, "--window", "cue")[0]) - 0.25) < 0.08


def test_same_seed_same_result_on_cpu():
    X, meta = synthetic(1.0, n_sub=4)
    y, fold = meta["label"].to_numpy(), make_folds(meta, "loso")[0]
    args = (X, y, fold["train"], fold["val"])
    out = []
    for seed in (3, 3, 4):
        net, stats, _ = deep.fit("eegnet", *args, seed, "cpu", batch_size=32, max_epochs=3, patience=3)
        out.append(deep.predict_proba(net, stats, X[fold["test"]], "cpu"))
    np.testing.assert_array_equal(out[0], out[1])
    assert not np.allclose(out[0], out[2])


def test_early_stopping_restores_the_best_epoch():
    X, meta = synthetic(0.0, n_sub=4)
    y, fold = meta["label"].to_numpy(), make_folds(meta, "loso")[0]
    net, (mean, std), history = deep.fit(
        "eegnet", X, y, fold["train"], fold["val"], 0, "cpu", batch_size=16, max_epochs=60, patience=4
    )
    best = history["val_loss"].idxmin()
    assert len(history) == best + 1 + 4  # stopped by patience, not by the epoch limit
    proba = deep.predict_proba(net, (mean, std), X[fold["val"]], "cpu")
    loss = -np.log(proba[np.arange(len(proba)), y[fold["val"]]]).mean()
    assert loss == pytest.approx(history["val_loss"][best], abs=1e-4)


# Statistics from training rows only


def test_scaler_statistics_come_from_training_rows_only():
    X, meta = synthetic(0.0)
    y, fold = meta["label"].to_numpy(), make_folds(meta, "loso")[0]
    X[fold["test"]] += 1000  # would dominate any statistic that touched the test rows
    X[fold["val"]] += 500
    _, (mean, std), _ = deep.fit(
        "eegnet", X, y, fold["train"], fold["val"], 0, "cpu", batch_size=64, max_epochs=1, patience=1
    )
    np.testing.assert_allclose(mean[0, :, 0], X[fold["train"]].mean((0, 2), dtype=np.float64), rtol=1e-4)
    np.testing.assert_allclose(std[0, :, 0], X[fold["train"]].std((0, 2), dtype=np.float64), rtol=1e-4)

    clf = bandpower_lr(SFREQ, 2)
    clf.fit(X[fold["train"]], y[fold["train"]], clf__groups=meta["subject"].to_numpy()[fold["train"]])
    features = log_bandpower(X[fold["train"]], SFREQ)
    np.testing.assert_allclose(clf["clf"].best_estimator_["scale"].mean_, features.mean(0), rtol=1e-6)


def test_log_bandpower_puts_a_10_hz_rhythm_in_alpha():
    x = 10 * np.sin(2 * np.pi * 10 * np.arange(N_T) / SFREQ)[None, None]
    for n in (64, N_T):  # 64 samples is the 0.5 s cue window
        assert log_bandpower(x[..., :n], SFREQ).argmax() == list(BANDS).index("alpha")


def test_alpha_grid_matches_the_planned_C_values():
    grid = bandpower_lr(SFREQ, 3)["clf"].param_grid["lr__alpha"]
    assert sorted(1 / a for a in grid) == pytest.approx(sorted(C_GRID))


# Split integrity


@pytest.mark.parametrize("split,n_folds", [("within", 15), ("loso", 5)])
def test_correct_splits_pass(split, n_folds):
    meta = synthetic(0.0)[1]
    folds = make_folds(meta, split)
    check_folds(folds, meta, split)
    assert len(folds) == n_folds
    f = folds[0]
    assert meta.iloc[f["val"]].groupby(["subject", "session", "run"]).ngroups == (1 if split == "within" else 2 * 3 * 2)


def move(fold, row, src, dst):
    fold[src] = np.setdiff1d(fold[src], [row])
    fold[dst] = np.append(fold[dst], row)


@pytest.mark.parametrize("split", ["within", "loso"])
def test_shared_trial_is_caught(split):
    meta = synthetic(0.0)[1]
    folds = make_folds(meta, split)
    folds[0]["train"] = np.append(folds[0]["train"], folds[0]["test"][0])
    with pytest.raises(ValueError, match="trial shared"):
        check_folds(folds, meta, split)


def test_shared_session_is_caught():
    meta = synthetic(0.0)[1]
    folds = make_folds(meta, "within")
    a, b = folds[0], folds[1]
    row = a["test"][0]  # keep every trial tested once, but split one session over train and test
    a["test"] = a["test"][1:]
    a["train"] = np.append(a["train"], row)
    b["test"] = np.append(b["test"], row)
    with pytest.raises(ValueError, match="session shared"):
        check_folds(folds, meta, "within")


def test_shared_validation_run_is_caught():
    meta = synthetic(0.0)[1]
    folds = make_folds(meta, "within")
    move(folds[0], folds[0]["val"][0], "val", "train")
    with pytest.raises(ValueError, match="run shared"):
        check_folds(folds, meta, "within")


@pytest.mark.parametrize("dst", ["train", "val"])
def test_shared_subject_is_caught(dst):
    meta = synthetic(0.0)[1]
    folds = make_folds(meta, "loso")
    move(folds[0], folds[0]["test"][0], "test", dst)
    with pytest.raises(ValueError, match="subject shared"):
        check_folds(folds, meta, "loso")


def test_trials_tested_twice_or_never_are_caught():
    meta = synthetic(0.0)[1]
    folds = make_folds(meta, "loso")
    for broken in (folds[:-1], folds + folds[:1]):
        with pytest.raises(ValueError, match="exactly once"):
            check_folds(broken, meta, "loso")


def test_shuffle_permutes_training_labels_within_session_only():
    meta = synthetic(0.0)[1]
    y, fold = meta["label"].to_numpy(), make_folds(meta, "loso")[0]
    seen = np.concatenate([fold["train"], fold["val"]])
    out = shuffle_labels(y, meta, seen, np.random.default_rng(0))
    np.testing.assert_array_equal(out[fold["test"]], y[fold["test"]])
    assert (out[seen] != y[seen]).mean() > 0.6
    count = lambda labels: meta.assign(label=labels).groupby(["subject", "session"])["label"].value_counts()
    pd.testing.assert_series_equal(count(out).sort_index(), count(y).sort_index())


# Runner


def test_runner_writes_the_contract_and_resumes(runner, capsys):
    X, meta = synthetic(1.0)
    args = ("--model", "eegnet", "--split", "loso")
    pred, out, name = runner(X, meta, *args)
    assert name == "eegnet__loso__pronounced__action__eeg"
    assert list(pred) == "trial_id subject session fold seed y_true y_pred p0 p1 p2 p3".split()
    assert len(pred) == 3 * len(meta) and not pred.duplicated(["trial_id", "seed"]).any()
    np.testing.assert_array_equal(pred[["p0", "p1", "p2", "p3"]].to_numpy().argmax(1), pred["y_pred"])
    truth = meta.set_index("trial_id")["label"]
    np.testing.assert_array_equal(truth[pred["trial_id"]], pred["y_true"])
    history = pd.read_csv(out / f"experiments/{name}/history.csv")
    assert list(history) == "fold seed epoch train_loss val_loss val_bacc".split()

    # Remove one finished fit: only that one is repeated, and it gives the same answer.
    path = out / f"results/predictions/{name}.csv"
    lost = (pred["fold"] == "sub-02") & (pred["seed"] == 1)
    pred[~lost].to_csv(path, index=False)
    capsys.readouterr()
    again = runner(X, meta, *args)[0]
    assert "1 fits to do, 14 kept" in capsys.readouterr().out
    key = ["seed", "trial_id"]
    pd.testing.assert_frame_equal(
        again.sort_values(key).reset_index(drop=True), pred.sort_values(key).reset_index(drop=True)
    )
    assert not pd.read_csv(out / f"experiments/{name}/history.csv").duplicated(["fold", "seed", "epoch"]).any()
    config = json.loads((out / f"experiments/{name}/config.json").read_text())
    assert len(config["fits"]) == 15 and len(config["sessions"]) == 2

    # Seeds can be added later without repeating the finished ones.
    assert set(runner(X, meta, *args, "--seeds", "0", "1", "2", "3")[0]["seed"]) == {0, 1, 2, 3}
    assert "5 fits to do, 15 kept" in capsys.readouterr().out

    # Complete: nothing runs. Different data: refused.
    runner(X, meta, *args)
    assert "already complete" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="n_trials"):
        runner(X[:-16], meta[:-16], *args)


def test_permutation_null_is_centred_on_chance(runner):
    X, meta = synthetic(1.0, n_sub=2)
    out = runner(X, meta, "--model", "bandpower_lr", "--split", "within")[1]
    permute.main(["--split", "within", "--condition", "pronounced", "--n", "20", "--jobs", "1"], out=out)
    null = pd.read_csv(out / "results/permutations/bandpower_lr__within__pronounced__action__eeg.csv")
    assert len(null) == 20 * 2 and abs(null["bacc"].mean() - 0.25) < 0.05
