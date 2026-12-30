"""Checks of the models, splits and runner on synthetic data. Synthetic data never enters results/."""

import copy
import json

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import balanced_accuracy_score

from src.models.classical import BANDS, C_GRID, bandpower_lr, log_bandpower, signed_eog
from src.models.networks import NETWORKS, build
from src.training import deep, permute, run
from src.training.splits import check_folds, make_folds, other_participant, remove_participants, shuffle_labels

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
        # "visualized" trials are the same signals under new trial numbers, so the transfer score is known.
        moved = meta.assign(trial_id=meta["trial_id"].str.replace("_t", "_t9"))
        monkeypatch.setattr(run, "load_data", lambda a: (X, moved if a.condition == "visualized" else meta, info))
        monkeypatch.setitem(deep.SETTINGS, "loso", {"batch_size": 16, "max_epochs": 20, "patience": 10})
        argv = ["--condition", "pronounced", "--jobs", "1", "--device", "cpu", *argv]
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


@pytest.mark.parametrize("n_times", [320, 256])  # action, late_action
@pytest.mark.parametrize("n_chans", [128, 16, 8])  # 16 and 8 equal other kernel sizes in the networks
@pytest.mark.parametrize("name", NETWORKS)
def test_fast_layers_train_exactly_like_braindecode(name, n_chans, n_times):
    rng = torch.Generator().manual_seed(0)
    X = torch.randn(64, n_chans, n_times, generator=rng, dtype=torch.float64)
    y = torch.randint(0, 4, (64,), generator=rng)
    nets, losses = [], []
    for fast in (False, True):
        deep.seed_everything(0)
        net = build(name, n_chans, n_times, fast=fast).double()
        optimiser, trace = torch.optim.Adam(net.parameters(), lr=1e-3), []
        for step in range(12):
            batch = slice(16 * (step % 4), 16 * (step % 4 + 1))
            optimiser.zero_grad()
            loss = torch.nn.functional.cross_entropy(net(X[batch]), y[batch])
            loss.backward()
            optimiser.step()
            trace.append(loss.item())
        nets.append(net)
        losses.append(trace)
    slow, fast = nets
    np.testing.assert_allclose(losses[1], losses[0], atol=1e-11)
    assert losses[0][0] != losses[0][4]  # the weights did change
    assert list(slow.state_dict()) == list(fast.state_dict())
    # Looser than the losses: the bias of the first batch norm is cancelled by the second one, so its true gradient is 0,
    # and Adam enlarges its rounding noise to about 1e-10 (seen in that bias and the running mean after it).
    for key, value in slow.state_dict().items():
        torch.testing.assert_close(fast.state_dict()[key], value, atol=1e-8, rtol=0)
    slow.load_state_dict(fast.state_dict())
    torch.testing.assert_close(slow.eval()(X), fast.eval()(X), atol=1e-10, rtol=0)
    replaced = [k for k, m in fast.named_modules() if "forward" in vars(m)]
    assert len(replaced) == 2 and copy.deepcopy(fast)(X).isfinite().all()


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


def test_signed_eog_reads_gaze_direction_in_every_participant(runner):
    _, meta = synthetic(0.0)
    label, rng = meta["label"].to_numpy(), np.random.default_rng(0)
    sign = np.where(meta["subject"] % 2, 1.0, -1.0)  # temple electrodes swapped in some participants
    right, up = np.select([label == 2, label == 3], [1, -1]), np.select([label == 0, label == 1], [1, -1])
    X = rng.normal(scale=20, size=(len(meta), 4, 448)) + rng.normal(scale=200, size=(len(meta), 4, 1))
    gaze = 40 * (np.arange(448) >= 64)
    X[:, 0] += (sign * right)[:, None] * gaze
    X[:, 3] += up[:, None] * gaze
    F = signed_eog(X.astype(np.float32), SFREQ, np.stack([sign, np.ones(len(sign))], axis=1), (1.0, 3.5))
    assert F.shape == (len(meta), 2, 10)
    np.testing.assert_allclose(F[label == 2].mean((0, 2)), [40, 0], atol=3)
    np.testing.assert_allclose(F[label == 1].mean((0, 2)), [0, -40], atol=3)
    pred, _, name = runner(F, meta, "--model", "signed_eog_lr", "--split", "loso")
    assert name == "signed_eog_lr__loso__pronounced__action__eog" and score(pred) > 0.9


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
    for broken in (folds[:-1], [*folds, folds[0] | {"fold": "again"}]):
        with pytest.raises(ValueError, match="exactly once"):
            check_folds(broken, meta, "loso")


def test_twins_are_removed_from_training_and_validation(runner, monkeypatch):
    X, meta = synthetic(1.0)
    twins = {1: 3, 3: 1, 2: 5, 5: 2}
    folds = remove_participants(make_folds(meta, "loso"), meta, twins)
    check_folds(folds, meta, "loso", X, twins)
    assert [f["fold"] for f in folds] == ["sub-01", "sub-02", "sub-03", "sub-05"]
    assert set(meta["subject"].iloc[folds[0]["val"]]) == {2} and set(meta["subject"].iloc[folds[0]["train"]]) == {4, 5}
    with pytest.raises(ValueError, match="not exactly"):
        check_folds([f for f in make_folds(meta, "loso") if f["fold"] != "sub-04"], meta, "loso", X, twins)
    other = other_participant(make_folds(meta, "loso"), meta, twins)
    assert other == {1: 4, 2: 1, 3: 2, 5: 3}  # sub-01 validates on 2 and 3, so its first training participant is 4
    check_folds(remove_participants(make_folds(meta, "loso"), meta, other), meta, "loso", X, other)

    monkeypatch.setattr(run, "twin_list", lambda: twins)
    for without in ("twin", "other"):
        pred, _, name = runner(X, meta, "--model", "bandpower_lr", "--split", "loso", "--without", without)
        assert name.endswith(f"__eeg-no{without}") and set(pred["subject"]) == set(twins)


@pytest.mark.parametrize("model", ["bandpower_lr", "eegnet"])
def test_transfer_uses_the_same_models_on_the_held_out_session(runner, monkeypatch, model):
    monkeypatch.setitem(deep.SETTINGS, "within", {"batch_size": 16, "max_epochs": 2, "patience": 2})
    X, meta = synthetic(1.0, n_sub=2)
    pred, out, name = runner(X, meta, "--model", model, "--split", "within", "--transfer")
    moved = pd.read_csv(out / f"results/predictions/{model}__within__visualized__action__eeg-from-pronounced.csv")
    key, columns = ["fold", "seed", "trial_id"], ["fold", "seed", "y_true", "y_pred", "p0", "p1", "p2", "p3"]
    a, b = (d.sort_values(key).reset_index(drop=True)[columns] for d in (pred, moved))
    pd.testing.assert_frame_equal(a, b)  # same signals, same held-out model, same answer


# The five faulty inputs that the independent audit found to be accepted (verification/data_audit.md, m1).


def faulty(case, X, meta):
    folds = make_folds(meta, "loso")
    if case == "two test participants":
        folds[0]["test"], folds[0]["train"] = np.flatnonzero(meta["subject"].isin([1, 4])), np.flatnonzero(meta["subject"] == 5)
        folds = [f for f in folds if f["fold"] != "sub-04"]
    elif case == "same fold name":
        folds[1]["fold"] = folds[0]["fold"]
    elif case == "subject column":
        meta = meta.assign(subject=meta["subject"].replace({1: 2, 2: 1}))
    elif case == "copied trials":
        copy_of = meta[:4].assign(subject=5, session=3, trial_id=[f"sub-05_ses-03_t9{i}" for i in range(4)])
        X, meta = np.concatenate([X, X[:4]]), pd.concat([meta, copy_of], ignore_index=True)
        folds = make_folds(meta, "loso")
    elif case == "missing training rows":
        folds[0]["train"] = folds[0]["train"][:8]
    return folds, meta, X


@pytest.mark.parametrize("case,why", [
    ("two test participants", "more than one test participant"), ("same fold name", "same name"), ("subject column", "contradicts"),
    ("copied trials", "identical signals"), ("missing training rows", "not exactly the trials"),
])  # fmt: skip
def test_faulty_inputs_from_the_audit_are_refused(case, why):
    X, meta = synthetic(0.0)
    folds, meta, X = faulty(case, X, meta)
    with pytest.raises(ValueError, match=why):
        check_folds(folds, meta, "loso", X)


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
