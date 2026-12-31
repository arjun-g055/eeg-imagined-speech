import numpy as np
import pytest

from src.phase4 import data, harness


def test_sealed_and_held_back_people_do_not_load(monkeypatch):
    monkeypatch.delenv("PHASE4_UNLOCK", raising=False)
    for groups in (data.HELD_BACK, data.SEALED):
        for condition, people in groups.items():
            with pytest.raises(PermissionError):
                data.load(condition, people[0])
    with pytest.raises(PermissionError):
        data.load("araya_overt", 4)
    monkeypatch.setenv("PHASE4_UNLOCK", "held_back")
    with pytest.raises(PermissionError):
        data.load("areeg", 0)


def test_groups_do_not_overlap():
    for condition, people in data.DEV.items():
        assert not set(people) & set(data.HELD_BACK.get(condition, [])) and not set(people) & set(data.SEALED.get(condition, []))


def test_experiment_scores_an_oracle_and_logs(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    y = np.concatenate([rng.permutation(4) for _ in range(30)])
    X = rng.normal(size=(120, 3, 64)).astype(np.float32)
    X[np.arange(120), 0, y] += 20
    meta = data.frame("coretto", 1, 1, 1, [data.COLOURS[i] for i in y], data.COLOURS, np.arange(120))
    monkeypatch.setattr(harness, "load", lambda *a: (X, meta, {"ch_names": ["a", "b", "c"]}))
    monkeypatch.setattr(harness, "OUT", tmp_path)
    monkeypatch.setattr(harness, "LOG", tmp_path / "log.csv")

    def oracle(task):
        assert not hasattr(task, "y_test") and all(set(a).isdisjoint(b) for a, b in task.inner())
        return np.eye(4)[task.X_test[:, 0, :4].argmax(1)] + 1e-3

    def broken(task):
        raise ValueError("no")

    t = harness.experiment("oracle", "test", oracle, conditions=["coretto"])
    assert (t.kappa == 1).all()
    with pytest.raises(RuntimeError):
        harness.experiment("broken", "test", broken, conditions=["coretto"])
    log = (tmp_path / "log.csv").read_text()
    assert "oracle" in log and "broken" in log  # failures stay in the log


def test_labels_of_other_people_are_blocked_where_the_order_is_shared():
    task = harness.Task("agu_trad", 1, 0, 0, None, None, None, None, {}, 4, {})
    with pytest.raises(PermissionError):
        next(task.others())
