import numpy as np
import pandas as pd
import pytest

from src.evaluation import phase3_test as t


def fake(planted):
    def load(subject, clean=True):
        rng = np.random.default_rng(subject)
        label = np.concatenate([rng.permutation(list(t.WORDS)) for _ in range(30)])
        X = rng.normal(size=(len(label), 6, 448))
        if planted:  # one word has more 10 Hz power at one electrode
            X[label == 8, 2] += 1.0 * np.sin(2 * np.pi * 10 * np.arange(448) / 128)
        n = np.arange(len(label))
        meta = pd.DataFrame({"trial_id": n, "cue_group": n, "order": n, "label": label, "word": [t.WORDS[c] for c in label]})
        return X, meta, {"ch_names": t.CHANNELS, "fixed8": None, "sfreq": 128}

    return load


@pytest.mark.parametrize("planted", [True, False])
def test_finds_a_planted_word_and_stays_at_chance_on_noise(monkeypatch, planted):
    monkeypatch.setattr(t, "load", fake(planted))
    r = [t.person((s, 1, True)) for s in range(1, 5)]
    approach, shuffled = np.mean([x[0]["approach"] for x in r]), np.mean([x[2] for x in r])
    assert 0.4 < shuffled < 0.6
    if planted:
        assert approach > 0.85 and all("adelante" in c["words"] for x in r for c in x[1])
        assert approach > np.mean([x[0]["standard"] for x in r]) + 0.1
    else:
        assert 0.4 < approach < 0.6
