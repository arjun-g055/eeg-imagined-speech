import numpy as np
import pandas as pd

from src.evaluation.confirm_phase2 import compare, holm, tests as planned


def test_holm_and_direction():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert len(list(planned())) == 14
    rows = [(s, a, v + s / 1000) for s in range(10) for a, v in (("stability", 0.6), ("fixed", 0.5))]
    t = pd.DataFrame(rows, columns=["subject", "arm", "score"]).assign(condition="bcic")
    assert compare(t, "bcic", "stability", "fixed", np.random.default_rng(0))["p"] < 0.01
    assert compare(t, "bcic", "fixed", "stability", np.random.default_rng(0))["p"] > 0.99
