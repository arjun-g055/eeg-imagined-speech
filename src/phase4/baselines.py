"""Known decoders on the development people. ``uv run python -m src.phase4.baselines``"""

import sys

import numpy as np

from src.decoding.core import band_covariances
from src.decoding.models import make_decoder
from src.phase4.harness import experiment


def decoder(task):
    C, T = (band_covariances(x, 128)[:, :5] for x in (task.X, task.X_test))
    return make_decoder(task.params["decoder"]).fit(C, task.y).predict_proba(T)


def noise(task):
    """No information: the floor of the log."""
    return np.random.default_rng([task.seed, task.subject, task.fold]).dirichlet(np.ones(task.classes), len(task.X_test))


if __name__ == "__main__":
    CONDITIONS = sys.argv[1:] or None
    experiment("noise", "control", noise, conditions=CONDITIONS, seeds=range(5))
    for d in ("lda", "logreg", "riemann", "fbcsp"):
        experiment(d, "classical", decoder, {"decoder": d}, conditions=CONDITIONS, workers=5)
