"""The frozen finalists (documentation/phase4/plan.md, amendment 3). Research prototype. Not a medical device."""

from dataclasses import replace

import numpy as np

from src.phase4 import baselines, nets, neuro

RIEMANN16 = {"features": [["riemann", {"k": 16}]], "live": True}


def clipped(task):
    """Limit each electrode to 5 robust standard deviations of its training samples (no labels), then decode."""
    limit = 5 * 1.4826 * np.median(np.abs(task.X), axis=(0, 2), keepdims=True)
    task = replace(task, X=task.X.clip(-limit, limit), X_test=task.X_test.clip(-limit, limit))
    fit = neuro.decode if "features" in task.params else nets.fit_predict if "kernels" in task.params else baselines.decoder
    return fit(task)


FINALISTS = {
    "riemann16": dict(fit_predict=clipped, params=RIEMANN16, workers=4),
    "multiscale_net": dict(fit_predict=clipped, params={"kernels": [17, 33, 65, 97], "tag": "final"}, seeds=(0, 1, 2), workers=4),
    "reference": dict(fit_predict=clipped, params={"decoder": "riemann"}, workers=4),
}
FINAL = "riemann16"  # by the rule in the plan: held-back kappa without agu_trad +1.8, network +0.4 (reference +2.9)


def early(task):
    """Only the first ``seconds`` of each trial."""
    n = int(task.params["seconds"] * 128)
    return clipped(replace(task, X=task.X[..., :n], X_test=task.X_test[..., :n]))


def controls():
    """Final method on the sealed people without the information that it should use. Runs once, after the final test."""
    from src.phase4.data import SEALED
    from src.phase4.harness import experiment

    fit, params = FINALISTS[FINAL]["fit_predict"], FINALISTS[FINAL]["params"]
    both = dict(people="sealed", family="final_control", workers=4)
    experiment("final_shuffled", fit_predict=fit, params=params | {"shuffle": True}, seeds=range(20), **both)
    experiment("final", fit_predict=fit, params=params, part="pre", **both)
    for part in ("eog", "emg"):
        experiment("final", fit_predict=fit, params=params, part=part, conditions=["araya_covert"], **both)
    for seconds in (1, 2, 3, 4):
        experiment("final_early", fit_predict=early, params=params | {"seconds": seconds}, **both)
    # Positive control: the same people and method with spoken and whispered words. Muscles can help here.
    aloud = {c: SEALED["araya_covert"] for c in ("araya_overt", "araya_minimallyovert")}
    SEALED.update(aloud)
    for part in ("eeg", "emg"):
        experiment("final_aloud", fit_predict=fit, params=params, part=part, conditions=list(aloud), **both)
