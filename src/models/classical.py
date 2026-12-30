"""Guessing baselines and log band power + logistic regression."""

import numpy as np
from scipy.signal import welch
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "low_gamma": (30, 40)}
C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def log_bandpower(X, sfreq):
    """Trials x channels x time -> trials x (channels * bands). Uses each trial alone, so it learns nothing."""
    X = np.asarray(X, dtype=np.float64)
    freqs, psd = welch(X, fs=sfreq, nperseg=min(int(sfreq), X.shape[-1]))
    power = [psd[..., (freqs >= lo) & (freqs < hi)].mean(-1) for lo, hi in BANDS.values()]
    return np.log(np.stack(power, -1) + 1e-12).reshape(len(X), -1)


def tuned_logreg(n_groups):
    """Scaler + L2 logistic regression; C chosen by grouped cross-validation inside the training data."""
    pipe = Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(solver="lbfgs", max_iter=2000))])
    # scikit-learn 1.10 deprecates C in favour of alpha = 1/C. Strongest penalty first, so it wins ties.
    grid = {"lr__alpha": [1 / c for c in C_GRID]}
    return GridSearchCV(pipe, grid, scoring="balanced_accuracy", cv=GroupKFold(min(5, n_groups)))


def bandpower_lr(sfreq, n_groups):
    """Fit with ``fit(X, y, clf__groups=groups)``."""
    features = FunctionTransformer(log_bandpower, kw_args={"sfreq": sfreq})
    return Pipeline([("bandpower", features), ("clf", tuned_logreg(n_groups))])


def signed_eog(X, sfreq, signs, window):
    """Trials x (horizontal, vertical) x 0.25 s bins: gaze direction, which band power cannot show.

    X holds EXG3-6 from 0 s to the end of ``window``; ``signs`` (trials x 2) make right and up positive in every
    participant. Each trial is referred to its own mean over 0-0.5 s, just before the cue.
    """
    eye = np.stack([X[:, 0] - X[:, 1], X[:, 3] - X[:, 2]], axis=1).astype(np.float64) * np.asarray(signs)[..., None]
    eye -= eye[..., : round(0.5 * sfreq)].mean(-1, keepdims=True)
    eye = eye[..., round(window[0] * sfreq) : round(window[1] * sfreq)]
    return eye.reshape(len(X), 2, -1, round(0.25 * sfreq)).mean(-1).astype(np.float32)


def flatten(X):
    return X.reshape(len(X), -1)


def signed_eog_lr(n_groups):
    """Fit with ``fit(X, y, clf__groups=groups)`` on the output of ``signed_eog``."""
    return Pipeline([("flatten", FunctionTransformer(flatten)), ("clf", tuned_logreg(n_groups))])


def dummy(name, seed):
    return DummyClassifier(strategy=name.removeprefix("dummy_"), random_state=seed)
