"""Decoders on band covariances: C has shape (trials, bands, ch, ch), from ``src.decoding.core.band_covariances``.

``lda_fit`` is one closed-form, batched shrinkage LDA. The selection grid and ``make_decoder("lda")`` both use it.
"""

import numpy as np
from pyriemann.spatialfilters import CSP
from pyriemann.tangentspace import TangentSpace
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.decoding.core import log_power

RIDGE = 0.1  # fixed share of the mean variance added to each covariance before matrix logarithms and CSP


def lda_fit(X, y, n_classes):
    """X (..., n, p), y (n,) in 0..n_classes-1 -> weights W (..., n_classes, p) and offsets b (..., n_classes).

    Scores are X @ W' + b. Equal priors. Features are scaled by their training mean and within-class SD; the pooled
    within-class covariance has Ledoit-Wolf shrinkage. All statistics come from the rows given here.
    """
    n, p = X.shape[-2:]
    onehot = np.eye(n_classes)[y]
    M = np.swapaxes(onehot / onehot.sum(0), 0, 1) @ X  # class means
    R = X - onehot @ M
    sd = np.sqrt((R**2).mean(-2, keepdims=True)) + 1e-9
    R = R / sd
    centre = M.mean(-2, keepdims=True)
    D = (M - centre) / sd
    small = p <= n
    G = np.swapaxes(R, -1, -2) @ R if small else R @ np.swapaxes(R, -1, -2)  # same non-zero eigenvalues
    s2 = (G**2).sum((-1, -2)) / n**2  # squared Frobenius norm of the covariance, whose mean variance is 1
    beta = (((R**2).sum(-1) ** 2).sum(-1) / n - s2) / (p * n)
    delta = s2 / p - 1
    a = np.clip(np.where(delta > 0, beta / np.maximum(delta, 1e-12), 1), 1e-3, 1)[..., None, None]
    if small:
        W = np.linalg.solve((1 - a) / n * G + a * np.eye(p), np.swapaxes(D, -1, -2))
        W = np.swapaxes(W, -1, -2)
    else:  # Woodbury identity: solve in the space of trials
        K = a * np.eye(n) + (1 - a) / n * G
        W = (D - (1 - a) / n * np.swapaxes(np.linalg.solve(K, R @ np.swapaxes(D, -1, -2)), -1, -2) @ R) / a
    offset = -0.5 * (W * D).sum(-1) - ((W / sd) * centre).sum(-1)
    return W / sd, offset


class ShrinkageLDA(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.classes_, codes = np.unique(y, return_inverse=True)
        self.coef_, self.intercept_ = lda_fit(np.asarray(X, float), codes, len(self.classes_))
        return self

    def decision_function(self, X):
        return np.asarray(X, float) @ self.coef_.T + self.intercept_

    def predict_proba(self, X):
        s = self.decision_function(X)
        e = np.exp(s - s.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(1)]


def flat_log_power(C):
    return log_power(C).reshape(len(C), -1)


def ridge(C):
    """Each covariance alone: scaled to double precision and made positive definite. Learns nothing."""
    C = np.asarray(C, float)
    mean = np.trace(C, axis1=-2, axis2=-1)[..., None, None] / C.shape[-1]
    return C + RIDGE * mean * np.eye(C.shape[-1])


class PerBand(TransformerMixin, BaseEstimator):
    """Fit one copy of a covariance transformer to each band and join the features."""

    def __init__(self, kind="csp"):
        self.kind = kind

    def fit(self, C, y=None):
        n = min(4, C.shape[-1])
        self.steps_ = [(CSP(nfilter=n) if self.kind == "csp" else TangentSpace(metric="riemann")).fit(ridge(C[:, b]), y)
                       for b in range(C.shape[1])]  # fmt: skip
        return self

    def transform(self, C):
        return np.concatenate([s.transform(ridge(C[:, b])) for b, s in enumerate(self.steps_)], 1)


def make_decoder(name):
    if name == "lda":
        return make_pipeline(FunctionTransformer(flat_log_power), ShrinkageLDA())
    if name == "logreg":  # scikit-learn's default penalty: nothing to tune on the test fold
        return make_pipeline(FunctionTransformer(flat_log_power), StandardScaler(),
                             LogisticRegression(class_weight="balanced", max_iter=2000))  # fmt: skip
    if name == "fbcsp":
        return make_pipeline(PerBand("csp"), ShrinkageLDA())
    if name == "riemann":
        return make_pipeline(PerBand("tangent"), ShrinkageLDA())
    raise ValueError(name)
