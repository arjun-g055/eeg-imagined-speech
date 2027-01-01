"""Causal signal processing. The same code runs on a live chunk and on a stored recording, and gives the same samples."""

import numpy as np
from scipy.signal import butter, sosfilt

from src.vocoder.protocol import AUX, CHANNELS, SFREQ, WINDOW, window_count, window_start

BROAD = (1, 45)
BANDS = {"1-45 Hz": BROAD, "4-8 Hz": (4, 8), "8-13 Hz": (8, 13), "13-30 Hz": (13, 30), "30-45 Hz": (30, 45)}
SUB_BANDS = [(4, 8), (8, 13), (13, 30), (30, 45)]
N = len(CHANNELS)


class Causal:
    """A causal Butterworth band-pass of order 4 that keeps its state between chunks."""

    def __init__(self, band, n_channels, order=4):
        self.sos = butter(order, band, "bandpass", fs=SFREQ, output="sos")
        self.state = np.zeros((len(self.sos), n_channels, 2))
        self.started = False

    def __call__(self, x):
        if not x.shape[1]:
            return x
        if not self.started:  # start from a constant signal equal to the first sample: an offset gives no step
            self.offset, self.started = x[:, :1].copy(), True
        y, self.state = sosfilt(self.sos, x - self.offset, axis=-1, zi=self.state)
        return y


class Stream:
    """Raw chunks of 8 EEG, 2 EOG and 2 EMG channels in; filtered EEG, EOG and EMG out.

    ``eog_weights`` (8, 2) removes the part of each EEG channel that the two EOG channels predict. The EOG itself goes no
    further. ``band`` is the personal band, a second causal stage that only the word decoder uses.
    """

    def __init__(self, eog_weights=None, band=BROAD):
        self.eeg, self.eog, self.emg = Causal(BROAD, N), Causal(BROAD, 2), Causal((20, 110), 2)
        self.weights = np.zeros((N, 2)) if eog_weights is None else np.asarray(eog_weights)
        self.band = None if tuple(band) == BROAD else Causal(band, N)

    def __call__(self, raw):
        if raw.shape[0] != N + len(AUX):
            raise ValueError(f"expected {N + len(AUX)} channels, got {raw.shape[0]}")
        raw = np.asarray(raw, float)
        measured, eog = self.eeg(raw[:N]), self.eog(raw[N : N + 2])
        eeg = measured - self.weights @ eog
        return dict(measured=measured, eeg=eeg, decoder=eeg if self.band is None else self.band(eeg), eog=eog, emg=self.emg(raw[N + 2 :]))


def cut(x, start, n_samples):
    """All one-second windows of the segment: (windows, channels, 250)."""
    return np.stack([x[:, start + a : start + a + WINDOW] for a in map(window_start, range(window_count(n_samples)))])


def covariances(X, bands):
    """(windows, bands, ch, ch) from each window alone: linear trend removed, Hann taper, sum over the band."""
    t = np.linspace(-1, 1, X.shape[-1])
    X = X - X.mean(-1, keepdims=True)
    X = X - (X @ t / (t @ t))[..., None] * t
    F = np.fft.rfft(X * np.hanning(X.shape[-1]), axis=-1)
    f = np.fft.rfftfreq(X.shape[-1], 1 / SFREQ)
    parts = [F[..., (f >= low) & (f < high)] for low, high in bands]
    return np.stack([(k @ k.conj().swapaxes(-1, -2)).real for k in parts], 1) / X.shape[-1]


def log_power(X, bands=SUB_BANDS):
    """(windows, bands, ch)"""
    return np.log(np.diagonal(covariances(X, bands), axis1=-2, axis2=-1) + 1e-9)


# ---------- artifacts ----------


def sizes(eeg, eog, emg):
    """Artifact size of each window: EOG and EEG peak to peak, EMG root mean square, in microvolts."""
    return np.c_[np.ptp(eog, axis=-1), np.sqrt((emg**2).mean(-1)), np.ptp(eeg, axis=-1).max(-1)]


SIZE_NAMES = [*AUX, "EEG"]


def artifact_limits(S, k=6):
    """Median plus k robust standard deviations of each size, from calibration training windows. A flat channel has no limit."""
    middle = np.median(S, 0)
    spread = 1.4826 * np.median(np.abs(S - middle), 0)
    return [float(m + k * s) if s > 1e-6 else None for m, s in zip(middle, spread)]


def exceeded(S, limits):
    """(windows, sizes) True where a window is above its limit."""
    return S > np.array([np.inf if v is None else v for v in limits])


def eog_regression(eeg, eog):
    """Least-squares weights (8, 2) of the EOG channels in each EEG channel."""
    if np.ptp(eog) < 1e-9:
        return np.zeros((len(eeg), 2))
    return np.linalg.lstsq(eog.T, eeg.T, rcond=None)[0].T


def eog_share(eeg, eog):
    """Share of the variance of each EEG channel that the EOG channels explain."""
    residual = eeg - eog_regression(eeg, eog) @ eog
    return 1 - residual.var(-1) / np.maximum(eeg.var(-1), 1e-12)
