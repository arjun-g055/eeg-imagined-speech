"""Signal sources. ``read(n)`` gives at most n new samples (12 channels, microvolts) and never a sample twice.

Simulated: a random generator. Prerecorded: a stored recording of a real person. Live: an LSL stream.
"""

import time

import numpy as np
from scipy.signal import butter, sosfilt

from src.vocoder.pipeline import SUB_BANDS
from src.vocoder.protocol import AUX, CHANNELS, SFREQ

NAMES = CHANNELS + AUX


class Paced:
    """Releases samples by the clock. ``speed`` None releases them at once."""

    def __init__(self, speed=1.0, clock=time.monotonic):
        self.speed, self._clock, self._last, self._due, self.position = speed, clock, None, 0.0, 0

    def _allowed(self, n):
        if self.speed is None:
            return n
        now = self._clock()
        if self._last is not None:
            self._due = min(self._due + (now - self._last) * self.speed * SFREQ, 2 * SFREQ)  # no long burst after a delay
        self._last = now
        k = min(n, int(self._due))
        self._due -= k
        return k

    def close(self):
        pass


class Simulated(Paced):
    """SIMULATION. Random signals with a band-power difference between the words that we chose. It is not EEG of a person.

    One participant number gives one set of patterns. Both groups have the same settings: no benefit of feedback is
    built in. ``effect`` 0 removes the word difference.
    """

    def __init__(self, person, words, session=0, effect=0.045, speed=1.0, clock=time.monotonic):
        super().__init__(speed, clock)
        fixed, self.rng = np.random.default_rng([7, person]), np.random.default_rng([8, person, session])
        self.words = list(words)
        self.size = effect * fixed.uniform(0.6, 1.3)
        self.maps = fixed.normal(size=(len(self.words), 4, 8)) * fixed.uniform(0.5, 1, (len(self.words), 1, 1))
        self.maps = self.maps + 0.35 * np.random.default_rng([9, person, session]).normal(size=self.maps.shape)  # change between days
        self.intent = np.array([-0.10, -0.25, -0.20, 0.25])[:, None] * np.array([1.2, 1.3, 1, 1, 0.8, 0.8, 1, 0.7])
        self.mix = np.eye(8) + 0.25 * fixed.uniform(0, 1, (8, 8))
        self.leak = np.array([[0.20, 0.35], [0.10, 0.15], [0.12, 0.08], [0.02, 0.03], [0.02, 0.30], [0.01, 0.12], [-0.10, 0.15], [-0.02, 0.03]])
        self.amplitude = np.array([4.0, 5.0, 3.0, 1.6])[:, None]
        self.filters = [[butter(2, b, "bandpass", fs=SFREQ, output="sos"), None] for b in SUB_BANDS]
        self.noise = [butter(1, 3, "lowpass", fs=SFREQ, output="sos"), None]
        self.muscle = [butter(2, 20, "highpass", fs=SFREQ, output="sos"), None]
        self.word, self.active, self.evoked = None, False, None
        self.ahead = np.zeros((4, 3 * SFREQ))  # eye and muscle events that have started

    def task(self, screen, word=None, kind=None):
        """The simulated person reacts to the screen."""
        self.active = screen == "cross" and kind == "imagery"
        self.word = self.words.index(word) if self.active else None
        if screen == "word":
            self.evoked = self.position

    def _filtered(self, pair, x):
        sos, state = pair
        if state is None:
            state = np.zeros((len(sos), x.shape[0], 2))
        y, pair[1] = sosfilt(sos, x, axis=-1, zi=state)
        return y

    def _events(self, n):
        t = np.arange(SFREQ) / SFREQ
        for _ in range(self.rng.poisson(0.08 * n / SFREQ)):  # blinks
            at = self.rng.integers(0, n)
            self.ahead[1, at : at + SFREQ] += self.rng.uniform(120, 260) * np.exp(-(((t - 0.2) / 0.07) ** 2))
        for _ in range(self.rng.poisson(0.05 * n / SFREQ)):  # eye movements
            at = self.rng.integers(0, n)
            self.ahead[0, at : at + SFREQ] += self.rng.choice([-1, 1]) * self.rng.uniform(50, 120) * np.exp(-3 * t)
        for _ in range(self.rng.poisson(0.03 * n / SFREQ)):  # facial muscles
            at, length = self.rng.integers(0, n), self.rng.integers(60, SFREQ)
            self.ahead[2:, at : at + length] += self.rng.uniform(15, 40)
        now = self.ahead[:, :n].copy()
        self.ahead = np.c_[self.ahead[:, n:], np.zeros((4, n))]
        return now

    def read(self, n):
        n = min(self._allowed(n), SFREQ)
        if not n:
            return np.empty((12, 0))
        gain = np.ones((4, 8))
        if self.active:
            gain = np.maximum(gain + self.intent + self.size * self.maps[self.word], 0.1)
        x = 9 * self._filtered(self.noise, self.rng.normal(size=(8, n))) + self.rng.normal(scale=1.2, size=(8, n))
        for b, pair in enumerate(self.filters):
            sd = np.sqrt((SUB_BANDS[b][1] - SUB_BANDS[b][0]) / (SFREQ / 2))  # standard deviation of filtered white noise
            x += self.amplitude[b] * gain[b][:, None] * self._filtered(pair, self.rng.normal(size=(8, n))) / sd
        x = self.mix @ x
        now = self._events(n)
        eog = now[:2] + self.rng.normal(scale=7, size=(2, n))
        emg = self._filtered(self.muscle, self.rng.normal(size=(2, n))) * (4 + now[2:])
        x += self.leak @ eog + np.array([0.3, 0.1, 0.35, 0.05, 0.02, 0.01, 0.1, 0.05])[:, None] * emg.mean(0) * (now[2] > 0)
        if self.evoked is not None:
            t = (self.position - self.evoked + np.arange(n)) / SFREQ
            x += 5 * np.exp(-(((t - 0.25) / 0.08) ** 2))
        self.position += n
        return np.r_[x, eog, emg].astype(np.float32)


class Script:
    """Simulated free use: rest, then one imagined word, again and again. ``truth`` lists what the generator did."""

    def __init__(self, source, words, seed=0):
        self.source, self.words, self.rng = source, list(words), np.random.default_rng(seed)
        self.truth, self.next, self.on, self.speed = [], round(4 * SFREQ), False, source.speed
        self.position, self.finished = 0, False

    def read(self, n):
        if self.position == self.next:
            self.on = not self.on
            word = str(self.rng.choice(self.words)) if self.on else None
            self.source.task("cross" if self.on else "rest", word, "imagery")
            self.next += round((5 if self.on else self.rng.uniform(5, 9)) * SFREQ)
            if self.on:
                self.truth.append(dict(start=self.position, stop=self.next, word=word))
        x = self.source.read(min(n, self.next - self.position))
        self.position += x.shape[1]
        return x

    def close(self):
        pass


class Stored(Paced):
    """Playback of one stored recording of this application."""

    def __init__(self, raw, trials, words, speed=1.0, clock=time.monotonic, start=0):
        super().__init__(speed, clock)
        self.raw, self.position = raw, start
        self.truth = [dict(start=t["onset"], stop=t["end"], word=t["word"]) for t in trials if t["kind"] == "imagery" and t["word"] in words]

    @property
    def finished(self):
        return self.position >= self.raw.shape[1]

    def read(self, n):
        k = min(self._allowed(n), self.raw.shape[1] - self.position)
        self.position += k
        return np.asarray(self.raw[:, self.position - k : self.position])


SILENCE_S, GAP_S = 2.0, 0.1


class Live:
    """An LSL stream with the eight EEG channels at 250 Hz. Tested with a loopback stream only, never with an amplifier."""

    speed = 1.0

    def __init__(self, name, timeout=5.0):
        from mne_lsl.lsl import StreamInlet, resolve_streams

        from src.streaming.sources import LSLSource

        found = resolve_streams(timeout=timeout, name=name)
        if not found:
            raise ConnectionError(f"No LSL stream has the name {name!r}. Start the stream, then try again.")
        self._inlet = StreamInlet(found[0])
        self._inlet.open_stream(timeout=timeout)
        info = self._inlet.get_sinfo(timeout=timeout)
        names = info.get_channel_names() or []
        try:
            if round(info.sfreq, 3) != SFREQ:
                raise ValueError(f"The stream has {info.sfreq:g} Hz. Set the amplifier to {SFREQ} Hz.")
            lost = [c for c in CHANNELS if c not in names]
            if lost:
                raise ValueError(f"The stream has no channel {', '.join(lost)}. The decoder needs all eight electrodes.")
            self.picks = [names.index(c) if c in names else None for c in NAMES]
            units = [str(u).lower() for u in info.get_channel_units() or [""] * len(names)]
            unknown = [names[k] for k in self.picks if k is not None and units[k] not in LSLSource.UNITS]
            if unknown:
                raise ValueError(f"The stream does not give the unit of {', '.join(unknown)}. Set it to microvolts.")
        except ValueError:
            self._inlet.close_stream()
            raise
        self.gain, self.names = [None if k is None else LSLSource.UNITS[units[k]] for k in self.picks], names
        self.missing = [c for c in AUX if c not in names]
        self.position, self.finished, self.truth = 0, False, None  # nobody knows what a person imagines
        self._inlet.flush()
        self._heard, self._stamp = time.monotonic(), None

    def read(self, n):
        x, stamps = self._inlet.pull_chunk(timeout=0.0, max_samples=int(n))
        if not len(stamps):
            if time.monotonic() - self._heard > SILENCE_S:
                raise ConnectionError(f"The EEG stream gave no sample for {SILENCE_S:g} s.")
            return np.zeros((len(NAMES), 0), np.float32)
        # shortcut: a loss below GAP_S passes, because the time stamps of network chunks are not exact; test this with the real amplifier
        gap = np.diff(stamps if self._stamp is None else np.r_[self._stamp, stamps]).max(initial=0)
        if gap > GAP_S:
            raise ConnectionError(f"The EEG stream lost {gap:.1f} s of signal.")
        x = np.asarray(x, dtype=float).reshape(len(stamps), len(self.names)).T
        x = np.stack([np.zeros(len(stamps)) if k is None else x[k] * g for k, g in zip(self.picks, self.gain)]).astype(np.float32)
        if not np.isfinite(x).all():
            raise ConnectionError("The EEG stream gave values that are not numbers.")
        self._heard, self._stamp = time.monotonic(), stamps[-1]
        self.position += x.shape[1]
        return x

    def task(self, *_):
        pass

    def close(self):
        self._inlet.close_stream()
