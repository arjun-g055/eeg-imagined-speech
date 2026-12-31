"""Signal sources with one interface: ``info`` and ``read()``.

``read()`` returns (first, x): the samples that arrived since the last call, shape (channels, n), and the index of the
first one. It never returns a sample twice, and it cannot return a sample from the future.
"""

import time

import numpy as np


class ReplaySource:
    """Recorded raw data at its original rate. ``info["speed"]`` is the speed-up; show it to the user."""

    def __init__(self, read, sfreq, ch_names, start, stop, speed=1.0, boundaries=(), clock=time.monotonic):
        self._read, self._clock = read, clock
        self.stop, self.position = stop, start
        self.info = dict(kind="replay", sfreq=sfreq, ch_names=list(ch_names), speed=speed, boundaries=list(boundaries))
        self._due, self._last, self.paused = float(start), None, False

    def set_speed(self, speed):
        self._advance()
        self.info["speed"] = speed

    def pause(self, paused):
        self._advance()
        self.paused = paused

    def _advance(self):
        now = self._clock()
        if self._last is not None and not self.paused:
            self._due += (now - self._last) * self.info["speed"] * self.info["sfreq"]
        self._last = now

    @property
    def finished(self):
        return self.position >= self.stop

    def read(self):
        self._advance()
        limit = self.position + int(2 * self.info["sfreq"])  # a slow computer must not get one huge chunk
        self._due = min(self._due, limit)
        first, last = self.position, min(int(self._due), self.stop)
        self.position = max(first, last)
        if last <= first:
            return first, np.empty((len(self.info["ch_names"]), 0))
        return first, self._read(first, last)


class LSLSource:
    """An LSL stream on this computer or network. Tested with a local loopback stream only, never with an amplifier."""

    UNITS = {"microvolts": 1, "uv": 1, "µv": 1, "volts": 1e6, "v": 1e6, "millivolts": 1e3, "mv": 1e3}

    def __init__(self, name, timeout=5.0):
        from mne_lsl.lsl import StreamInlet, resolve_streams

        found = resolve_streams(timeout=timeout, name=name)
        if not found:
            raise ConnectionError(f"No LSL stream has the name {name!r}. Start the stream, then try again.")
        self._inlet = StreamInlet(found[0])
        self._inlet.open_stream(timeout=timeout)
        sinfo = self._inlet.get_sinfo(timeout=timeout)
        n = sinfo.n_channels
        names = sinfo.get_channel_names() or [f"ch{i + 1}" for i in range(n)]
        unit = str((sinfo.get_channel_units() or ["microvolts"])[0]).lower()
        self._gain = self.UNITS.get(unit, 1)
        self.position, self.finished = 0, False
        self.info = dict(kind="lsl", sfreq=float(sinfo.sfreq), ch_names=list(names), speed=1.0, boundaries=[], unit=unit,
                         ch_types=sinfo.get_channel_types())  # fmt: skip

    def read(self):
        x, stamps = self._inlet.pull_chunk(timeout=0.0, max_samples=int(2 * self.info["sfreq"]))
        first = self.position
        x = np.asarray(x, dtype=float).reshape(len(stamps), len(self.info["ch_names"])).T * self._gain
        self.position += x.shape[1]
        return first, x

    def close(self):
        self._inlet.close_stream()
