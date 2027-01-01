"""One recording session: the trial sequence of the proposal, on the clock of the signal itself.

Word (large text), neutral screen for 2 to 4 s, "+" for five seconds of imagined speech, rest. ``run`` yields events. The
server sends the ``screen`` and ``feedback`` events to the participant and all events to the researcher.
"""

from datetime import date

import numpy as np

from src.vocoder.pipeline import BANDS, Stream
from src.vocoder.protocol import SFREQ, WINDOW, make_schedule, window_count, window_start
from src.vocoder.speech import Listener

CHUNK = 12  # samples: about 50 ms
INSTRUCTION = {"imagery": "When + appears, imagine saying the word.", "cue_only": "In this block, only look at the screen. Do not imagine the word."}


class Online:
    """Causal filters and a short memory. It gives the last second of each signal."""

    def __init__(self, decoder=None):
        info = decoder.info if decoder else {}
        self.stream = Stream(np.array(info["eog_weights"]) if info else None, BANDS[info.get("band", "1-45 Hz")])
        self.decoder, self.memory, self.position = decoder, None, 0

    def push(self, raw):
        new = self.stream(raw)
        self.position += raw.shape[1]
        keep = new if self.memory is None else {k: np.concatenate([self.memory[k], v], 1) for k, v in new.items()}
        self.memory = {k: v[:, -WINDOW:] for k, v in keep.items()}
        return new

    def decode(self):
        """The window that ends at the newest sample."""
        return self.decoder.window(self.memory)


def display(first, new):
    """Filtered samples for the charts: EEG, and the EOG and EMG apart from it."""
    return dict(type="samples", first=first, eeg=np.round(new["eeg"], 1).tolist(), aux=np.round(np.r_[new["eog"], new["emg"]], 1).tolist())


def check_approval(mode, approval):
    """Live signals come from a person, so nobody records or decodes them without these three confirmations."""
    if mode == "live" and not all((approval or {}).get(k) for k in ("ethics_reference", "consent", "hardware_review")):
        raise PermissionError("Live EEG needs an ethics approval reference, the consent of the participant and a safety review of the hardware.")


class Recorder:
    """Runs and stores one session. ``feedback`` is on only for the neurofeedback group in training blocks."""

    def __init__(self, study, participant, phase, source, seed, decoder=None, approval=None, wait=False):
        self.study, self.participant, self.phase, self.source, self.seed = study, participant, phase, source, int(seed)
        check_approval(study.mode, approval)
        if phase != "calibration" and decoder is None:
            raise ValueError("calibrate the decoder first")
        self.index = study.next_session(participant, phase)
        late = [s.key for s in study.sessions(participant, "training") if phase != "calibration" and s.key not in {u["after"] for u in decoder.info["updates"]}]
        if late:
            raise ValueError(f"update the network with {late[0].split('/')[-1]} first")
        self.protocol, self.group = study.protocol, study.person(participant)["group"]
        words = list(self.protocol.words) if phase == "calibration" else decoder.words
        self.schedule = make_schedule(self.protocol, phase, words, self.seed)
        self.words, self.decoder, self.approval, self.wait = words, decoder, approval, wait
        self.online = Online(decoder)
        self.raw, self.trials, self.stopped, self.ready, self.strategy, self.saved = [], [], False, not wait, "Natural", None

    def _collect(self, n):
        """Take exactly n samples. Yields display events, and None when the source has no sample yet."""
        while n > 0 and not self.stopped:
            x = self.source.read(min(n, CHUNK))
            if not x.shape[1]:
                yield None
                continue
            n -= x.shape[1]
            self.raw.append(x)
            first = self.online.position
            yield display(first, self.online.push(x))

    def _screen(self, screen, **more):
        self.source.task(screen, more.get("word"), more.get("kind"))
        return dict(type="screen", screen=screen, sample=self.online.position, **more)

    def shows_feedback(self, trial):
        """Calibration, validation, cue-only and evaluation trials, and the control group, never see feedback."""
        return self.phase == "training" and self.group == "neurofeedback" and trial["kind"] == "imagery" and trial["split"] == "train"

    def run(self):
        try:
            yield from self._trials()
        except Exception:  # a lost signal must not lose the recording: it is kept apart, as a stopped recording
            self.stopped = True
            self._save()
            raise
        self._save()
        yield dict(type="saved", complete=not self.stopped, session=self.saved.key if self.saved else None, trials=len(self.trials))

    def _trials(self):
        p, block, blocks = self.protocol, None, self.schedule[-1]["block"]
        samples = lambda s: round(s * SFREQ)  # noqa: E731
        yield self._screen("ready")
        yield from self._collect(samples(4))  # the filters settle before the first trial
        for row in self.schedule:
            if self.stopped:
                break
            if row["block"] != block:
                block = row["block"]
                self.ready = not self.wait
                yield self._screen("instruction", text=INSTRUCTION[row["kind"]], block=block, of=blocks, kind=row["kind"], split=row["split"],
                                   strategy=self.strategy if self.phase == "training" else None, waiting=self.wait)  # fmt: skip
                yield from self._collect(samples(p.instruction_s))
                while not self.ready and not self.stopped:
                    yield from self._collect(CHUNK)
            feedback = self.shows_feedback(row)
            t = dict(row, cue=self.online.position, strategy=self.strategy if self.phase == "training" else None, feedback=feedback)
            yield self._screen("word", word=row["word"], trial=row["trial"], block=block, kind=row["kind"])
            yield from self._collect(samples(p.cue_s))
            t["blank"] = self.online.position
            yield self._screen("blank", seconds=row["blank_s"])
            yield from self._collect(samples(row["blank_s"]))
            t["onset"] = self.online.position
            if self.stopped:
                break
            yield self._screen("cross", word=row["word"], kind=row["kind"], feedback=feedback)
            n, at, path = samples(p.imagery_s), 0, []
            for k in range(window_count(n)):
                end = window_start(k) + WINDOW
                yield from self._collect(end - at)
                at = end
                if self.stopped:
                    break
                if self.decoder and row["kind"] == "imagery":
                    yield self._decode(row, k, path, feedback)
            yield from self._collect(n - at)
            if self.stopped:
                break
            t["end"] = self.online.position
            yield self._screen("rest", seconds=p.rest_s)
            yield from self._collect(samples(p.rest_s))
            t["rest_end"] = self.online.position
            if self.stopped:
                break
            # The evaluation stays unknown until the session ends, so no score of it is stored or shown here.
            t["target_probability"] = float(np.mean(path)) if path and self.phase == "training" else None
            self.trials.append(t)
            yield dict(type="trial", trial=row["trial"], done=len(self.trials), of=len(self.schedule), word=row["word"], kind=row["kind"], split=row["split"],
                       block=block, blank_s=(t["onset"] - t["blank"]) / SFREQ, imagery_s=(t["end"] - t["onset"]) / SFREQ,
                       strategy=t["strategy"], feedback=feedback, target_probability=t["target_probability"])  # fmt: skip
        yield self._screen("end")

    def _decode(self, row, k, path, feedback):
        w = self.online.decode()
        if not w["rejected"]:
            path.append(float(w["p"][self.words.index(row["word"])]))
        event = dict(type="window", window=k, rejected=w["rejected"], over=w["over"], size=w["size"])
        if self.phase == "training":
            event |= dict(target=float(np.mean(path)) if path else 0.5, feedback=feedback)
        return event

    def _save(self):
        if not self.raw:
            return
        info = dict(complete=not self.stopped, date=date.today().isoformat(), seed=self.seed, group=self.group, words=self.words, protocol=self.protocol.to_dict(),
                    trials=self.trials, decoder_version=self.decoder.info["version"] if self.decoder else None, approval=self.approval,
                    missing_channels=getattr(self.source, "missing", []))  # fmt: skip
        self.saved = self.study.save(self.participant, self.phase, self.index, np.concatenate(self.raw, 1), **info)


class Communicator:
    """Continuous decoding without cues. Yields samples, one ``decode`` event each 250 ms, and ``speak`` for an accepted word."""

    def __init__(self, source, decoder, imagery_s=5.0):
        self.source, self.decoder, self.online = source, decoder, Online(decoder)
        self.start = getattr(source, "position", 0) if not hasattr(source, "task") else 0
        self.listener = Listener(decoder.words, decoder.info["threshold"], decoder.info["intent_threshold"], imagery_s)
        self.stopped, self.windows, self.rejected, self.log = False, 0, 0, []

    def _truth(self, first, last):
        """The word that the source knows for most of this span. A live source knows nothing."""
        for t in self.source.truth or []:
            if min(last, t["stop"]) - max(first, t["start"]) > (last - first) / 2:
                return t["word"]
        return None

    def run(self):
        k, settle = 0, 4 * SFREQ  # the filters settle first
        while not self.stopped and not self.source.finished:
            due = settle + window_start(k) + WINDOW
            x = self.source.read(min(CHUNK, due - self.online.position))
            if not x.shape[1]:
                yield None
                continue
            first = self.online.position
            yield display(first, self.online.push(x))
            if self.online.position < due:
                continue
            k += 1
            w = self.online.decode()
            s = self.listener.step(w["p"], w["intent"], w["rejected"])
            self.windows, self.rejected = self.windows + 1, self.rejected + w["rejected"]
            now = self.online.position
            yield dict(type="decode", sample=now, at_s=now / SFREQ, p=w["p"].tolist(), intent=w["intent"], size=w["size"], over=w["over"],
                       rejected=w["rejected"], windows=self.windows, rejected_total=self.rejected, **s)  # fmt: skip
            if s["ended"]:
                a = self.listener.attempt
                last = now + self.start
                row = dict(at_s=now / SFREQ, word=s["word"], reason=s["reason"], confidence=float(a.mean.max()), elapsed_s=a.elapsed_s,
                           truth=self._truth(last - round(a.elapsed_s * SFREQ), last), truth_known=self.source.truth is not None)  # fmt: skip
                self.log.append(row)
                yield dict(type="attempt", number=len(self.log), **row)
                if s["word"]:
                    yield dict(type="speak", number=len(self.log), word=s["word"])
        yield dict(type="finished")

