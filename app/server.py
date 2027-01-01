"""Vocoder: the local web application for the experiment of the proposal.

One ``Lab`` holds the work that runs now. The researcher page sends commands and gets every event. The participant page
(/participant) gets only what the participant may see: the word, the empty screen, "+", the rest, and the bar if the trial
has feedback. It cannot send commands, except to continue after an instruction.
"""

import asyncio
import json
import secrets
import time
from pathlib import Path
from urllib.parse import urlsplit

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import FileResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocketDisconnect

from app import archive
from src.vocoder import decoder as dec
from src.vocoder.evaluate import COMPARISONS, METHODS, evaluate, summarise
from src.vocoder.pipeline import BANDS, SIZE_NAMES
from src.vocoder.protocol import AUX, CHANNELS, MODES, PHASES, SFREQ, STRATEGIES, Protocol
from src.vocoder.session import Communicator, Recorder, check_approval
from src.vocoder.simulate_study import seed_of, session_number
from src.vocoder.sources import Live, Script, Simulated, Stored
from src.vocoder.speech import ALPHA, FALSE_ALARMS, MIN_WINDOWS, PRECISION
from src.vocoder.store import Study, replace

STATIC = Path(__file__).with_name("static")
NOTICE = "Research prototype. Not a medical device. Not evaluated for safety on people."
HOSTS = ["127.0.0.1", "localhost"]
SPEEDS = (1, 2, 4, 10)
BATCH_S, SEND_S = 0.05, 1.0


def for_participant(m):
    """The part of an event that the participant may see, or None. No word during the imagery, and no score."""
    if m["type"] == "screen":
        keep = {"instruction": ("text", "strategy", "waiting", "block", "of"), "word": ("word",), "cross": ("feedback",)}.get(m["screen"], ())
        return dict(type="screen", screen=m["screen"], **{k: m[k] for k in keep})
    if m["type"] == "communicating":
        return dict(type="screen", screen="open", words=m["words"])
    if m["type"] == "window" and m.get("feedback"):
        return dict(type="feedback", value=m["target"])
    return None


class Lab:
    def __init__(self):
        self.sockets, self.mode, self.participant, self.halted, self.closing = {}, "simulated", None, False, set()
        self.task = self.work = self.busy = self.decoder = None
        self.screen = dict(type="screen", screen="idle")

    # ---------- messages ----------

    async def broadcast(self, m):
        text, limited = json.dumps(m, allow_nan=False), for_participant(m)
        if limited:
            if limited["type"] == "screen":
                self.screen = limited
            limited = json.dumps(limited | {"mode": self.mode})
        for ws, role in list(self.sockets.items()):
            part = text if role == "researcher" else limited
            if part:
                try:
                    await asyncio.wait_for(ws.send_text(part), SEND_S)
                except (WebSocketDisconnect, RuntimeError, TimeoutError):  # the page has closed, or it hangs and would stop all other pages
                    self.sockets.pop(ws, None)
                    self.closing.add(t := asyncio.create_task(ws.close()))
                    t.add_done_callback(lambda t: (self.closing.discard(t), t.cancelled() or t.exception()))
                    continue
                if m["type"] == "speak":  # one page speaks, or each word sounds twice
                    break

    def progress(self, loop):
        return lambda text: asyncio.run_coroutine_threadsafe(self.broadcast(dict(type="progress", text=text)), loop)

    # ---------- state ----------

    @property
    def study(self):
        return Study(self.mode)

    def load_decoder(self, study, participant):
        file = study.folder / participant / "decoder.pt"
        stamp = (self.mode, participant, file.stat().st_mtime_ns) if file.exists() else None
        if stamp is None:
            return None
        if self.decoder is None or self.decoder[0] != stamp:
            self.decoder = (stamp, dec.Decoder.load(file, self.mode))
        return self.decoder[1]

    def describe(self):
        """All that the pages show about the selected study. Runs in a thread, because it reads files."""
        study = self.study
        out = dict(type="state", mode=self.mode, modes=MODES, protocol=study.protocol.to_dict(), exists=bool(study.data), busy=self.busy, participant=None,
                   participants=[], decoder=None, evaluation=None, result=None)  # fmt: skip
        if not study.data:
            self.participant = None
            return out
        if self.participant not in study.data["participants"]:
            self.participant = next(iter(study.data["participants"]))
        out["participant"], results = self.participant, []
        for p, d in study.data["participants"].items():
            sessions = study.sessions(p)
            file = study.folder / p / "evaluation.json"
            if file.exists():
                results.append(json.loads(file.read_text()))
            out["participants"].append(dict(id=p, group=d["group"], decoder=(study.folder / p / "decoder.pt").exists(), evaluated=file.exists(),
                                            done={k: sum(s.info["phase"] == k for s in sessions) for k in PHASES}))  # fmt: skip
            if p == self.participant:
                out["sessions"] = [dict(phase=s.info["phase"], index=s.info["index"], date=s.info["date"], trials=len(s.info["trials"]),
                                        version=s.info["decoder_version"], missing=s.info["missing_channels"],
                                        targets=[dict(strategy=t["strategy"], value=t["target_probability"], split=t["split"]) for t in s.info["trials"]
                                                 if t.get("target_probability") is not None]) for s in sessions]  # fmt: skip
                out["result"] = results[-1] if file.exists() else None
        try:
            decoder = self.load_decoder(study, self.participant)
        except Exception as error:  # an unreadable file must not take the page away
            decoder, out["decoder_error"] = None, f"The decoder file of {self.participant} cannot be read ({type(error).__name__}). Restore it from a copy."
        if decoder:
            out["decoder"] = {k: v for k, v in decoder.info.items() if k not in ("train_ids", "validation_ids", "eog_weights")}
            out["decoder"]["n_train"], out["decoder"]["n_validation"] = len(decoder.info["train_ids"]), len(decoder.info["validation_ids"])
        out["evaluation"] = summarise(results) if results else None
        return out

    async def send_state(self):
        await self.broadcast(await run_in_threadpool(self.describe))

    # ---------- activities ----------

    def free(self):
        if self.task and not self.task.done():
            raise ValueError(f"Stop the current activity first: {self.busy}.")

    def begin(self, name, coroutine):
        self.free()
        self.busy, self.halted = name, False

        async def guarded():
            try:
                await self.send_state()
                await coroutine
            except asyncio.CancelledError:
                raise
            except Exception as error:  # the page must show why the activity ended
                await self.broadcast(dict(type="error", text=str(error) if isinstance(error, ValueError | PermissionError | ConnectionError) else f"{type(error).__name__}: {error}"))
            finally:
                self.busy = self.work = None
                if self.screen["screen"] != "end":
                    await self.broadcast(dict(type="screen", screen="idle"))
                await self.send_state()

        self.task = asyncio.create_task(guarded())

    async def compute(self, function, *args):
        return await run_in_threadpool(function, *args, self.progress(asyncio.get_running_loop()))

    async def pump(self, work, source, fast):
        """Advance the generator in a thread and send its events."""
        self.work, events = work, work.run()
        work.stopped = self.halted  # a stop can arrive while the source opens

        def advance():
            out, began = [], time.monotonic()
            while time.monotonic() - began < BATCH_S:
                try:
                    e = next(events)
                except StopIteration:
                    return out, True
                if e is None:
                    break
                if not (fast and e["type"] == "samples"):
                    out.append(e)
                if not fast and e["type"] != "samples":
                    break  # a change of the screen leaves at once
            return out, False

        try:
            finished = False
            while not finished:
                batch, finished = await run_in_threadpool(advance)
                for e in batch:
                    await self.broadcast(e)
                if not batch:
                    await asyncio.sleep(0.008)
        except Exception:
            work.stopped = True
            await run_in_threadpool(lambda: [None for _ in events])  # let the session store what it has
            raise
        finally:
            await run_in_threadpool(source.close)

    def source(self, m, phase, index):
        speed = m.get("speed", 1)
        if self.mode == "live":
            return Live(str(m.get("stream") or ""))
        if speed != "max" and speed not in SPEEDS:
            raise ValueError("unknown speed")
        study = self.study
        number, words = study.person(self.participant)["number"], study.protocol.words
        return Simulated(number, words, session_number(study.protocol, phase, index), speed=None if speed == "max" else float(speed))

    async def record(self, m):
        phase, study = str(m["phase"]), self.study
        if phase not in PHASES:
            raise ValueError("unknown phase")
        index = study.next_session(self.participant, phase)
        decoder = await run_in_threadpool(self.load_decoder, study, self.participant)
        source = await run_in_threadpool(self.source, m, phase, index)
        number = study.person(self.participant)["number"]
        # A live session gets a fresh random order. A simulated one can be repeated exactly.
        seed = secrets.randbits(31) if self.mode == "live" else seed_of(number, study.protocol, phase, index)
        try:
            r = Recorder(study, self.participant, phase, source, seed, decoder, m.get("approval"), wait=self.mode == "live")
        except Exception:
            source.close()
            raise
        r.strategy = self.strategy(m.get("strategy", "Natural"))
        await self.broadcast(dict(type="recording", phase=phase, index=index, trials=len(r.schedule), group=r.group, words=r.words, missing=getattr(source, "missing", []),
                                  blocks=[dict(block=b, kind=k, split=s, trials=n) for (b, k, s), n in _blocks(r.schedule)]))  # fmt: skip
        await self.pump(r, source, m.get("speed") == "max")

    async def communicate(self, m):
        study = self.study
        decoder = await run_in_threadpool(self.load_decoder, study, self.participant)
        if not decoder:
            raise ValueError("calibrate the decoder of this participant first")
        speed = m.get("speed", 1)
        if speed not in SPEEDS:
            raise ValueError("unknown speed")
        check_approval(self.mode, m.get("approval"))
        if self.mode == "live":
            source = await run_in_threadpool(Live, str(m.get("stream") or ""))
        elif self.mode == "prerecorded":
            s = study.sessions(self.participant, "evaluation")[-1]
            first = next(t["onset"] for t in s.info["trials"] if t["word"] in decoder.words)
            source = Stored(s.raw, s.info["trials"], decoder.words, float(speed), start=max(0, first - 8 * SFREQ))
        else:
            person = Simulated(study.person(self.participant)["number"], study.protocol.words, 99, speed=float(speed))
            source = Script(person, decoder.words, secrets.randbits(31))
        work = Communicator(source, decoder, study.protocol.imagery_s)
        await self.broadcast(dict(type="communicating", words=decoder.words, threshold=decoder.info["threshold"], intent_threshold=decoder.info["intent_threshold"],
                                  limits=decoder.info["limits"], imagery_s=study.protocol.imagery_s, missing=getattr(source, "missing", [])))  # fmt: skip
        await self.pump(work, source, False)

    def run_calibrate(self, progress):
        study, p = self.study, self.participant
        if study.sessions(p, "training") or study.sessions(p, "evaluation"):
            raise ValueError("later sessions used this decoder, so it cannot be calibrated again")
        sessions = study.sessions(p, "calibration")
        if len(sessions) < study.protocol.calibration_sessions:
            raise ValueError("complete the calibration sessions first")
        dec.calibrate(sessions, study.protocol.words, self.mode, progress=progress).save(study.path(p, "decoder.pt"))

    def run_update(self, progress):
        study, p = self.study, self.participant
        decoder = self.load_decoder(study, p)
        if not decoder:
            raise ValueError("calibrate the decoder first")
        if study.sessions(p, "evaluation"):
            raise ValueError("the evaluation has started, so the decoder is fixed")
        dec.update(decoder, study.sessions(p), progress)
        decoder.save(study.path(p, "decoder.pt"))

    def run_evaluate(self, progress):
        study, p = self.study, self.participant
        decoder, file = self.load_decoder(study, p), study.path(p, "evaluation.json")
        if file.exists():
            raise ValueError("this participant has an evaluation result, and the evaluation runs once")
        if not decoder:
            raise ValueError("calibrate the decoder first")
        if len(study.sessions(p, "evaluation")) < study.protocol.evaluation_sessions:
            raise ValueError("complete the evaluation session first")
        result = json.dumps(evaluate(decoder, study.sessions(p), progress))
        replace(file, lambda part: part.write_text(result))

    @staticmethod
    def strategy(value):
        if value not in STRATEGIES:
            raise ValueError("unknown strategy")
        return value

    # ---------- commands ----------

    def halt(self):
        self.halted = True
        if self.work:
            self.work.stopped = True

    async def handle(self, m):
        c = m.get("command")
        if c == "select":
            self.free()
            if m["mode"] not in MODES:
                raise ValueError("unknown recording mode")
            self.mode, self.participant = m["mode"], m.get("participant")
            await self.send_state()
        elif c == "create":
            self.free()
            if self.mode == "prerecorded":
                raise ValueError("import the data set with: uv run python -m src.vocoder.recorded")
            protocol = Protocol(**{k: tuple(v) if isinstance(v, list) else v for k, v in m["protocol"].items()})
            await run_in_threadpool(self.study.create, protocol, secrets.randbits(31))
            await self.send_state()
        elif c == "new_simulation":
            self.free()
            await run_in_threadpool(self.study.set_aside)
            await self.send_state()
        elif c == "group":
            self.free()
            await run_in_threadpool(self.study.set_group, self.participant, m["group"])
            await self.send_state()
        elif c == "record":
            self.begin(f"{m['phase']} recording", self.record(m))
        elif c == "communicate":
            self.begin("real-time decoding", self.communicate(m))
        elif c in ("calibrate", "update", "evaluate"):
            self.begin({"calibrate": "decoder calibration", "update": "network update", "evaluate": "evaluation"}[c], self.compute(getattr(self, f"run_{c}")))
        elif c == "strategy" and isinstance(self.work, Recorder):
            self.work.strategy = self.strategy(m["value"])
        elif c == "continue" and isinstance(self.work, Recorder):
            self.work.ready = True
        elif c == "stop":
            self.halt()
        elif c == "spoken":  # the browser reports that the speech output started, ended or failed
            await self.broadcast(dict(type="spoken", number=int(m["number"]), state=str(m["state"])[:20]))
        elif c == "streams":
            from mne_lsl.lsl import resolve_streams

            found = await run_in_threadpool(resolve_streams, 1.0)
            await self.broadcast(dict(type="streams", streams=[dict(name=s.name, sfreq=s.sfreq, channels=s.n_channels) for s in found]))


def _blocks(schedule):
    count = {}
    for t in schedule:
        key = (t["block"], t["kind"], t["split"])
        count[key] = count.get(key, 0) + 1
    return count.items()


lab = Lab()
CONSTANTS = dict(notice=NOTICE, channels=CHANNELS, aux=AUX, sfreq=SFREQ, bands=list(BANDS), sizes=SIZE_NAMES, speeds=SPEEDS, strategies=STRATEGIES, methods=METHODS,
                 comparisons=[c[0] for c in COMPARISONS], rule=dict(windows=MIN_WINDOWS, precision=PRECISION, false_alarms=FALSE_ALARMS, alpha=ALPHA))  # fmt: skip


async def socket(ws):
    # A page on another site must not read the recordings or start a session.
    origin = ws.headers.get("origin")
    if origin and urlsplit(origin).netloc != ws.headers.get("host"):
        await ws.close(code=1008)
        return
    role = ws.path_params["role"]
    if role not in ("researcher", "participant"):
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        if role == "researcher":
            await ws.send_json(dict(type="constants", **CONSTANTS))
            await ws.send_json(await run_in_threadpool(lab.describe))
        else:
            await ws.send_json(lab.screen | {"mode": lab.mode})
        lab.sockets[ws] = role
        while True:
            m = await ws.receive_json()
            if role == "participant" and m.get("command") != "continue":
                continue
            try:
                await lab.handle(m)
            except WebSocketDisconnect:
                raise
            except (ValueError, PermissionError, ConnectionError, FileExistsError) as error:
                await ws.send_json(dict(type="error", text=str(error)))
            except Exception as error:
                await ws.send_json(dict(type="error", text=f"{type(error).__name__}: {error}"))
    except WebSocketDisconnect:
        pass
    finally:
        lab.sockets.pop(ws, None)
        # Without a researcher page nobody can stop a recording, so it stops and is kept as a stopped recording.
        if role == "researcher" and "researcher" not in lab.sockets.values():
            lab.halt()


class Fresh:
    """Browsers must ask for the newest page each time. Without this header they showed an old version from their cache."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        async def add(message):
            if message["type"] == "http.response.start":
                message["headers"] = [*message["headers"], (b"cache-control", b"no-cache")]
            await send(message)

        await self.app(scope, receive, add if scope["type"] == "http" else send)


app = Starlette(
    routes=[
        Route("/", lambda request: FileResponse(STATIC / "index.html")),
        Route("/participant", lambda request: FileResponse(STATIC / "participant.html")),
        *archive.routes,
        WebSocketRoute("/ws/{role}", socket),
        Mount("/static", StaticFiles(directory=STATIC)),
    ],
    middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=HOSTS), Middleware(Fresh)],
)
