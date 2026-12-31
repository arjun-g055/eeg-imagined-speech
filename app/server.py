"""Local web application: replay of recorded EEG, calibration view, and simulated neurofeedback practice.

One WebSocket is one session. The server sends filtered samples for display, and real decoder outputs. Exports hold
predictions and settings, never signals, because nm000174 does not allow derivatives (CC BY-NC-ND).
"""

import asyncio
import csv
import io
import json
import time
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocketDisconnect

from src.neurofeedback import session as nf
from src.streaming import replay
from src.streaming.recordings import CONDITIONS, SUBJECTS, load_participant
from src.streaming.sources import LSLSource

STATIC = Path(__file__).with_name("static")
BANNER = "Replay of recorded EEG. Not live brain decoding. Research prototype. Not a medical device."
HOSTS = ["127.0.0.1", "localhost"]
SPEEDS = (1, 2, 4, 8)
TICK_S = 0.05
MAX_SHOWN = 16


def export(kind, rows, details):
    """The session as text. Rows are predictions; ``details`` are settings and totals. No signal is included."""
    if kind == "json":
        return json.dumps(dict(note=BANNER, **details, rows=rows), indent=1)
    if kind != "csv":
        raise ValueError("the export is csv or json")
    out = io.StringIO()
    columns = list(dict.fromkeys(k for r in rows for k in r))
    writer = csv.DictWriter(out, ["note", *columns], lineterminator="\n")
    writer.writeheader()
    writer.writerows({"note": BANNER, **r} for r in rows)
    return out.getvalue()


def calibration(p, decoders, total, setup):
    keep = ("words", "band", "channels", "decoder", "origin")
    parts = [{k: d.config[k] for k in keep} | d.scores | {"threshold": d.evidence["threshold"]} for d in decoders]
    return dict(type="ready", condition=p.condition, subject=p.subject, setup=setup, sfreq=p.sfreq,
                recorded_hz=p.sfreq_in, epochs=bool(p.boundaries), channels=p.ch_names, parts=parts, total=total,
                positions=p.positions.round(3).tolist(), sessions=[int(s) for s in p.n_samples])  # fmt: skip


class Client:
    """One browser session: a replay, an LSL view or a practice session."""

    def __init__(self, ws):
        self.ws, self.engine, self.task, self.shown = ws, None, None, []
        self.participant = self.decoders = self.ready = self.nf = None

    async def send(self, **message):
        await self.ws.send_text(json.dumps(message, allow_nan=False))

    async def stop(self):
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        self.task = None
        if self.engine and hasattr(self.engine.source, "close"):
            self.engine.source.close()
        self.engine = None

    def show(self, channels):
        """Set the electrodes on the screen, in the order of the recording."""
        names = self.engine.source.info["ch_names"] if self.engine else self.ready["channels"]
        self.shown = [c for c in names if c in set(channels)][:MAX_SHOWN]

    async def open(self, m):
        await self.stop()
        self.nf = None
        setup = m.get("setup", "personal")
        if setup not in replay.SETUPS:
            raise ValueError("unknown decoder setup")
        p = await run_in_threadpool(load_participant, str(m["condition"]), int(m["subject"]))
        self.decoders, total = await run_in_threadpool(replay.calibrate, p, setup, [str(c) for c in m.get("shown", [])])
        self.participant, self.ready = p, calibration(p, self.decoders, total, setup)
        self.show(m.get("shown") or self.ready["parts"][0]["channels"])
        await self.send(**self.ready, shown=self.shown)
        await self.start(m)

    async def start(self, m):
        await self.stop()
        session = int(m.get("session") or self.ready["sessions"][0])
        if session not in self.participant.n_samples:
            session = self.ready["sessions"][0]
        speed = float(m.get("speed", 1))
        self.engine = await run_in_threadpool(replay.open_replay, self.participant, self.decoders, session,
                                              speed if speed in SPEEDS else 1.0,
                                              threshold=self.threshold(m.get("threshold")))  # fmt: skip
        self.session = session
        self.engine.source.pause(True)
        await self.send(type="started", session=session, trials=[
            dict(index=self.engine.output_index(t["onset"]) if not self.participant.boundaries else None, id=t["trial_id"])
            for t in self.engine.trials], start=self.engine.first, produced=self.engine.produced,
            rows_expected=len({t["sequence"] for t in self.engine.trials}))  # fmt: skip
        await self.send_history()
        self.task = asyncio.create_task(self.pump())

    @staticmethod
    def threshold(value):
        if value in (None, "", "trained"):
            return None
        value = float(value)
        if not 0.5 < value < 1:
            raise ValueError("the certainty must be between 50 and 100 %")
        return value

    async def send_history(self):
        """The filtered signal already in memory, after the electrodes on the screen changed."""
        await self.send_eeg(self.engine.first, self.engine.buffer, reset=True)

    async def send_eeg(self, first, x, **extra):
        names = self.engine.source.info["ch_names"]
        picks = [names.index(c) for c in self.shown]
        await self.send(type="eeg", first=first, x=np.round(x[picks], 1).tolist(), sent_ms=time.time() * 1000, **extra)

    async def pump(self):
        """Read, process and send until the source ends."""
        try:
            while True:
                messages = await run_in_threadpool(self.engine.step)
                for m in messages:
                    if m["type"] == "eeg":
                        await self.send_eeg(m["first"], m["x"])
                    else:
                        await self.send(**m)
                await self.send(type="status", **replay.summary(self.engine), sent_ms=time.time() * 1000)
                if self.engine.source.finished:
                    await self.send(type="finished")
                    return
                await asyncio.sleep(TICK_S)
        except (WebSocketDisconnect, asyncio.CancelledError):
            raise
        except Exception as error:  # the page must show that the replay stopped, not freeze
            await self.send(type="error", text=f"The stream stopped: {error}")

    async def open_lsl(self, m):
        await self.stop()
        source = await run_in_threadpool(LSLSource, str(m["name"]))
        self.engine, self.nf, self.ready = replay.Engine(source), None, None
        self.show(source.info["ch_names"][:8])
        await self.send(type="lsl", name=m["name"], recorded_hz=source.info["sfreq"], sfreq=self.engine.sfreq,
                        channels=source.info["ch_names"], shown=self.shown)  # fmt: skip
        self.task = asyncio.create_task(self.pump())

    async def practice(self, m):
        await self.stop()
        allowed = ("seed", "condition", "mode", "every", "memory", "imagery_s", "effect", "gain", "sham_note_read",
                   "trials_per_word", "cue_only_per_word")  # fmt: skip
        config = nf.Config(**{k: m[k] for k in allowed if m.get(k) is not None})
        if not (1 <= config.trials_per_word <= 16 and 0 <= config.cue_only_per_word <= 4 and 0 <= config.effect <= 1):
            raise ValueError("a practice setting is outside its range")
        self.nf = await run_in_threadpool(nf.make_session, config)
        self.nf_speed = max(1.0, min(60.0, float(m.get("speed", 1))))
        await self.send(type="nf_ready", settings=asdict(config), balance=self.nf.balance,
                        schedule=self.nf.schedule.to_dict("records"), channels=self.nf.source.ch_names,
                        decoder_channels=[self.nf.source.ch_names[i] for i in self.nf.decoder.picks])  # fmt: skip
        self.task = asyncio.create_task(self.run_practice())

    async def run_practice(self):
        began, shown = time.monotonic(), 0.0
        for event in self.nf.run():
            wait = (event["t"] - shown) / self.nf_speed - (time.monotonic() - began)
            if wait > 0:
                await asyncio.sleep(wait)
            began, shown = time.monotonic(), event["t"]
            await self.send(**{**event, "type": "nf_" + event["type"]})
        path = await run_in_threadpool(self.nf.save)
        await self.send(type="nf_saved", file=path.name)

    async def export(self, m):
        if m.get("what") == "practice":
            if not self.nf:
                raise ValueError("Start a practice session first.")
            rows, stem = self.nf.rows, f"simulation_nf_{self.nf.config.condition}_seed{self.nf.config.seed}"
            details = dict(label=nf.LABEL, settings=asdict(self.nf.config))
        else:
            if not self.engine or not self.ready:
                raise ValueError("Open a recording first.")
            r = self.ready
            rows, stem = self.engine.decisions, f"replay_{r['condition']}_sub-{r['subject']:02d}_ses-{self.session}"
            details = dict(condition=r["condition"], subject=r["subject"], session=self.session, setup=r["setup"],
                           decoders=r["parts"], held_out=r["total"], totals=replay.summary(self.engine),
                           speed=self.engine.source.info["speed"])  # fmt: skip
        await self.send(type="export", name=f"{stem}.{m['kind']}", text=export(m["kind"], rows, details))

    async def handle(self, m):
        command = m.get("command")
        if command == "open":
            await self.open(m)
        elif command == "restart" and self.ready and self.participant:
            await self.start(m)
        elif command == "pause" and self.engine and hasattr(self.engine.source, "pause"):
            self.engine.source.pause(bool(m["value"]))
        elif command == "speed" and self.engine and m["value"] in SPEEDS and hasattr(self.engine.source, "set_speed"):
            self.engine.source.set_speed(float(m["value"]))
        elif command == "threshold" and self.engine:
            self.engine.threshold = self.threshold(m["value"])  # used from the next word on
        elif command == "show" and self.engine:
            self.show(m["channels"])
            await self.send(type="shown", shown=self.shown)
            await self.send_history()
        elif command == "lsl_list":
            from mne_lsl.lsl import resolve_streams

            found = await run_in_threadpool(resolve_streams, 1.0)
            await self.send(type="lsl_list", names=sorted({s.name for s in found}))
        elif command == "lsl":
            await self.open_lsl(m)
        elif command == "practice":
            await self.practice(m)
        elif command == "stop":
            await self.stop()
        elif command == "export":
            await self.export(m)


async def socket(ws):
    # A page on another site must not read the local recordings.
    origin = ws.headers.get("origin")
    if origin and urlsplit(origin).netloc != ws.headers.get("host"):
        await ws.close(code=1008)
        return
    await ws.accept()
    client = Client(ws)
    try:
        while True:
            message = await ws.receive_json()
            try:
                await client.handle(message)
            except WebSocketDisconnect:
                raise
            except (ValueError, PermissionError, ConnectionError) as error:  # these texts are written for the user
                await client.send(type="error", text=str(error))
            except Exception as error:  # show it on the page and keep the session open
                await client.send(type="error", text=f"{type(error).__name__}: {error}")
    except WebSocketDisconnect:
        pass
    finally:
        await client.stop()


async def options(request):
    return JSONResponse(dict(banner=BANNER, conditions=CONDITIONS, subjects={c: list(s) for c, s in SUBJECTS.items()},
                             setups=replay.SETUPS, speeds=SPEEDS, max_shown=MAX_SHOWN, nf_conditions=nf.CONDITIONS,
                             sham_note=nf.SHAM_NOTE))  # fmt: skip


async def index(request):
    return FileResponse(STATIC / "index.html")


app = Starlette(
    routes=[
        Route("/", index),
        Route("/api/options", options),
        WebSocketRoute("/ws", socket),
        Mount("/static", StaticFiles(directory=STATIC)),
    ],
    middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=HOSTS)],
)
