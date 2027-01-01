"""Studies on disk. Each recording mode has its own folder, so simulated and real recordings cannot mix.

    data/derived/vocoder/<mode>/study.json
    data/derived/vocoder/<mode>/<participant>/<phase>-<n>/{raw.npy, session.json}
"""

import json
import re
import shutil
import time
from datetime import date
from pathlib import Path

import numpy as np

from src.preprocessing.loader import DERIVED
from src.vocoder.protocol import AUX, CHANNELS, GROUPS, MODES, PHASES, SFREQ, Protocol, assign_groups

ROOT = DERIVED / "vocoder"


class Session:
    """One stored recording: ``info`` (settings and trials) and ``raw`` (12 channels, samples; read-only)."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.info = json.loads((self.folder / "session.json").read_text())
        self.key = f"{self.info['mode']}/{self.info['participant']}/{self.info['phase']}-{self.info['index']}"

    @property
    def raw(self):
        return np.load(self.folder / "raw.npy", mmap_mode="r")


def replace(file, write):
    """Write beside the file, then replace it in one step, so that a stop halfway leaves the old file."""
    part = file.with_suffix(".part")
    write(part)
    part.replace(file)


class Study:
    def __init__(self, mode, root=None):
        if mode not in MODES:
            raise ValueError(f"unknown recording mode: {mode!r}")
        self.mode, self.folder = mode, Path(root or ROOT) / mode
        self.file = self.folder / "study.json"
        self.data = json.loads(self.file.read_text()) if self.file.exists() else None

    @property
    def protocol(self):
        return Protocol.from_dict(self.data["protocol"]) if self.data else Protocol()

    def _write(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        replace(self.file, lambda part: part.write_text(json.dumps(self.data, indent=1)))

    def create(self, protocol, seed, ids=None):
        """A new study with equal random groups. An existing study with recordings is never replaced."""
        if self.data and any(self.sessions(p) for p in self.data["participants"]):
            raise ValueError("this study has recordings, so its protocol and groups are fixed")
        ids = ids or [f"P{i:02d}" for i in range(1, protocol.participants + 1)]
        groups = assign_groups(ids, seed) if self.mode != "prerecorded" else dict.fromkeys(ids)
        self.data = dict(mode=self.mode, created=date.today().isoformat(), seed=seed, protocol=protocol.to_dict(),
                         participants={p: dict(number=i, group=groups[p]) for i, p in enumerate(ids, 1)})  # fmt: skip
        self._write()

    def set_aside(self):
        """Simulated studies only: rename the folder, so that a new study can start. Nothing is deleted."""
        if self.mode != "simulated":
            raise ValueError("only a simulated study can be set aside")
        if self.folder.exists():
            self.folder.rename(self.folder.with_name(f"simulated-{time.strftime('%Y%m%dT%H%M%S')}"))
        self.data = None

    def person(self, participant):
        if not self.data or participant not in self.data["participants"]:
            raise ValueError(f"unknown participant: {participant!r}")
        return self.data["participants"][participant]

    def set_group(self, participant, group):
        if group not in GROUPS:
            raise ValueError(f"the group is one of {', '.join(GROUPS)}")
        if self.mode != "simulated":
            raise ValueError("the random groups of a study with people do not change")
        if any(s.info["phase"] == "training" for s in self.sessions(participant)):
            raise ValueError("the group cannot change after the first training session")
        self.person(participant)["group"] = group
        self._write()

    def sessions(self, participant, phase=None):
        self.person(participant)
        found = [Session(f.parent) for f in (self.folder / participant).glob("*-*/session.json")]
        found = [s for s in found if s.info["complete"] and phase in (None, s.info["phase"])]
        return sorted(found, key=lambda s: (PHASES.index(s.info["phase"]), s.info["index"]))

    def next_session(self, participant, phase, today=None):
        """Number of the next session of this phase. Raises if the order of the protocol does not permit it."""
        protocol, done = self.protocol, {p: self.sessions(participant, p) for p in PHASES}
        if self.mode == "prerecorded":
            raise ValueError("a prerecorded study has only the sessions of its data set")
        index = len(done[phase]) + 1
        if index > protocol.sessions(phase):
            raise ValueError(f"all {protocol.sessions(phase)} {phase} sessions are complete")
        if phase == "training" and len(done["calibration"]) < protocol.calibration_sessions:
            raise ValueError("complete the calibration sessions first")
        if phase == "evaluation" and len(done["training"]) < protocol.training_sessions:
            raise ValueError("complete the training sessions first")
        if phase != "evaluation" and done["evaluation"]:
            raise ValueError("the evaluation has started, so no more training data can be recorded")
        day = (today or date.today()).isoformat()
        if phase == "calibration" and self.mode == "live" and any(s.info["date"] == day for s in done[phase]):
            raise ValueError("the two calibration sessions must be on different days")
        return index

    def save(self, participant, phase, index, raw, **info):
        """Write one recording. A complete session is never replaced; a stopped one is kept apart and never used."""
        self.person(participant)
        if raw.shape[0] != len(CHANNELS) + len(AUX):
            raise ValueError("a recording has 12 channels")
        folder = self.folder / participant / f"{phase}-{index}"
        if not info["complete"]:
            folder = folder.with_name(f"{folder.name}-stopped-{time.strftime('%Y%m%dT%H%M%S')}")
        if folder.exists():
            raise FileExistsError(f"{folder.name} of {participant} exists and is not replaced")
        part = folder.with_name(folder.name.replace("-", "_") + ".part")
        shutil.rmtree(part, ignore_errors=True)
        part.mkdir(parents=True)
        np.save(part / "raw.npy", raw.astype(np.float32))
        text = dict(mode=self.mode, participant=participant, phase=phase, index=index, sfreq=SFREQ, channels=CHANNELS + AUX) | info
        (part / "session.json").write_text(json.dumps(text))
        part.rename(folder)
        return Session(folder)

    def path(self, participant, name):
        if not re.fullmatch(r"[a-z_]+\.(json|pt)", name):
            raise ValueError(name)
        self.person(participant)
        (self.folder / participant).mkdir(parents=True, exist_ok=True)
        return self.folder / participant / name
