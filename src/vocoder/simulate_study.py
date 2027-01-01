"""A complete SIMULATED study: 8 simulated participants through all sessions. It shows that the software runs, nothing about people.

    uv run python -m src.vocoder.simulate_study [--people 8] [--effect 0.045]
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import torch

from src.vocoder import decoder as dec
from src.vocoder.evaluate import evaluate
from src.vocoder.protocol import STRATEGIES, Protocol
from src.vocoder.session import Recorder
from src.vocoder.sources import Simulated
from src.vocoder.store import Study, replace


def session_number(protocol, phase, index):
    before = dict(calibration=0, training=protocol.calibration_sessions, evaluation=protocol.calibration_sessions + protocol.training_sessions)
    return before[phase] + index


def seed_of(number, protocol, phase, index):
    """An own trial order for each participant and session."""
    return 1000 * number + session_number(protocol, phase, index)


def person(job):
    participant, effect, root = job
    torch.set_num_threads(1)
    study = Study("simulated", root)
    p, number, decoder = study.protocol, study.person(participant)["number"], None
    for phase in ("calibration", "training", "evaluation"):
        for index in range(1, p.sessions(phase) + 1):
            if len(study.sessions(participant, phase)) >= index:
                continue
            source = Simulated(number, p.words, session_number(p, phase, index), effect, speed=None)
            r = Recorder(study, participant, phase, source, seed_of(number, p, phase, index), decoder)
            for event in r.run():
                if event and event["type"] == "screen" and event["screen"] == "rest":
                    r.strategy = STRATEGIES[r.trials[-1]["block"] % len(STRATEGIES)] if r.trials else "Natural"
            if phase == "training":
                dec.update(decoder, study.sessions(participant))
        if phase == "calibration":
            decoder = dec.calibrate(study.sessions(participant), p.words, "simulated")
    decoder.save(study.path(participant, "decoder.pt"))
    result = evaluate(decoder, study.sessions(participant))
    replace(study.path(participant, "evaluation.json"), lambda part: part.write_text(json.dumps(result)))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--people", type=int, default=8)
    parser.add_argument("--effect", type=float, default=0.045)
    args = parser.parse_args()
    study = Study("simulated")
    if study.data:
        raise SystemExit(f"{study.folder} has a simulated study. Move it away first.")
    study.create(Protocol(participants=args.people), seed=2027)
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        for r in pool.map(person, [(p, args.effect, None) for p in study.data["participants"]]):
            print(r["participant"], r["group"], "SIMULATED", {m: round(v["interval_accuracy"], 2) for m, v in r["methods"].items()}, flush=True)


if __name__ == "__main__":
    main()
