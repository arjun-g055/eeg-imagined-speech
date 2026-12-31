"""Fill template.html from results/*.csv. Run: uv run python documentation/results_page/build.py"""
import json
from pathlib import Path

import pandas as pd
from PIL import Image

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
per = pd.read_csv(ROOT / "results/per_subject.csv")
summary = pd.read_csv(ROOT / "results/summary.csv").set_index("run_id")
MODELS = {"bandpower_lr": "band power", "eegnet": "EEGNet", "eegtcnet": "EEG-TCNet"}

hero = []
for condition, label, colour in (("inner", "Silent", "blue"), ("pronounced", "Aloud", "red")):
    for model, name in MODELS.items():
        run = f"{model}__within__{condition}__action__eeg"
        dots = (100 * per[per.run_id == run].balanced_accuracy).round(1).tolist()
        hero.append({"n": f"{label}, {name}", "c": colour, "d": dots, "m": round(100 * summary.loc[run, "mean"], 1)})
ctrl = []
for name, run, colour in (
    ("Band power, same person", "bandpower_lr__within__inner__action__eeg", "blue"),
    ("EEGNet, same person", "eegnet__within__inner__action__eeg", "blue"),
    ("EEGNet, new person", "eegnet__loso__inner__action__eeg", "blue"),
    ("Eye direction only", "signed_eog_lr__within__inner__cue__eog", "red"),
    ("Before the cue, new person", "bandpower_lr__loso__inner__precue__eeg", "red"),
    ("Random guessing", "dummy_stratified__within__inner__action__eeg", "red"),
    ("Shuffled labels", "bandpower_lr__within__inner__action__eeg__shuffled", "red"),
):
    row = summary.loc[run]
    ctrl.append({"n": name, "c": colour, "m": round(100 * row["mean"], 1), "l": round(100 * row.ci_low, 1),
                 "h": round(100 * row.ci_high, 1)})  # fmt: skip
html = (HERE / "template.html").read_text().replace("/*DATA*/", json.dumps({"hero": hero, "ctrl": ctrl}))
(HERE / "index.html").write_text(html)
board = Image.open(ROOT / "hardware/renders/eeg_afe8_3d_top.png").convert("RGB").crop((327, 289, 2448, 1896))
board.resize((1300, 985)).save(HERE / "board.jpg", quality=86)
