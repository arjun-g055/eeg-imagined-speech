"""uv run streamlit run demo/app.py"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # Streamlit puts only demo/ on the path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from demo.stream import CHECKPOINTS, CHUNK, Classifier, Recording, Replay, speak, spanish_voice
from src.preprocessing.events import SFREQ_RAW
from src.preprocessing.loader import EEG_CHANNELS, MONTAGES, SITES_8, WORDS, CausalFilter

ENGLISH = {"arriba": "up", "abajo": "down", "derecha": "right", "izquierda": "left"}
SHOWN = [EEG_CHANNELS.index(c) for c in MONTAGES[8]]
SPACING_UV, SECONDS_SHOWN = 100, 5

st.set_page_config(page_title="Recorded EEG replay", layout="wide")
st.warning("Recorded-data replay. Not live EEG. Not brain-to-speech decoding. Research prototype, not a medical device.")
st.title("Recorded EEG replay")

ready = sorted(p.stem for p in CHECKPOINTS.glob("*.pt"))
if not ready:
    st.error("No demo classifier found. Run: uv run python -m demo.train --condition pronounced")
    st.stop()

left, middle, right = st.columns(3)
condition = left.selectbox("Condition", ready, disabled=st.session_state.get("play", False))
speed = middle.select_slider("Replay speed", [1, 2, 4], format_func=lambda s: f"{s}x")
voice = right.toggle("Speak the predicted word", disabled=spanish_voice() is None)
if spanish_voice() is None:
    right.caption("Speech needs the macOS `say` command.")

if st.session_state.get("condition") != condition or left.button("Restart from the beginning"):
    try:
        info = Classifier(condition)
        st.session_state.replay = Replay(Recording(info.info["subject"], info.info["held_out_session"], condition), info)
    except FileNotFoundError as error:
        st.error(f"Recorded data are missing: {error}")
        st.stop()
    st.session_state.condition = condition
    st.session_state.clock = time.time()

replay = st.session_state.replay
info = replay.classify.info
if condition == "pronounced":
    st.info("Pronounced speech: the word was said aloud, so these signals contain muscle activity. A correct answer here "
            "is not evidence of decoding brain activity.")  # fmt: skip
st.write(
    f"Participant {info['subject']}, session {info['held_out_session']}, which the classifier ({info['model']}) never "
    f"saw in training. Whole session, computed in advance: {info['held_out_correct']} of {info['held_out_trials']} "
    f"correct (guessing: 25 %)."
)
if info["p_above_chance"] >= 0.05:
    st.error("This classifier is not better than guessing on this session, so its confidence values mean nothing.")


def restart_clock():
    st.session_state.clock = time.time()


play = st.toggle("Play", key="play", on_change=restart_clock)


def signal_figure():
    n = SECONDS_SHOWN * CausalFilter.SFREQ_OUT
    x = replay.buffer[SHOWN, -n:]
    t = replay.seconds + (np.arange(x.shape[1]) - x.shape[1]) / CausalFilter.SFREQ_OUT
    fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
    ax.plot(t, x.T - SPACING_UV * np.arange(len(SHOWN)), color="#191919", lw=0.7)
    ax.set_yticks(-SPACING_UV * np.arange(len(SHOWN)), SITES_8)
    ax.set(xlim=(replay.seconds - SECONDS_SHOWN, replay.seconds), ylim=(-SPACING_UV * len(SHOWN), SPACING_UV))
    ax.set_xlabel(f"Time in the recording (s). Rows are {SPACING_UV} µV apart; 8 of 128 channels shown.")
    ax.spines[["top", "right"]].set_visible(False)
    return fig


@st.fragment(run_every=0.5 if play else None)
def stream():
    if play and not replay.finished:
        now = time.time()
        # At most 4 s of signal per refresh, so a slow computer falls behind instead of freezing.
        chunks = int(min((now - st.session_state.clock) * speed, 4) * SFREQ_RAW / CHUNK)
        if chunks:
            st.session_state.clock = now
        for _ in range(chunks):
            row = replay.advance()
            if row and voice:
                speak(row["prediction"])

    phase, word = replay.now()
    a, b, c, d = st.columns(4)
    a.metric("Trial phase", phase)
    b.metric("True word", f"{word} ({ENGLISH[word]})" if word else "none yet")
    last = replay.history[-1] if replay.history else None
    c.metric("Last prediction", last["prediction"] if last else "none yet")
    d.metric("Truth for that trial", last["truth"] if last else "none yet")
    if replay.finished:
        st.success("End of the recorded trials.")

    signals, result = st.columns([2, 1])
    fig = signal_figure()
    signals.pyplot(fig, alt="The last 5 seconds of eight filtered EEG channels")
    plt.close(fig)
    if last:
        result.write("Class probabilities for the last completed trial")
        result.bar_chart(pd.DataFrame({"probability": [last[w] for w in WORDS]}, index=list(WORDS)), horizontal=True,
                         sort=False, height=220)  # fmt: skip
        table = pd.DataFrame(replay.history)[::-1]
        st.metric("Running accuracy (guessing: 25 %)", f"{100 * last['running_accuracy']:.0f} % of {len(table)}")
        st.dataframe(table[["trial_id", "truth", "prediction", "correct", "running_accuracy"]], hide_index=True)

    if replay.filter_ms:
        rows = {f"Filter, per {1000 * CHUNK // SFREQ_RAW} ms chunk": replay.filter_ms, "Classifier, per trial": replay.inference_ms}
        st.write("Computing time on this computer (ms)")
        st.table(pd.DataFrame({k: {"median": f"{np.median(v):.2f}", "95th percentile": f"{np.percentile(v, 95):.2f}"}
                               for k, v in rows.items() if v}).T)  # fmt: skip
        st.caption("Computing time is a small part of the delay. A prediction needs the whole window, which ends 3.5 s after "
                   "the trial starts, and the causal filter itself delays the signal by about 17-24 ms at 5-30 Hz and "
                   "147 ms at 1 Hz.")  # fmt: skip


stream()
