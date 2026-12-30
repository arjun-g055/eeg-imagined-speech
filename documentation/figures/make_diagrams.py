"""Draw the hardware block diagram and the end-to-end diagram.

Run: uv run python documentation/figures/make_diagrams.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent
INK, MUTED = "#1c2733", "#55616d"
SIGNAL, POWER, BUILT = "#1757ac", "#b3261e", "#e7f0fa"
CAUTION = "Research prototype. Not a medical device. Not evaluated for safety on people."
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 9, "text.color": INK,
                     "svg.hashsalt": "eeg", "savefig.dpi": 300})


def canvas(w, h, title, notes):
    """One unit is one inch, so text sizes are true to the page. Returns the axes."""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, w), ylim=(0, h))
    ax.axis("off")
    ax.text(0.2, h - 0.3, title, size=13, weight="bold", va="center")
    for i, note in enumerate(reversed(notes)):
        ax.text(0.2, 0.2 + 0.2 * i, note, size=9, weight="bold" if note == CAUTION else "normal", va="center")
    return ax


def box(ax, x, y, w, h, title, lines=(), built=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.07", lw=1.2, ec=INK,
                                fc=BUILT if built else "white", ls="-" if built else (0, (4, 3))))
    n = title.count("\n") + 1
    top = y + h / 2 + (0.17 * n + 0.16 * len(lines)) / 2
    ax.text(x + w / 2, top - 0.085 * n, title, weight="bold", ha="center", va="center", size=9.5, linespacing=1.15)
    for i, line in enumerate(lines):
        ax.text(x + w / 2, top - 0.17 * n - 0.16 * (i + 0.5), line, ha="center", va="center", size=8, color=MUTED)


def arrow(ax, points, label="", at=None, color=INK, dashed=False, both=False, ha="center"):
    ls = (0, (4, 3)) if dashed else "-"
    *head, a, b = points
    if head:
        ax.plot(*zip(*head, a), color=color, lw=1.3, ls=ls, solid_capstyle="butt")
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="<|-|>" if both else "-|>", color=color, lw=1.3, ls=ls,
                                          shrinkA=0, shrinkB=0, mutation_scale=10))
    if label:
        ax.text(*at, label, size=8, ha=ha, va="center", color=color)


def save(ax, name):
    for ext, meta in (("png", {}), ("svg", {"metadata": {"Date": None}})):
        ax.figure.savefig(OUT / f"{name}.{ext}", **meta)
    plt.close(ax.figure)


def hardware():
    ax = canvas(10, 5.3, "Proposed 8-channel EEG board: designed, not built",
                [CAUTION, "Blue: signals and data.  Red: power.  Source: the KiCad schematic in hardware/kicad."])
    ax.add_patch(FancyBboxPatch((2.15, 0.62), 6.0, 4.13, boxstyle="round,pad=0,rounding_size=0.1", lw=1, ec=MUTED,
                                fc="#f5f6f7"))
    ax.text(2.3, 4.55, "On the board (eeg_afe8)", size=8.5, color=MUTED, va="center")
    box(ax, 0.2, 2.75, 1.4, 1.5, "Electrodes", ["F7, FC5, T7, CP5,", "Fz, Cz, FC6, CP6", "reference: A2", "bias: Fpz"])
    box(ax, 2.3, 2.75, 1.5, 1.5, "Protection\nand filter", ["ESD clamps", "160k per line", "220 pF to reference"])
    box(ax, 4.55, 2.75, 1.4, 1.5, "ADS1299", ["8 channels, 24 bit", "250 samples/s", "gain 12"])
    box(ax, 6.65, 2.75, 1.35, 1.5, "nRF52840\nmodule", ["Bluetooth LE"])
    box(ax, 8.6, 2.75, 1.2, 1.5, "Receiver", ["not designed"])
    box(ax, 0.2, 0.95, 1.4, 1.0, "Battery", ["1 cell, removed", "to charge it"])
    box(ax, 2.3, 0.95, 1.5, 1.0, "Fuse, reverse\nprotection, switch")
    box(ax, 4.55, 0.95, 1.4, 1.0, "LM27762", ["+2.5 V and -2.5 V"])
    box(ax, 6.65, 0.95, 1.35, 1.0, "TPS7A20", ["+3.0 V"])
    for x0, x1, middle in ((1.6, 2.3, 1.87), (3.8, 4.55, 4.17)):
        arrow(ax, [(x0, 3.85), (x1, 3.85)], "8 + ref.", (middle, 4.0), SIGNAL)
        arrow(ax, [(x1, 3.1), (x0, 3.1)], "bias", (middle, 3.25), SIGNAL)
    arrow(ax, [(5.95, 3.5), (6.65, 3.5)], "SPI,\ncontrol", (6.3, 3.75), SIGNAL, both=True)
    arrow(ax, [(8.0, 3.5), (8.6, 3.5)], "radio", (8.37, 3.65), SIGNAL)
    arrow(ax, [(1.6, 1.45), (2.3, 1.45)], color=POWER)
    arrow(ax, [(3.8, 1.45), (4.55, 1.45)], "+BATT", (4.17, 1.6), POWER)
    arrow(ax, [(4.17, 1.45), (4.17, 0.74), (7.3, 0.74), (7.3, 0.95)], color=POWER)
    arrow(ax, [(5.0, 1.95), (5.0, 2.75)], "+2.5 V, -2.5 V", (4.93, 2.35), POWER, ha="right")
    arrow(ax, [(7.3, 1.95), (7.3, 2.75)], "+3.0 V", (7.37, 2.35), POWER, ha="left")
    arrow(ax, [(7.3, 2.2), (5.6, 2.2), (5.6, 2.75)], color=POWER)
    save(ax, "hardware_block_diagram")


def end_to_end():
    ax = canvas(10, 6.1, "What runs on recorded data, and what is only proposed",
                [CAUTION, "Filled boxes, solid lines: software that runs on recorded data.  "
                          "Dashed boxes and lines: proposed, not built, no data."])
    ax.text(0.2, 5.4, "Offline evaluation and replay demo, on a public dataset", size=10, weight="bold", color=SIGNAL)
    box(ax, 0.2, 3.35, 1.75, 1.7, "Recorded dataset", ["OpenNeuro ds003626", "10 people, 4 words", "128 EEG channels,", "1024 Hz"], True)
    box(ax, 2.6, 4.25, 2.0, 0.95, "Preprocessing", ["0.5-40 Hz, 50 Hz notch,", "128 Hz, zero-phase filter"], True)
    box(ax, 5.25, 4.25, 2.0, 0.95, "Models", ["band power + logistic", "regression, 2 networks"], True)
    box(ax, 7.9, 4.25, 1.9, 0.95, "Evaluation", ["held-out session or", "person, with controls"], True)
    box(ax, 2.6, 3.0, 2.0, 0.95, "Causal preprocessing", ["same band and rate,", "past samples only"], True)
    box(ax, 5.25, 3.0, 2.0, 0.95, "Demo classifier", ["1 network, participant 1,", "separate training run"], True)
    box(ax, 7.9, 3.0, 1.9, 0.95, "Replay demo", ["replays a recording;", "not live EEG"], True)
    for y in (4.72, 3.47):
        for x0, x1 in ((1.95, 2.6), (4.6, 5.25), (7.25, 7.9)):
            arrow(ax, [(x0, y), (x1, y)])
    ax.plot((0.2, 9.8), (2.62, 2.62), color=MUTED, lw=1)
    ax.text(5, 2.62, "no connection: no result above comes from this hardware", size=9, ha="center", va="center",
            weight="bold", color=POWER, bbox=dict(fc="white", ec="none", pad=4))
    ax.text(0.2, 2.2, "Proposed hardware path: designed on paper, not built", size=10, weight="bold", color=MUTED)
    for x, title, lines in ((0.2, "Person wearing\n8 electrodes", ["needs ethics approval", "and a safety review"]),
                            (2.72, "eeg_afe8 board", ["ADS1299, 250 samples/s,", "battery, Bluetooth LE"]),
                            (5.24, "Firmware and\nreceiver", ["not started"]),
                            (7.76, "Live decoding", ["not started"])):
        box(ax, x, 0.85, 2.04, 1.05, title, lines)
        if x > 1:
            arrow(ax, [(x - 0.48, 1.37), (x, 1.37)], dashed=True)
    save(ax, "end_to_end")


if __name__ == "__main__":
    hardware()
    end_to_end()
