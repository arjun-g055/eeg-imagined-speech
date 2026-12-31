"""Signal figures of phase 2: waveforms, spectra, trial timelines and the shared samples of nm000113.

    uv run python -m src.preprocessing.unified_figures

Files with nm000174 in the name show data under CC-BY-NC-ND. The others do not.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

from src.decoding.core import BANDS
from src.preprocessing import cue_groups as links
from src.preprocessing.unified import SUBJECTS, load

OUT = links.ROOT / "figures/phase2/signal"
BLUE, ORANGE, GREEN, PINK, SKY, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#777777"
PARTS = {"open": ("ds_inner", "bcic"), "nm000174": ("agu_trad", "agu_game")}
NAME = {
    "ds_inner": "ds_inner (ds003626)",
    "bcic": "bcic (nm000113)",
    "agu_trad": "agu_trad (nm000174, traditional)",
    "agu_game": "agu_game (nm000174, game)",
}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})


def save(fig, name):
    fig.supxlabel("Research prototype. Not a medical device.", x=0.995, ha="right", fontsize=6, color=GREY)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def waveforms(part):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), layout="constrained")
    for ax, c in zip(axes, PARTS[part]):
        X, meta, info = load(c, 1)
        pick = [info["ch_names"].index(n) for n in info["fixed8"]]
        k = 0
        for row, ch in enumerate(pick):
            ax.plot(info["times"], X[k, ch] - 60 * row, color=BLUE, lw=0.8)
        ax.set_yticks([-60 * r for r in range(8)], info["fixed8"])
        ax.plot([info["times"][-1] * 1.02] * 2, [-60, -10], color="k", lw=2, clip_on=False)
        ax.text(info["times"][-1] * 1.035, -35, "50 µV", rotation=90, va="center", fontsize=8)
        ax.set(title=f"{NAME[c]}\nparticipant 1, first trial, “{meta.word[k]}”", xlabel="Time from the event (s)")
    save(fig, f"waveforms_{part}")


def spectra(part):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, layout="constrained")
    for ax, c in zip(axes, PARTS[part]):
        curves = []
        for s in SUBJECTS[c]:
            X, _, info = load(c, s)
            X = X[:, [info["ch_names"].index(n) for n in info["fixed8"]]]
            f, P = signal.periodogram(X, info["sfreq"], window="hann", detrend="linear")
            grid = np.arange(1, 45, 0.5)
            curves.append(np.interp(grid, f, np.median(P, (0, 1))))
            ax.plot(grid, curves[-1], color=GREY, lw=0.5, alpha=0.7, label="one participant" if s == 1 else None)
        ax.plot(grid, np.median(curves, 0), color=BLUE, lw=2, label="median of participants")
        for i, (band, (low, high)) in enumerate(list(BANDS.items())[:5]):
            ax.axvspan(low, high, color=GREY, alpha=0.06 + 0.08 * (i % 2), lw=0)
            ax.text((low * high) ** 0.5, 0.98, "δθαβγ"[i], transform=ax.get_xaxis_transform(), ha="center", va="top")
        ax.set(xscale="log", yscale="log", xlim=(1, 44), title=NAME[c], xlabel="Frequency (Hz)")
        ax.set_xticks([1, 2, 4, 8, 13, 30, 40], ["1", "2", "4", "8", "13", "30", "40"])
        ax.minorticks_off()
    axes[0].set_ylabel("Power density (µV²/Hz)\nmedian of trials and 8 electrodes")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    save(fig, f"spectra_{part}")


def timelines():
    rows = [
        ("ds_inner", 0, [(0, 0.5, "fix.", GREY), (0.5, 1.0, "arrow", ORANGE), (1.0, 3.5, "silent speech", BLUE)],
         (1.0, 3.5), (-1.0, 0.5)),
        ("bcic", 0, [(-3.0, -1.0, "spoken cue", ORANGE), (-1.0, 0, "cross", GREY)]
         + sum([[(3 * r, 3 * r + 2, f"imagine {r + 1}", BLUE), (3 * r + 2, 3 * r + 3, "cross", GREY)] for r in range(4)], [])[:-1],
         (0, 3.105), None),
        ("agu_trad", 0, [(-7.6, -5.6, "rest", GREY)]
         + [(-5.6 + 1.4 * r, -4.2 + 1.4 * r, f"{r + 1}", BLUE if r > 3 else SKY) for r in range(7)] + [(4.2, 6.2, "rest", GREY)],
         (0, 1.4), (-7.0, -5.6)),
        ("agu_game", 0, [(-2.4, -1.4, "moves", GREY), (-1.4, 0, "arrow", ORANGE), (0, 1.4, "imagine", BLUE),
                         (1.4, 2.8, "say aloud", PINK), (2.8, 3.8, "moves", GREY)], (0, 1.4), (-2.4, -1.4)),
    ]  # fmt: skip
    fig, ax = plt.subplots(figsize=(11, 4.2), layout="constrained")
    for y, (c, _, blocks, main, control) in enumerate(rows):
        y = -1.5 * y
        for a, b, text, colour in blocks:
            ax.barh(y, b - a, left=a, height=0.55, color=colour, alpha=0.45, edgecolor="white")
            ax.text((a + b) / 2, y, text, ha="center", va="center", fontsize=6)
        ax.plot(main, [y - 0.42] * 2, color="k", lw=3, solid_capstyle="butt")
        if control:
            ax.plot(control, [y + 0.42] * 2, color=GREEN, lw=3, solid_capstyle="butt")
    ax.plot([], [], color="k", lw=3, label="main window")
    ax.plot([], [], color=GREEN, lw=3, label="control window (none in bcic)")
    ax.text(-5.6, -3 + 0.62, "written word on the screen until 4.2 s; a beep at 1 to 5", fontsize=7)
    ax.axvline(0, color="k", lw=0.6, ls=":")
    ax.set_yticks([-1.5 * i for i in range(4)], [NAME[r[0]].replace(" (", "\n(") for r in rows])
    ax.set(xlabel="Time from the event of the trial (s). bcic: nominal times; the cross lasts 0.8 to 1.2 s", xlim=(-8, 12))
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    ax.set_title("Where the windows are in each paradigm", loc="left")
    save(fig, "timelines")


def timeline_check():
    """Grand averages that test the assumed times: responses to the word at -5.6 s, beeps, border colours, speech."""
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), layout="constrained")
    marks = {
        "agu_trad": [(-5.6 + 1.4 * r, "beep" if r < 5 else "no beep") for r in range(7)][:6],
        "agu_game": [(-1.4, "arrow"), (0, "green border"), (1.4, "blue border: speak")],
    }
    for ax, c, window in zip(axes, marks, ((-7.6, 2.79), (-2.39, 2.79))):
        mean = []
        for s in SUBJECTS[c]:
            X, meta, info = load(c, s, window)
            X = X[(meta.rep == 0).to_numpy()]
            X = X - X.mean(-1, keepdims=True)
            mean.append(np.median(X, 0))
        for names, colour in ((("O1", "O2", "POz"), BLUE), (("Fz", "Cz", "AFz"), ORANGE)):
            m = np.stack([a[[info["ch_names"].index(n) for n in names]].mean(0) for a in mean])
            se = m.std(0, ddof=1) / len(m) ** 0.5
            ax.plot(info["times"], m.mean(0), color=colour, lw=1.2, label=", ".join(names))
            ax.fill_between(info["times"], m.mean(0) - se, m.mean(0) + se, color=colour, alpha=0.2, lw=0)
        for t, text in marks[c]:
            ax.axvline(t, color="k", lw=0.7, ls=":")
            ax.text(t + 0.03, 1.0, text, transform=ax.get_xaxis_transform(), fontsize=7, va="top")
        ax.set(ylabel="Potential (µV)", xlabel="Time from the first event of the cue (s)", xlim=window)
        ax.set_title(f"{NAME[c]}: mean and standard error of 15 participants", loc="left", pad=8)
        ax.legend(frameon=False, fontsize=7, loc="lower left")
    save(fig, "timeline_check_nm000174")


def shared_samples(subject=1):
    X, t, names = links.read_epochs(subject)
    m = links.exact_matches(X, t.step.to_numpy())
    good = m[m.err <= 1.01]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), layout="constrained")
    ax = axes[0, 0]
    r = good[t.run.to_numpy()[good.i] != t.run.to_numpy()[good.j]].sort_values("lag").iloc[0]
    i, j, lag = int(r.i), int(r.j), int(r.lag)
    for row, ch in enumerate(("Fz", "C3", "Pz", "Oz")):
        c = names.index(ch)
        base = X[i, c, lag:].mean() + 60 * row
        a, b = np.arange(lag - 60, links.T), np.arange(0, links.T - lag + 60)
        ax.plot(a / 256, X[i, c, a] - base, color=BLUE, lw=3, alpha=0.5)
        ax.plot((lag + b) / 256, X[j, c, b] - base, color=ORANGE, lw=0.9)
        ax.text((lag - 62) / 256, -60 * row, ch, ha="right", va="center", fontsize=8)
    ax.axvspan(lag / 256, links.T / 256, color=GREY, alpha=0.15, lw=0)
    ax.plot([], [], color=BLUE, lw=3, alpha=0.5, label=f"epoch {i} ({t.official_split[i]})")
    ax.plot([], [], color=ORANGE, lw=0.9, label=f"epoch {j} ({t.official_split[j]})")
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncols=2)
    ax.set_ylim(top=ax.get_ylim()[1] + 40)
    ax.set(xlabel=f"Time in epoch {i} (s)", yticks=[], title=f"a  Same raw samples in two epochs of “{t.word[i]}”")

    ax = axes[0, 1]
    bins = np.geomspace(0.05, m.err[np.isfinite(m.err)].max(), 50)
    ax.hist(m.err[m.err <= 1.01].clip(lower=0.05), bins, color=BLUE, label=f"exact links ({len(good)})")
    ax.hist(m.err[m.err > 1.01], bins, color=GREY, label="best place of the other epochs")
    ax.set(xscale="log", xlabel="Largest difference in 64 channels (EDF rounding steps)", ylabel="Epochs",
           title=f"b  Exact links stand apart (participant {subject})")  # fmt: skip
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 0]
    n, word = len(X), t.word.to_numpy()
    stop = np.full(n, links.T)
    stop[good.i] = good.lag - np.random.default_rng(0).integers(1, links.GAP + 1, len(good))
    d = links.edge_distance(X, np.arange(n), stop, np.arange(n))
    bins = np.geomspace(10, d.max(), 60)
    for x, colour, label in (
        (d[good.i, good.j], BLUE, "known links, overlap hidden"),
        (d[word[:, None] != word[None]], GREY, "pairs of different words"),
    ):
        ax.hist(x, bins, weights=np.full(x.size, 100 / x.size), color=colour, alpha=0.8, label=label)
    ax.axvline(links.STRONG, color="k", lw=0.8, ls=":")
    ax.set(xscale="log", xlabel="Edge distance (squared Mahalanobis)", ylabel="Share (%)",
           title=f"c  The DC level links epochs across a gap (participant {subject})")  # fmt: skip
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 1]
    v = pd.read_csv(links.OUT.with_name("bcic_cue_groups_validation.csv"))
    across = v.links_across_official_splits
    ax.bar(v.subject, v.exact_links - across, color=SKY, label="inside one official split")
    ax.bar(v.subject, across, bottom=v.exact_links - across, color=ORANGE, label="across train, validation, test")
    ax.set(xlabel="Participant", ylabel="Exact links", xticks=v.subject, ylim=(0, 290),
           title=f"d  {across.sum()} of {v.exact_links.sum()} exact links cross the official split")  # fmt: skip
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncols=2)
    for ax in axes.flat:
        ax.title.set_ha("left")
        ax.title.set_position((0, 1))
    save(fig, "bcic_shared_samples")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for part in PARTS:
        waveforms(part)
        spectra(part)
    timelines()
    timeline_check()
    shared_samples()
