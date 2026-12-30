"""Figures that describe the recordings, before any decoding.

    uv run python -m src.evaluation.signal_figures              # all figures
    uv run python -m src.evaluation.signal_figures montages     # one, by function name

Writes PNG (300 dpi) and SVG to figures/signal/. CAPTIONS.md is written when all figures are drawn. Group figures use
every participant found in data/derived.
"""

import sys
from functools import cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy import signal, stats  # noqa: E402

from src.preprocessing.build import continuous  # noqa: E402
from src.preprocessing.events import CONDITIONS, SFREQ_RAW, bdf_path  # noqa: E402
from src.preprocessing.loader import (  # noqa: E402
    DERIVED,
    EEG_CHANNELS,
    EXG_CHANNELS,
    HEOG_SIGN,
    MONTAGES,
    SITES,
    SITES_16,
    VEOG_SIGN,
    WORDS,
    CausalFilter,
    load_trials,
)

OUT = Path(__file__).resolve().parents[2] / "figures/signal"

INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#efefef"
# Checked with the dataviz palette validator (light surface). Orange and yellow are close, so words also differ by
# line style or marker.
WORD_COLOR = dict(zip(WORDS, ("#257de0", "#f47230", "#00b894", "#f2a600")))
WORD_STYLE = dict(zip(WORDS, ("-", "--", "-", "--")))
WORD_MARKER = dict(zip(WORDS, "^v><"))  # the direction each word means
ENGLISH = dict(zip(WORDS, ("up", "down", "right", "left")))
CONDITION_COLOR = dict(zip(CONDITIONS, ("#ec4647", "#6a4ce2", "#008a17")))
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("diverging", ["#0e3d7e", "#257de0", NEUTRAL, "#ec4647", "#8c1a1b"])
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "low gamma": (30, 40)}
MUSCLE = (20, 100)  # Hz, without 47-53 Hz

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.titlelocation": "left", "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.4, "figure.constrained_layout.use": True,
    "savefig.dpi": 300, "svg.fonttype": "path", "svg.hashsalt": "eeg",
})  # fmt: skip


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.svg", dpi=200, metadata={"Date": None})
    plt.close(fig)


def electrode_info(channels=EEG_CHANNELS):
    info = mne.create_info(list(channels), 128, "eeg")
    return info.set_montage("biosemi128")


def mark_cue(ax, start=0.0, stop=0.55, label=True):
    """Shade the time the triangle was on the screen."""
    ax.axvspan(start, stop, color=NEUTRAL, zorder=0, lw=0)
    if label:
        ax.text((start + stop) / 2, 0.98, "triangle\nshown", transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=6.5, color=MUTED)  # fmt: skip


@cache
def example():
    """sub-01 ses-03, referenced to the earlobes, unfiltered, and its trial table."""
    raw = mne.io.read_raw_bdf(bdf_path(1, 3), verbose="error").pick(EEG_CHANNELS + [f"EXG{i}" for i in range(1, 9)])
    raw.load_data(verbose="error").set_eeg_reference(["EXG1", "EXG2"], verbose="error")
    table = pd.read_csv(DERIVED / "events/sub-01_ses-03.csv")
    return raw.pick(EEG_CHANNELS + EXG_CHANNELS), table


def raw_multichannel():
    raw, table = example()
    trials = table[(table["run"] == 2)].iloc[5:7]
    start = trials["onset"].iloc[0] / SFREQ_RAW - 1
    channels = [SITES[s] for s in SITES_16] + ["EXG3", "EXG6", "EXG7"]
    labels = [f"{s} ({SITES[s]})" for s in SITES_16] + ["EXG3, temple", "EXG6, above eye", "EXG7, mouth"]
    window = slice(round(start * SFREQ_RAW), round((start + 13.5) * SFREQ_RAW))
    x = raw.get_data(channels, units="uV")[:, window]
    x = signal.detrend(x)
    t = np.arange(x.shape[1]) / SFREQ_RAW
    fig, ax = plt.subplots(figsize=(7.2, 6))
    step = 120
    for i, trace in enumerate(x):
        ax.plot(t, trace - i * step, color=INK if i < 16 else CONDITION_COLOR["inner"], lw=0.4, rasterized=True)
    marks = [("onset", "42 dot"), ("cue", "cue"), ("action", "44 action"), ("relax", "45 relax"), ("rest", "46 rest")]
    for _, row in trials.iterrows():
        for column, name in marks:
            name = f"{31 + row['label']} cue, {WORDS[row['label']]}" if column == "cue" else name
            at = row[column] / SFREQ_RAW - start
            ax.axvline(at, color=WORD_COLOR["arriba"], lw=0.7)
            ax.text(at, step * 0.9, name, rotation=60, fontsize=6.5, color=MUTED)
    ax.plot([13.7, 13.7], [-16 * step, -16 * step + 100], color=INK, lw=1.5, clip_on=False)
    ax.text(13.8, -16 * step + 50, "100 µV", va="center", fontsize=7, clip_on=False)
    ax.set(yticks=[-i * step for i in range(len(x))], yticklabels=labels, xlabel="Time (s)", xlim=(0, 13.5),
           ylim=(-len(x) * step + 20, step * 0.8))  # fmt: skip
    ax.grid(False)
    ax.set_title("Unfiltered EEG, two inner-speech trials", pad=48)
    save(fig, "01_raw_multichannel")
    return (
        "01_raw_multichannel",
        "Raw multichannel recording",
        """
        13.5 s of participant sub-01, session 3, run 2 (inner speech). Black: 16 of the 128 EEG electrodes, labelled with
        the nearest 10-10 position and the BioSemi name. Purple: eye and mouth electrodes. Signals are referenced to the
        mean of the two earlobes; a straight line is subtracted from each channel for display; no filter is applied. Vertical
        lines are the recorded triggers. Large deflections shared by the frontal and eye channels are blinks. FC5 (D10) is a noisy contact in this recording: such channels are kept, not repaired.""",
    )


def filtering():
    raw, table = example()
    data = {"unfiltered": raw.get_data(MONTAGES[32], units="uV")}
    for config in ("broad", "model", "causal"):
        data[config] = continuous(raw, config, MONTAGES[32])[0]
    rate = dict(unfiltered=1024, broad=1024, model=1024, causal=128)
    color = dict(zip(data, (MUTED, "#257de0", "#f47230", "#008a17")))
    text = dict(unfiltered="unfiltered", broad="broad 0.5–100 Hz", model="model 0.5–40 Hz, zero phase",
                causal="causal 0.5–40 Hz, 128 Hz")  # fmt: skip
    channel = MONTAGES[32].index(SITES["Oz"])
    fig = plt.figure(figsize=(7.2, 5.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.15, 1])
    ax = fig.add_subplot(grid[0, :])
    row = table[table["run"] == 2].iloc[5]
    begin = row["onset"] / SFREQ_RAW - 0.5
    for i, name in enumerate(data):
        y = data[name][channel, round(begin * rate[name]) : round((begin + 6) * rate[name])]
        ax.plot(np.arange(len(y)) / rate[name], y - np.median(y) - i * 80, color=color[name], lw=0.6)
        ax.text(6.05, -i * 80, text[name].replace(", ", "\n"), va="center", fontsize=7)
    ax.plot([-0.1, -0.1], [-290, -240], color=INK, lw=1.5, clip_on=False)
    ax.text(-0.16, -265, "50 µV", rotation=90, va="center", ha="right", fontsize=7)
    ax.set(xlabel="Time (s)", xlim=(0, 6), yticks=[], title="a  Oz (A23), one trial")
    ax.spines["left"].set_visible(False)

    ax = fig.add_subplot(grid[1, 0])
    for name, x in data.items():
        f, p = signal.welch(x[:, 30 * rate[name] :], rate[name], nperseg=8 * rate[name])
        ax.semilogy(f, np.median(p, axis=0), color=color[name], lw=1.1, label=name)
    ax.set(xlim=(0, 130), ylim=(1e-6, 1e4), xlabel="Frequency (Hz)", ylabel="Power density (µV²/Hz)",
           title="b  Spectrum, median of 32 channels")  # fmt: skip
    ax.legend(loc="lower left", fontsize=7)

    ax = fig.add_subplot(grid[1, 1])
    f, h = signal.freqz_sos(CausalFilter(SFREQ_RAW, 1).sos, 1 << 16, fs=SFREQ_RAW)
    ax.plot(f, 20 * np.log10(np.abs(h) + 1e-9), color=color["causal"], lw=1.1)
    ax.axvspan(64, 130, color=NEUTRAL, lw=0, zorder=0)
    ax.text(97, -8, "would alias at\n128 samples/s", ha="center", va="top", fontsize=7, color=MUTED)
    ax.set(xlim=(0, 130), ylim=(-100, 5), xlabel="Frequency (Hz)", ylabel="Gain (dB)", title="c  Causal filter")
    save(fig, "02_filtering")
    worst = 20 * np.log10(np.abs(h[f >= 64]).max())
    return (
        "02_filtering",
        "Before and after filtering",
        f"""
        Participant sub-01, session 3. (a) The same 6 s at electrode Oz before and after each filter; the causal filter
        delays the signal. (b) Power spectra over the whole recording. The peak at 50 Hz is mains interference and is
        removed by the notch. (c) Gain of the causal filter before decimation: at and above 64 Hz, which would fold back
        into the 128 Hz signal, it is {worst:.0f} dB or lower.""",
    )


def electrodes():
    info = electrode_info()
    position = np.array([ch["loc"][:3] for ch in info["chs"]])
    # azimuthal equidistant projection: distance from the vertex is proportional to the angle from it
    unit = position / np.linalg.norm(position, axis=1, keepdims=True)
    angle = np.arccos(unit[:, 2]) / (np.pi / 2)
    xy = unit[:, :2] / np.maximum(np.linalg.norm(unit[:, :2], axis=1, keepdims=True), 1e-9) * angle[:, None]
    site = {v: k for k, v in SITES.items()}
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.6))
    for ax, n in zip(axes.flat, (64, 32, 16, 8)):
        chosen = [EEG_CHANNELS.index(c) for c in MONTAGES[n]]
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="#bdbdbd", lw=0.8))
        ax.plot([-0.1, 0, 0.1], [0.995, 1.1, 0.995], color="#bdbdbd", lw=0.8)
        ax.scatter(*xy.T, s=9, color="#cfcfcf", lw=0)
        ax.scatter(*xy[chosen].T, s=60 if n < 64 else 34, color="#257de0", lw=0)
        for i in chosen:
            name = site[EEG_CHANNELS[i]] + (f"\n{EEG_CHANNELS[i]}" if n < 32 else "")
            # these five would collide with their neighbours, so their labels stand beside the electrode
            beside = {"FC1": 1, "CP1": 1, "FC2": -1, "CP2": -1, "FCz": 1}.get(name, 0) if n == 64 else 0
            ax.annotate(name, xy[i], xytext=(4 * beside, 0 if beside else 5), textcoords="offset points",
                        ha={0: "center", 1: "left", -1: "right"}[beside], va="center" if beside else "bottom",
                        fontsize=5 if n == 64 else 7, linespacing=0.95)  # fmt: skip
        ax.set(aspect="equal", xlim=(-1.45, 1.45), ylim=(-1.45, 1.25), title=f"{n} electrodes")
        ax.axis("off")
    save(fig, "03_electrodes")
    return (
        "03_electrodes",
        "Electrode positions and montages",
        """
        Top view of the head, nose up. Grey: the 128 BioSemi electrodes. Blue: the nested subsets used for the electrode
        ablation, named by the nearest 10-10 position (and BioSemi name for 16 and 8). The circle lies 90 degrees
        from the top of the head. The subsets were chosen by position, before any decoding. Positions are
        the MNE biosemi128 template, not measured on the participants.""",
    )


# ---- group figures ----

REGIONS = {
    "Frontal": ["Fp1", "Fp2", "AF3", "AF4", "F3", "Fz", "F4"],
    "Central": ["FC1", "FC2", "C3", "Cz", "C4", "CP1", "CP2"],
    "Temporal": ["FT7", "T7", "TP7", "FT8", "T8", "TP8"],
    "Occipital": ["PO3", "POz", "PO4", "O1", "Oz", "O2"],
}
CHANNELS = EEG_CHANNELS + EXG_CHANNELS
T_CUE = np.arange(-128, 896) / 256  # seconds from the cue trigger


def rows(names):
    return [CHANNELS.index(SITES.get(n, n)) for n in names]


@cache
def summary():
    """Per-participant averages over trials. Axes: participant, condition, word, then channel and time or frequency."""
    table = pd.read_csv(DERIVED / "events.csv")
    subjects = sorted(table["subject"].unique())
    n = len(subjects)
    out = dict(psd=np.zeros((n, 3, 4, 134, 129)), evoked=np.zeros((n, 3, 4, 134, len(T_CUE))),
               heog=np.zeros((n, 3, 4, len(T_CUE))), veog=np.zeros((n, 3, 4, len(T_CUE))),
               emg=np.zeros((n, 3, 4, len(T_CUE))))  # fmt: skip
    high = signal.butter(4, MUSCLE[0], "highpass", fs=256, output="sos")
    for s, subject in enumerate(subjects):
        x, meta, info = load_trials("broad", None, [subject], (-1.0, 4.5), CHANNELS)
        table_s = table[table["subject"] == subject]
        assert (table_s["trial_id"].to_numpy() == meta["trial_id"].to_numpy()).all()
        cue = 256 + np.round((table_s["cue"] - table_s["onset"]).to_numpy() / 4).astype(int)
        index = cue[:, None] + np.round(T_CUE * 256).astype(int)
        before = (T_CUE >= -0.2) & (T_CUE < 0)
        action = (info["times"] >= 1.0) & (info["times"] < 3.5)

        def locked(y):  # (trials, times) from the cue
            return np.take_along_axis(y, index, 1)

        e3, e4, e5, e6 = (x[:, rows([f"EXG{i}"])[0]] for i in (3, 4, 5, 6))
        heog, veog = locked((e3 - e4) * HEOG_SIGN[subject]), locked((e6 - e5) * VEOG_SIGN[subject])
        mouth = signal.sosfiltfilt(high, x[:, rows(["EXG7", "EXG8"])], axis=-1) ** 2
        mouth = signal.convolve(mouth.mean(1), np.ones((1, 26)) / 26, mode="same")  # 0.1 s average
        mouth = np.log10(locked(np.maximum(mouth, 1e-3)))
        for c, condition in enumerate(CONDITIONS):
            for w in range(4):
                k = ((meta["condition"] == condition) & (meta["label"] == w)).to_numpy()
                freq, p = signal.welch(x[k][..., action], 256, nperseg=256)
                out["psd"][s, c, w] = np.log10(p).mean(0)
                y = np.take_along_axis(x[k], index[k][:, None], 2).mean(0)
                out["evoked"][s, c, w] = y - y[:, before].mean(1, keepdims=True)
                for name, y in (("heog", heog), ("veog", veog)):
                    y = y[k].mean(0)
                    out[name][s, c, w] = y - y[before].mean()
                out["emg"][s, c, w] = mouth[k].mean(0)
    return dict(out, freq=freq, subjects=subjects)


def band_db(psd, freq, band):
    """Mean log power over the band, in dB."""
    return 10 * psd[..., (freq >= band[0]) & (freq < band[1])].mean(-1)


def within_sem(y):
    """Standard error after removing each participant's own level (Cousineau, with Morey's correction). Axes: participant,
    word, ..."""
    n, k = y.shape[:2]
    return (y - y.mean(1, keepdims=True)).std(0, ddof=1) / np.sqrt(n) * np.sqrt(k / (k - 1))


def band_lines(ax, x, y, colors, styles, sem):
    for i, (color, style) in enumerate(zip(colors, styles)):
        ax.fill_between(x, y[i] - sem[i], y[i] + sem[i], color=color, alpha=0.18, lw=0)
        ax.plot(x, y[i], color=color, ls=style, lw=1.2)


def psd_conditions():
    d = summary()
    n = len(d["subjects"])
    psd = d["psd"].mean(2)
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 2.6), sharex=True)
    for ax, (region, names) in zip(axes, [*REGIONS.items(), ("Mouth (EXG7–8)", ["EXG7", "EXG8"])]):
        y = psd[:, :, rows(names)].mean(2)
        keep = (d["freq"] >= 1) & (d["freq"] <= 95) & ~((d["freq"] > 46) & (d["freq"] < 54))
        y, f = np.where(keep, y, np.nan), d["freq"]
        band_lines(ax, f, y.mean(0), CONDITION_COLOR.values(), "---", y.std(0, ddof=1) / np.sqrt(n))
        ax.set(title=region, xlabel="Frequency (Hz)", xscale="log", xticks=[2, 5, 10, 20, 50], xticklabels=[2, 5, 10, 20, 50],
               xlim=(1, 95), ylim=(-2.2, 3.6))  # fmt: skip
        ax.minorticks_off()
    axes[0].set_ylabel("log10 power density (µV²/Hz)")
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    handles = [plt.Line2D([], [], color=v, label=k) for k, v in CONDITION_COLOR.items()]
    fig.legend(handles=handles, loc="outside upper center", ncols=3)
    save(fig, "04_psd_conditions")
    return (
        "04_psd_conditions",
        "Power spectra by condition",
        f"""
        Mean over {n} participants of the log power spectrum in the action window (1.0–3.5 s after concentration onset);
        bands are the standard error between participants. The gap at 50 Hz is where mains was filtered out. Pronounced
        speech has more power below about 5 Hz and above about 20 Hz, most of all at the mouth. That is the pattern of
        face movement and muscle activity, not evidence of speech in the brain signal. The three conditions were recorded in separate runs in a fixed order, so
        time on task also differs between them.""",
    )


def topographies():
    d = summary()
    info = electrode_info()
    psd = d["psd"][:, :, :, :128].mean(2)
    fig, axes = plt.subplots(3, 5, figsize=(7.2, 4.9))
    for j, (name, band) in enumerate(BANDS.items()):
        power = band_db(psd, d["freq"], band).mean(0)
        maps = [power[1], power[1] - power[0], power[1] - power[2]]
        for i, values in enumerate(maps):
            ax = axes[i, j]
            limits = (values.min(), values.max()) if i == 0 else (-np.abs(values).max(), np.abs(values).max())
            image, _ = mne.viz.plot_topomap(values, info, axes=ax, show=False, contours=0, sensors=False, vlim=limits,
                                            cmap=BLUES if i == 0 else DIVERGING)  # fmt: skip
            bar = fig.colorbar(image, ax=ax, orientation="horizontal", shrink=0.75, pad=0.02, aspect=14)
            bar.ax.tick_params(labelsize=6, length=2)
            bar.locator = matplotlib.ticker.MaxNLocator(3)
            bar.outline.set_visible(False)
            if i == 0:
                ax.set_title(f"{name}\n{band[0]}–{band[1]} Hz", loc="center")
    for ax, label in zip(axes[:, 0], ("inner\n(dB, µV²/Hz)", "inner − pronounced\n(dB)", "inner − visualized\n(dB)")):
        ax.text(-0.25, 0.5, label, transform=ax.transAxes, rotation=90, ha="center", va="center")
    save(fig, "05_topographies")
    return (
        "05_topographies",
        "Band power over the scalp",
        f"""
        Mean over {len(d["subjects"])} participants, action window, earlobe reference. Top: power in inner speech, each band
        on its own scale. Middle and bottom: difference between conditions; blue means less power in inner speech, red more, and
        colour ranges differ between maps. Differences at the edge of the map in beta and low gamma are where face and
        neck muscles are recorded.""",
    )


def trial_structure():
    table = pd.read_csv(DERIVED / "events.csv")
    names = ["cue", "action", "relax", "rest"]
    delay = {c: (table[c] - table["onset"]).dropna() / SFREQ_RAW for c in names}
    at = {c: v.median() for c, v in delay.items()}
    same_run = table["onset"].diff().where((table["trial_in_run"] > 1) & (table["session"].diff() == 0)) / SFREQ_RAW
    fig, (ax, low) = plt.subplots(2, 1, figsize=(7.2, 4.4), height_ratios=[1, 1.25])
    parts = [
        ("white\ndot", 0, at["cue"], GRID),
        ("cue\ntriangle", at["cue"], at["action"], "#9dc8f7"),
        ("action\nsay, imagine or visualise the word", at["action"], at["relax"], "#cce3fd"),
        ("relax\nblue dot", at["relax"], at["rest"], GRID),
        ("rest, blank screen", at["rest"], 6.3, "#f6f6f6"),
    ]
    for text, start, stop, color in parts:
        ax.barh(0, stop - start - 0.02, left=start, height=0.7, color=color)
        ax.text((start + stop) / 2, 0, text.replace("\n", "\n", 1), ha="center", va="center", fontsize=6.5)
    codes = {"onset": "42", "cue": "31–34", "action": "44", "relax": "45", "rest": "46"}
    for c, code in codes.items():
        ax.annotate(f"{code}\n{at.get(c, 0):.2f} s", (at.get(c, 0), 0.36), xytext=(0, 12), textcoords="offset points", ha="center",
                    fontsize=7, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))  # fmt: skip
    windows = {"precue": (-1, 0.5), "cue": (0.5, 1.0), "action": (1, 3.5), "late_action": (1.5, 3.5)}
    for i, (name, (start, stop)) in enumerate(windows.items()):
        ax.plot([start, stop], [-0.62 - 0.2 * i] * 2, color=INK, lw=2, solid_capstyle="butt")
        ax.text(stop + 0.06, -0.62 - 0.2 * i, f"window {name}", va="center", fontsize=6.5, color=MUTED)
    ax.set(ylim=(-1.4, 1.0), xlim=(-1.05, 6.3), yticks=[], xlabel="Seconds from trigger 42", title="a  One trial")
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    one = table[(table["subject"] == 1) & (table["session"] == 1)]
    for run, rows_ in one.groupby("run"):
        condition = rows_["condition"].iloc[0]
        low.scatter(rows_["onset"] / SFREQ_RAW / 60, rows_["label"], s=5, color=CONDITION_COLOR[condition], lw=0)
        middle = rows_["onset"].mean() / SFREQ_RAW / 60
        low.text(middle, 3.55, f"run {run}\n{condition}", ha="center", va="bottom", fontsize=7)
    low.set(yticks=range(4), yticklabels=[f"{31 + i} {w} ({ENGLISH[w]})" for i, w in enumerate(WORDS)], ylim=(-0.4, 4.6),
            xlabel="Minutes from the start of the recording", title="b  One session (sub-01, session 1), one mark per trial")  # fmt: skip
    save(fig, "06_trial_structure")
    spread = "; ".join(f"{c} {v.min():.3f}–{v.max():.3f} s" for c, v in delay.items())
    return (
        "06_trial_structure",
        "Trial and session structure",
        f"""
        (a) Trial timeline from the recorded triggers: medians over {len(table)} trials; range: {spread}. The next trial starts
        {same_run.min():.2f} s or more after the previous one. Black bars are the analysis windows of the plan, which used the
        nominal times 0.5, 1.0 and 3.5 s, so window action still includes the end of the triangle. (b) Order of words
        and conditions in one session. Conditions are blocked by run; words are mixed within each run.""",
    )


def class_evoked():
    d = summary()
    n = len(d["subjects"])
    inner = d["evoked"][:, 1]
    panels = {
        "Fz": ["Fz"],
        "Cz": ["Cz"],
        "Left temporal (FC5, T7, CP5)": ["FC5", "T7", "CP5"],
        "Occipital": REGIONS["Occipital"],
    }
    keep = T_CUE < 2.9
    smooth = signal.butter(4, 20, fs=256, output="sos")
    fig, axes = plt.subplots(4, 1, figsize=(7.2, 6.8), sharex=True)
    for ax, (name, sites) in zip(axes, panels.items()):
        y = signal.sosfiltfilt(smooth, inner[:, :, rows(sites)].mean(2), axis=-1)[..., keep]
        mark_cue(ax, label=ax is axes[0])
        band_lines(ax, T_CUE[keep], y.mean(0), WORD_COLOR.values(), WORD_STYLE.values(), within_sem(y))
        ax.axhline(0, color="#bdbdbd", lw=0.6)
        ax.set(title=name, ylabel="µV", xlim=(-0.5, 2.9))
        if ax is axes[0]:
            ax.set_ylim(top=11)  # room for the label of the shaded area
    axes[-1].set_xlabel("Seconds from the cue trigger")
    handles = [plt.Line2D([], [], color=WORD_COLOR[w], ls=WORD_STYLE[w], label=f"{w} ({ENGLISH[w]})") for w in WORDS]
    fig.legend(handles=handles, loc="outside upper center", ncols=4)
    save(fig, "07_class_evoked")
    return (
        "07_class_evoked",
        "Evoked response per word, inner speech",
        f"""
        Mean over {n} participants, inner-speech runs, time 0 = cue trigger, baseline −0.2 to 0 s, 20 Hz low-pass for display,
        earlobe reference, no trials dropped. Grey: triangle on screen. Bands: within-participant standard error. The
        word is shown by a triangle that points in its direction, so any difference between words can come from the
        picture, from eye movement or from planning. It cannot be read as speech-specific.""",
    )


def class_bandpower():
    d = summary()
    n = len(d["subjects"])
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 3), sharey=True)
    for ax, (region, sites) in zip(axes, REGIONS.items()):
        for j, band in enumerate(BANDS.values()):
            p = band_db(d["psd"][:, 1][:, :, rows(sites)], d["freq"], band).mean(-1)
            y = p - p.mean(1, keepdims=True)
            half = stats.t.ppf(0.975, n - 1) * within_sem(p)
            for w, word in enumerate(WORDS):
                x = j + (w - 1.5) * 0.19
                ax.errorbar(x, y[:, w].mean(), half[w], color=WORD_COLOR[word], marker=WORD_MARKER[word], ms=4, lw=1)
        ax.axhline(0, color="#bdbdbd", lw=0.6)
        ax.set(title=region, xticks=range(5))
        ax.set_xticklabels([f"{b}\n{lo}–{hi}" for b, (lo, hi) in BANDS.items()], fontsize=6, rotation=45)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Power relative to the participant's\nmean over words (dB)")
    handles = [
        plt.Line2D([], [], color=WORD_COLOR[w], marker=WORD_MARKER[w], ms=4, label=f"{w} ({ENGLISH[w]})") for w in WORDS
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=4)
    save(fig, "08_class_bandpower")
    return (
        "08_class_bandpower",
        "Band power per word, inner speech",
        f"""
        Action window (1.0–3.5 s), mean over {n} participants with 95 % within-participant intervals, not corrected for the 80
        comparisons shown. Bands in Hz. Differences between words are a fraction of a decibel. The figure is descriptive:
        it does not test decoding, and a difference would not be speech-specific, because the cue and eye movements also
        differ between words.""",
    )


def eye_movements():
    d = summary()
    n = len(d["subjects"])
    pairs = [("heog", "Horizontal: right − left temple", ("derecha", "izquierda")),
             ("veog", "Vertical: above − below the eye", ("arriba", "abajo"))]  # fmt: skip
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True, sharey="row")
    keep = T_CUE < 2.9
    smooth = signal.butter(4, 20, fs=256, output="sos")
    numbers = []
    for i, (key, title, words) in enumerate(pairs):
        pair = [WORDS.index(w) for w in words]
        for c, condition in enumerate(CONDITIONS):
            ax, y = axes[i, c], signal.sosfiltfilt(smooth, d[key][:, c][:, pair], axis=-1)[..., keep]
            mark_cue(ax, label=i == c == 0)
            band_lines(
                ax,
                T_CUE[keep],
                y.mean(0),
                [WORD_COLOR[w] for w in words],
                [WORD_STYLE[w] for w in words],
                within_sem(y),
            )
            ax.axhline(0, color="#bdbdbd", lw=0.6)
            ax.set(title=condition if i == 0 else "", xlim=(-0.5, 2.9))
            if i == 1:
                ax.set_xlabel("Seconds from the cue")
            for label, start, stop in (("cue", 0.2, 0.55), ("action", 0.55, 2.9)):
                inside = (T_CUE[keep] >= start) & (T_CUE[keep] < stop)
                gap = (y[:, 0] - y[:, 1])[:, inside].mean(1)
                numbers.append((key, condition, label, gap.mean(), gap.std(ddof=1) / np.sqrt(n), int((gap > 0).sum())))
        axes[i, 0].set_ylabel(title.replace(": ", "\n") + " (µV)")
    handles = [plt.Line2D([], [], color=WORD_COLOR[w], ls=WORD_STYLE[w], label=f"{w} ({ENGLISH[w]})") for w in WORDS]
    fig.legend(handles=handles, loc="outside upper center", ncols=4)
    save(fig, "09_eye_movements")
    text = "; ".join(f"{c}, {w}: {m:+.1f} ± {e:.1f} µV ({k} of {n} participants positive)"
                     for key, c, w, m, e, k in numbers if key == "heog")  # fmt: skip
    vertical = "; ".join(
        f"{c}, {w}: {m:+.1f} ± {e:.1f} µV ({k} of {n})" for key, c, w, m, e, k in numbers if key == "veog"
    )
    return (
        "09_eye_movements",
        "Eye movement and cue direction",
        f"""
        Mean over {n} participants, baseline −0.2 to 0 s, 20 Hz low-pass, no trials dropped; bands: within-participant standard error. Positive is
        gaze to the right (top) or up, or a blink (bottom). The eye electrodes are not wired alike in every
        participant, so their sign was corrected without using word labels (documentation/dataset.md). Difference right − left cue in the horizontal channel,
        mean ± standard error (cue: 0.2–0.55 s after the cue; action: 0.55–2.9 s): {text}. Difference up − down cue in the
        vertical channel: {vertical}. A difference means that gaze carries information about the word, which a decoder
        could use without any speech signal. The 0.5 Hz high-pass filter makes a held gaze position decay, so sustained
        gaze is under-estimated.""",
    )


def muscle_activity():
    d = summary()
    n = len(d["subjects"])
    info = electrode_info()
    emg = d["emg"] * 10
    fig = plt.figure(figsize=(7.2, 4.8))
    grid = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(grid[0, :2])
    keep = (T_CUE > -0.45) & (T_CUE < 3.4)
    y = emg.mean(2)[..., keep]
    mark_cue(ax)
    band_lines(ax, T_CUE[keep], y.mean(0), CONDITION_COLOR.values(), "---", y.std(0, ddof=1) / np.sqrt(n))
    ax.set(
        title="a  Mouth muscle power, 20–100 Hz", xlabel="Seconds from the cue", ylabel="dB (µV²)", xlim=(-0.45, 3.4)
    )
    for c, condition in enumerate(CONDITIONS):
        ax.plot([], [], color=CONDITION_COLOR[condition], label=condition)
    ax.legend(fontsize=7, loc="lower right", ncols=3)
    ax.set_ylim(y.mean(0).min() - 5)

    power = band_db(d["psd"][:, :, :, :128].mean(2), d["freq"], (60, 95))
    ax = fig.add_subplot(grid[0, 2])
    gap = (power[:, 0] - power[:, 1]).mean(0)
    image, _ = mne.viz.plot_topomap(gap, info, axes=ax, show=False, contours=0, sensors=False, cmap=DIVERGING,
                                    vlim=(-np.abs(gap).max(), np.abs(gap).max()))  # fmt: skip
    fig.colorbar(image, ax=ax, shrink=0.7, label="dB").outline.set_visible(False)
    ax.set_title("b  60–95 Hz,\npronounced − inner")

    action = (T_CUE >= 0.55) & (T_CUE < 2.9)
    before = (T_CUE >= -0.45) & (T_CUE < 0)
    change = emg[..., action].mean(-1) - emg[..., before].mean((2, 3))[:, :, None]
    for c, condition in enumerate(CONDITIONS):
        ax = fig.add_subplot(grid[1, c])
        for w, word in enumerate(WORDS):
            v = change[:, c, w]
            ax.scatter(np.full(n, w) + np.linspace(-0.15, 0.15, n), v, s=8, color="#bdbdbd", lw=0)
            ax.plot(w, v.mean(), color=WORD_COLOR[word], marker=WORD_MARKER[word], ms=7)
        ax.axhline(0, color="#bdbdbd", lw=0.6)
        ax.set(title=f"{'cde'[c]}  {condition}", xticks=range(4), xlim=(-0.5, 3.5))
        ax.set_xticklabels([ENGLISH[w] for w in WORDS])
        ax.grid(axis="x", visible=False)
        if c == 0:
            ax.set_ylabel("Mouth muscle power, action\nminus pre-cue (dB)")
    save(fig, "10_muscle_activity")
    means = "; ".join(f"{k} {change[:, c].mean():+.1f} dB" for c, k in enumerate(CONDITIONS))
    raised = int((change[:, 1].mean(1) > 0).sum())
    return (
        "10_muscle_activity",
        "Muscle activity in pronounced and silent conditions",
        f"""
        (a) Power at the mouth electrodes EXG7 and EXG8, mean over {n} participants and standard error. (b) Scalp map of the
        difference in 60–95 Hz power in the action window. (c–e) Change from the 0.45 s before the cue to the action
        period per word; grey: participants, coloured: mean; the vertical scales differ. Mean change over words: {means}. In inner speech the change is
        positive in {raised} of {n} participants. Low mouth activity in inner speech does not exclude small movements of the
        tongue or throat, which were not recorded.""",
    )


FIGURES = [raw_multichannel, filtering, electrodes, psd_conditions, topographies, trial_structure, class_evoked,
           class_bandpower, eye_movements, muscle_activity]  # fmt: skip


def main():
    wanted = sys.argv[1:]
    drawn = []
    for figure in FIGURES:
        if not wanted or figure.__name__ in wanted:
            drawn.append(figure())
            print(drawn[-1][0], flush=True)
    if not wanted:
        head = ("# Signal figures\n\nResearch prototype. Not a medical device. Data: OpenNeuro ds003626 v2.1.2. Written by "
                "`uv run python -m src.evaluation.signal_figures`; each figure also exists as SVG.\n")  # fmt: skip
        body = [f"\n## {title}\n\n![{title}]({name}.png)\n\n{' '.join(text.split())}\n" for name, title, text in drawn]
        (OUT / "CAPTIONS.md").write_text(head + "".join(body))


if __name__ == "__main__":
    main()
