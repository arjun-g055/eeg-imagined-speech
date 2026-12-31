"""Figures of the phase 2 decoding results, drawn from results/phase2/decoding/ only.

    uv run python -m src.decoding.figures            # all; or name them: arms bands

Writes PNG (200 dpi) and CAPTIONS.md to figures/phase2/decoding/. A figure whose results do not exist yet is skipped and named.
"""

import json
import sys

import mne
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from src.decoding.core import CONDITIONS
from src.decoding.personalize import BAND_NAMES, KS, OUT, ROOT, interval
from src.evaluation.signal_figures import BLUES, DIVERGING, INK, MUTED, plt

FIGURES = ROOT / "figures/phase2/decoding"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#a3a3a3"  # palette slots 1 and 2, checked with the dataviz validator
TITLE = {"ds_inner": "ds003626, silent speech", "bcic": "nm000113, imagined speech", "agu_trad": "nm000174, traditional",
         "agu_game": "nm000174, game"}  # fmt: skip
ARM = {"fixed": "fixed", "conventional": "conven-\ntional", "peak": "peak", "stability": "stability", "cross_subject": "cross-\nsubject"}
LIMITS = ("Limits for all figures: each data set has a cue that carries the word, so no score shows silent speech by itself. In nm000113 the time "
          "order of the cues is unknown, so slow drift is not excluded (plan, amendment 2). In nm000174 all people had one word order "
          "(plan, amendment 1).\n\n")
Y = "Balanced accuracy (%)"
KEY = "Grey: participants. Blue: mean with 95 % bootstrap interval over participants. Dashed line: chance."


def table(name):
    return pd.read_csv(OUT / name)


def joined(kind):
    paths = sorted((OUT / "parts").glob(f"{kind}__*"))
    if not paths:
        raise FileNotFoundError(f"parts/{kind}")
    return pd.concat(map(pd.read_csv, paths))


def panels(present, width=8.4, height=2.6, **kw):
    names = [c for c in CONDITIONS if c in set(present)]
    fig, axes = plt.subplots(1, len(names), figsize=(width, height), sharey=True, squeeze=False, **kw)
    for ax, c in zip(axes[0], names):
        ax.set_title(TITLE[c], fontsize=8)
    axes[0, 0].set_ylabel(Y)
    return fig, list(zip(names, axes[0]))


def chance(ax, value=50):
    ax.axhline(value, color=INK, lw=0.8, ls="--", zorder=1)


def strip(ax, columns, labels, level=50):
    """``columns``: one array of participant scores (0..1) for each position."""
    for x, s in enumerate(columns):
        s = np.asarray(s) * 100
        ax.scatter(x - 0.2 + 0.12 * np.linspace(-1, 1, len(s)), s, s=9, color=GREY, lw=0, zorder=3)
        ax.plot([x + 0.14] * 2, interval(s), color=BLUE, lw=2, zorder=4)
        ax.scatter(x + 0.14, s.mean(), s=32, color=BLUE, edgecolor="white", lw=1, zorder=5)
    chance(ax, level)
    ax.set_xticks(range(len(labels)), labels, fontsize=6.5)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.grid(axis="x", visible=False)


def column(frame, key, value):
    return frame[frame[key] == value].sort_values("subject").score.to_numpy()


def arms():
    t = table("per_subject.csv")
    fig, axes = panels(t.condition)
    for c, ax in axes:
        strip(ax, [column(t[t.condition == c], "arm", a) for a in ARM], ARM.values())
    return fig, (f"The five arms, two-word decoding on held-out data. {KEY} `cross_subject` on nm000174 is not evidence for decoding: "
                 "all people there had one word order (plan, amendment 1).")  # fmt: skip


def participants():
    t = table("per_subject.csv")
    t = t[t.arm == "stability"]
    fig, axes = panels(t.condition)
    for c, ax in axes:
        g = t[t.condition == c].sort_values("subject")
        ax.vlines(g.subject, g.score * 100, g.inner_score * 100, color="#cfcfcf", lw=1.2, zorder=2)
        ax.scatter(g.subject, g.inner_score * 100, s=22, facecolor="white", edgecolor=ORANGE, lw=1.3, zorder=3, label="inner score of the choice")
        ax.scatter(g.subject, g.score * 100, s=24, color=BLUE, zorder=4, label="held-out score")
        chance(ax)
        ax.set_xlabel("participant")
        ax.set_xticks(range(1, len(g) + 1, 2))
    fig.legend(*axes[0][1].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    return fig, ("Arm `stability`, each participant. Open orange circles: inner cross-validation score of the chosen configuration. "
                 "Blue dots: its score on held-out data. The grey line is the optimism of the selection. Dashed line: chance, 50 %.")  # fmt: skip


def pairs():
    t = joined("grid")
    t = t[(t.band == "broad") & (t.electrodes.astype(str) == "all")].groupby(["condition", "pair", "subject"], sort=False)[["inner", "held_out"]].mean().reset_index()
    names = [c for c in CONDITIONS if c in set(t.condition)]
    fig, axes = plt.subplots(2, len(names), figsize=(7.4, 6.2), squeeze=False)
    limit = max(5, np.abs(t[["inner", "held_out"]].to_numpy() * 100 - 50).max())
    for j, c in enumerate(names):
        for i, (key, title) in enumerate((("inner", "inner score (training data)"), ("held_out", "held-out score"))):
            ax, g = axes[i, j], t[t.condition == c].pivot(index="subject", columns="pair", values=key) * 100
            im = ax.imshow(g, cmap=DIVERGING, norm=TwoSlopeNorm(50, 50 - limit, 50 + limit), aspect="auto", interpolation="none")
            ax.set_title(f"{c}\n{title}", fontsize=7.5)
            ax.set_yticks(range(0, len(g), 2), g.index[::2])
            ax.set_xticks(range(len(g.columns)), [p.replace("|", " / ") for p in g.columns] if i else [], rotation=90, fontsize=6)
            ax.grid(False)
        axes[0, 0].set_ylabel("participant")
        axes[1, 0].set_ylabel("participant")
    fig.colorbar(im, ax=axes, shrink=0.5, label=f"{Y}; grey = chance, 50 %")
    return fig, ("Each word pair in each participant: broad band, all electrodes. Top: mean inner score, from training data only. "
                 "Bottom: score on held-out data. Grey is chance (50 %).")  # fmt: skip


def scalp(values, names, xyz, ax, cmap, low, high):
    ok = np.isfinite(xyz).all(1)
    info = mne.create_info([n for n, k in zip(names, ok) if k], 128, "eeg")
    info.set_montage(mne.channels.make_dig_montage({n: p for n, p, k in zip(names, xyz, ok) if k}, coord_frame="head"))
    return mne.viz.plot_topomap(np.asarray(values)[ok], info, axes=ax, show=False, cmap=cmap, vlim=(low, high), contours=0, sensors="k,", extrapolate="head")[0]


def electrodes():
    p = joined("patterns")
    configs = [c for f in sorted((OUT / "parts").glob("configs__*.json")) for c in json.loads(f.read_text()) if c["arm"] == "stability"]
    names = [c for c in CONDITIONS if c in set(p.condition)]
    fig, axes = plt.subplots(2, len(names), figsize=(7.2, 4), squeeze=False)
    said = []
    for j, c in enumerate(names):
        g = p[p.condition == c]
        site = g.drop_duplicates("electrode")
        xyz = site[["x", "y", "z"]].to_numpy()
        mine = [f for f in configs if f["condition"] == c]
        few = [f for f in mine if len(f["channels"]) <= 16]
        share = [100 * np.mean([e in f["channels"] for f in few]) for e in site.electrode]
        im = scalp(share, site.electrode, xyz, axes[0, j], BLUES, 0, max(share))
        fig.colorbar(im, ax=axes[0, j], shrink=0.6, orientation="horizontal", label="% of choices")
        axes[0, j].set_title(TITLE[c].replace(", ", "\n"), fontsize=8)
        common = g.drop_duplicates("subject").pair.mode()[0]
        k = g[g.pair == common]
        mean = k.groupby("electrode").pattern.mean().reindex(site.electrode).to_numpy()
        limit = np.nanmax(np.abs(mean))
        im = scalp(mean, site.electrode, xyz, axes[1, j], DIVERGING, -limit, limit)
        fig.colorbar(im, ax=axes[1, j], shrink=0.6, orientation="horizontal", label="mean pattern")
        axes[1, j].set_title(common.replace("|", " / "), fontsize=7)
        said.append(f"{c}: {len(few)} of {len(mine)} choices used 4, 8 or 16 electrodes, {k.subject.nunique()} people in the pattern")
    return fig, ("Top: how often arm `stability` chose each electrode, in the outer folds that chose 4, 8 or 16 electrodes. "
                 "Bottom: activation pattern (Haufe et al.) of broad-band LDA on all electrodes, for the most common `fixed` pair: the within-word "
                 "correlation of each electrode with the decoder output, mean over people. Red: more power goes with the second word. "
                 + "; ".join(said) + ". These maps describe the decoder. They do not show the source of the signal.")  # fmt: skip


def lines(ax, frame, xs, key):
    """Mean with bootstrap interval over participants for the inner (orange, dashed) and held-out (blue) score."""
    for value, color, ls, marker, label in (("inner", ORANGE, "--", "s", "inner score"), ("held_out", BLUE, "-", "o", "held-out score")):
        g = frame.pivot(index="subject", columns=key, values=value)[xs] * 100
        ax.fill_between(range(len(xs)), *np.array([interval(g[x]) for x in xs]).T, color=color, alpha=0.15, lw=0)
        ax.plot(range(len(xs)), g.mean(), color=color, ls=ls, marker=marker, ms=4.5, label=label)
    chance(ax)
    ax.set_xticks(range(len(xs)), xs, fontsize=6.5)


def electrode_count():
    t = joined("grid")
    t["electrodes"] = t.electrodes.astype(str)
    t = t[t.band == "broad"].groupby(["condition", "subject", "electrodes"])[["inner", "held_out"]].mean().reset_index()
    fig, axes = panels(t.condition)
    for c, ax in axes:
        lines(ax, t[t.condition == c], [str(k) for k in KS[:4]], "electrodes")
        ax.set_xlabel("electrodes")
    fig.legend(*axes[0][1].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    return fig, "Electrode count, broad band, mean of all word pairs. Electrodes are ranked on training data. Bands: 95 % bootstrap interval. Dashed line: chance, 50 %."


def bands():
    t = joined("grid")
    t = t[t.electrodes.astype(str) == "all"].groupby(["condition", "subject", "band"])[["inner", "held_out"]].mean().reset_index()
    fig, axes = panels(t.condition)
    for c, ax in axes:
        g = t[t.condition == c]
        strip(ax, [g[g.band == b].held_out for b in BAND_NAMES], BAND_NAMES)
        ax.tick_params(axis="x", rotation=60)
    return fig, f"Frequency band, all electrodes, mean of all word pairs, held-out data. {KEY}"


def learning():
    t = joined("curve")
    t = t.groupby(["condition", "arm", "subject", "share"]).agg(score=("score", "mean"), cues=("cues_per_word", "mean")).reset_index()
    fig, axes = panels(t.condition)
    for c, ax in axes:
        for arm, color, ls, marker in (("fixed", ORANGE, "--", "s"), ("stability", BLUE, "-", "o")):
            g = t[(t.condition == c) & (t.arm == arm)]
            s, x = g.pivot(index="subject", columns="share", values="score") * 100, g.groupby("share").cues.mean()
            ax.fill_between(x, *np.array([interval(s[k]) for k in s]).T, color=color, alpha=0.15, lw=0)
            ax.plot(x, s.mean(), color=color, ls=ls, marker=marker, ms=4.5, label=arm)
        chance(ax)
        ax.set_xlabel("training cue groups per word")
    fig.legend(*axes[0][1].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    return fig, ("Learning curve on held-out data; 10 random draws of cue groups at each size below the largest. The choice of words, band and "
                 "electrodes used all training cue groups, so only the decoder sees less data. Dashed line: chance, 50 %.")  # fmt: skip


def confusion():
    names = [c for c in CONDITIONS if (OUT / f"predictions/{c}__decoder_lda_all.csv").exists()]
    if not names:
        raise FileNotFoundError("lda_all predictions")
    fig, axes = plt.subplots(1, len(names), figsize=(7.4, 2.7), squeeze=False)
    for c, ax in zip(names, axes[0]):
        t = pd.read_csv(OUT / f"predictions/{c}__decoder_lda_all.csv")
        words = t.pair[0].split("|")
        m = 100 * pd.crosstab(t.y_true, t.y_pred, normalize="index").reindex(index=range(len(words)), columns=range(len(words)), fill_value=0).to_numpy()
        ax.imshow(m, cmap=BLUES, vmin=0, vmax=50)
        for (i, j), v in np.ndenumerate(m):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if v > 30 else INK)
        ax.set_xticks(range(len(words)), words, rotation=60, ha="right", fontsize=6.5)
        ax.set_yticks(range(len(words)), words, fontsize=6.5)
        ax.set_title(f"{c}\nchance {100 / len(words):.0f} %", fontsize=8)
        ax.grid(False)
        ax.set_xlabel("predicted")
    axes[0, 0].set_ylabel("true word")
    return fig, "All words, band-power LDA (five bands, all electrodes), held-out trials of all participants. Each row adds to 100 %."


DECODER = {"logreg": "band power\nLR", "lda": "band power\nLDA", "fbcsp": "filter-bank\nCSP", "riemann": "Riemann\ntangent", "eegnet": "EEGNet",
           "eegtcnet": "EEG-\nTCNet"}  # fmt: skip


def decoders():
    t = table("decoders_per_subject.csv")
    names = [c for c in CONDITIONS if c in set(t.condition)]
    fig, axes = plt.subplots(2, len(names), figsize=(9.4, 4.8), sharey="row", squeeze=False)
    for j, c in enumerate(names):
        for i, task in enumerate(("pair", "all")):
            g = t[(t.condition == c) & (t.task == task)]
            have = [d for d in DECODER if d in set(g.decoder)]
            strip(axes[i, j], [column(g, "decoder", d) for d in have], [DECODER[d] for d in have], 100 * g.chance.iloc[0])
            axes[i, j].tick_params(axis="x", rotation=90)
            axes[i, j].set_title(f"{c}: " + ("fixed pair" if task == "pair" else f"all {round(1 / g.chance.iloc[0])} words"), fontsize=8)
    axes[0, 0].set_ylabel(Y)
    axes[1, 0].set_ylabel(Y)
    return fig, f"Six decoders on the same folds. {KEY} Networks: mean of three seeds. Chance is 50 % in the top row; it is 25 % or 20 % in the bottom row."


def ablation():
    t = table("per_subject.csv")
    fig, axes = panels(t.condition)
    label = {"stability": "full\nscore", "no_sd": "no\nSD", "no_cost": "no\ncost", "no_electrodes": "no\nelec.", "peak": "mean\nonly"}
    for c, ax in axes:
        strip(ax, [column(t[t.condition == c], "arm", a) for a in label], label.values())
    return fig, f"Ablation of the stability score: one term (SD, calibration cost, electrode count) removed at a time; `mean only` is arm `peak`. Held-out data. {KEY}"


CONTROL = {"control": "before\nword", "position": "trial\nposition", "eog": "eye\nchan.", "emg": "mouth\nEMG", "frontal": "fron-\ntal", "temporal": "tem-\nporal"}


def controls():
    t, real, d = table("controls_per_subject.csv"), table("per_subject.csv"), table("control_differences.csv")
    names = [c for c in CONDITIONS if c in set(t.condition)]
    fig, axes = plt.subplots(2, len(names), figsize=(9.6, 5), sharey="row", squeeze=False)
    for j, c in enumerate(names):
        g = t[(t.condition == c) & (t.arm == "stability")]
        have = [k for k in ("temporal", "frontal", "control", "position", "eog", "emg") if k in set(g.control)]
        strip(axes[0, j], [column(real[real.condition == c], "arm", "stability"), *[column(g, "control", k) for k in have]],
              ["main\nresult", *[CONTROL[k] for k in have]])  # fmt: skip
        axes[0, j].set_title(TITLE[c], fontsize=8)
        ax, k = axes[1, j], d[(d.condition == c) & (d.arm == "stability")].set_index("control").loc[have]
        ax.vlines(range(1, len(have) + 1), k.ci_low * 100, k.ci_high * 100, color=BLUE, lw=2)
        ax.scatter(range(1, len(have) + 1), k["mean"] * 100, s=32, color=BLUE, edgecolor="white", zorder=3)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(range(1, len(have) + 1), [CONTROL[h] for h in have], fontsize=6.5)
        ax.set_xlim(-0.6, len(have) + 0.6)
        ax.grid(axis="x", visible=False)
    axes[0, 0].set_ylabel(Y)
    axes[1, 0].set_ylabel("Main minus control\n(percentage points)")
    return fig, (f"Controls, arm `stability`; the full selection is repeated for each. Top: {KEY} Bottom: paired difference for each person, mean with "
                 "95 % bootstrap interval; the line is no difference. nm000113 has no signal before the speech. The trial-position control has one "
                 "word order for all people of nm000174, so all points are equal.")  # fmt: skip


def nulls():
    real, frames = table("summary.csv").set_index(["condition", "arm"]), []
    for kind in ("shuffled", "shift"):
        for p in sorted((OUT / "parts").glob(f"{kind}__*.csv")):
            t = pd.read_csv(p).rename(columns={"shift": "shuffle"})
            frames.append(t.groupby(["condition", "arm", "shuffle"]).score.mean().reset_index().assign(kind=kind))
    t = pd.concat(frames)
    fig, axes = panels(t.condition)
    for c, ax in axes:
        for x, arm in enumerate(("fixed", "peak", "stability")):
            for kind, dx, color, marker in (("shuffled", -0.17, GREY, "o"), ("shift", 0.17, ORANGE, "D")):
                s = t[(t.condition == c) & (t.arm == arm) & (t.kind == kind)].score * 100
                ax.scatter(x + dx + np.linspace(-0.1, 0.1, len(s)), s, s=8, color=color, marker=marker, lw=0, alpha=0.8, label=f"{'words shuffled' if kind == 'shuffled' else 'sequence shifted'}" if x == 0 else None)
            ax.plot([x - 0.35, x + 0.35], [real.loc[(c, arm), "mean"] * 100] * 2, color=BLUE, lw=2.4, label="real words" if x == 0 else None)
        chance(ax)
        ax.set_xticks(range(3), ["fixed", "peak", "stability"])
        ax.grid(axis="x", visible=False)
    handles = {l: h for _, ax in axes for h, l in zip(*ax.get_legend_handles_labels())}
    fig.legend(handles.values(), handles, loc="outside lower center", ncol=3)
    axes[0][1].set_ylabel("Group mean balanced accuracy (%)")
    return fig, ("Group means with the real words (blue line), with words shuffled between cue groups (100 grey dots) and with the word sequence moved in a "
                 "circle (20 orange diamonds, nm000174 only). All selection steps are repeated each time. Dashed line: chance, 50 %.")  # fmt: skip


def leak():
    t = table("bcic_leak_per_subject.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
    for ax, (d, g) in zip(axes, t.groupby("decoder")):
        level = 100 * g.chance.iloc[0]
        strip(ax, [column(g, "split", s) for s in ("whole_cues", "official", "random")], ["whole\ncues", "official\nsplit", "random\nepochs"], level)
        ax.set_title(f"{d}\nchance {level:.0f} %", fontsize=8)
    axes[0].set_ylabel(Y)
    return fig, f"nm000113 with one decoder and three splits. In the official and random splits, epochs of one cue can be in both training and test data. {KEY}"


def transfer():
    t = table("transfer.csv")
    fig, axes = plt.subplots(1, 2, figsize=(5, 2.6), sharey=True)
    for ax, (c, g) in zip(axes, t.groupby("condition")):
        strip(ax, [column(g, "arm", a) for a in ("conventional", "peak", "stability")], ["conven-\ntional", "peak", "stability"])
        ax.set_title(c.replace("->", " to "), fontsize=8)
    axes[0].set_ylabel(Y)
    return fig, f"Exploratory: choice and training on all of one nm000174 paradigm, test on all of the other. {KEY}"


FIGURE = [arms, participants, pairs, electrodes, electrode_count, bands, learning, confusion, decoders, ablation, controls, nulls, leak, transfer]


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    captions = []
    for make in FIGURE:
        if len(sys.argv) > 1 and make.__name__ not in sys.argv[1:]:
            continue
        try:
            fig, caption = make()
        except FileNotFoundError as missing:
            print("skipped", make.__name__, missing)
            continue
        fig.savefig(FIGURES / f"{make.__name__}.png", dpi=200)
        plt.close(fig)
        captions.append(f"**{make.__name__}.png** {caption}\n")
    if len(sys.argv) == 1:
        (FIGURES / "CAPTIONS.md").write_text("Research prototype. Not a medical device.\n\n" + LIMITS + "\n".join(captions))


if __name__ == "__main__":
    main()
