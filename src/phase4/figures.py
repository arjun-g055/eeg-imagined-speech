"""Figures of phase 4 from results/phase4. ``uv run python -m src.phase4.figures``   Research prototype. Not a medical device."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.evaluation.metrics import bootstrap_ci
from src.evaluation.phase3_figures import BLUE, GREY, GRID, INK, ORANGE  # also sets the style
from src.phase4.data import ARROWS, COLOURS, ROOT
from src.phase4.finalists import FINAL
from src.phase4.harness import LOG, OUT, leaderboard

FIG = ROOT / "figures/phase4"
SETS = {"ds_inner": "4 Spanish words\n(arrow cue)", "bcic": "5 English\nphrases", "agu_trad": "4 words,\nrepeated*", "agu_game": "4 words,\ngame",
        "coretto": "6 Spanish\nwords", "araya_covert": "5 colour\nwords", "areeg": "5 Arabic\nwords"}  # fmt: skip


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def log(**where):
    t = pd.read_csv(LOG, keep_default_na=False, na_values=[""])
    t = t[t.error.isna()]
    for k, v in where.items():
        t = t[t[k] == v]
    return t


def search():
    b = leaderboard()
    b = b[b.sets == 6]
    luck = json.loads((OUT / "luck.json").read_text())
    groups = [("Classical decoders", b[b.family == "classical"]), ("Features, Riemannian", b[b.family == "neuro"]), ("Neural networks", b[b.family == "nets"]),
              ("Self-supervised", b[(b.family == "ssl") & ~b.params.str.contains('"random"')]), ("Same networks,\nrandom weights", b[(b.family == "ssl") & b.params.str.contains('"random"')]),
              ("No EEG: only trial\ntime or neighbours", b[b.name.isin(["time_only", "position_of_others"])])]  # fmt: skip
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    rng = np.random.default_rng(0)
    ax.axvspan(-1.96 * luck["sd_of_one"], luck["best_by_luck_95"], color="#f1f1f1", zorder=0)
    ax.text(luck["best_by_luck_95"], -0.75, "best of this search\nby luck (95 %)", ha="center", va="bottom", color=GREY, fontsize=8)
    ax.axvline(0, color=INK, lw=1)
    for i, (name, g) in enumerate(groups):
        ax.scatter(g["mean"], i + rng.uniform(-0.2, 0.2, len(g)), s=30, color=ORANGE if i == 5 else BLUE, edgecolor="white", lw=0.7, zorder=3)
    ax.set_yticks(range(len(groups)), [f"{n} ({len(g)})" for n, g in groups])
    ax.set_ylim(len(groups) - 0.5, -0.8)
    ax.set_xlabel("Mean score on the development people (0 = chance, 100 = perfect)")
    ax.tick_params(length=0)
    ax.set_title("All configurations with scores on all six data sets", loc="left", pad=28, weight="bold")
    save(fig, "search")


def final():
    t = pd.concat([log(people=p, family="final") for p in ("held_back", "sealed")])
    t = t[t.name == FINAL].groupby(["people", "condition", "subject"])[["score", "chance"]].mean().reset_index()
    order = [("held_back", c) for c in ("ds_inner", "bcic", "agu_trad", "agu_game", "coretto")] + [("sealed", c) for c in ("araya_covert", "areeg")]
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    rng = np.random.default_rng(0)
    for i, (p, c) in enumerate(order):
        g = t[(t.people == p) & (t.condition == c)]
        y, chance, low, high = 100 * g.score, 100 * g.chance.iloc[0], *(100 * np.array(bootstrap_ci(g.score)))
        ax.plot([i - 0.38, i + 0.38], [chance] * 2, color=INK, lw=1.2, ls=(0, (4, 3)))
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(g)), y, s=32, color=BLUE if p == "sealed" else ORANGE, edgecolor="white", lw=0.8, zorder=3)
        ax.plot([i + 0.27] * 2, [low, high], color=INK, lw=1.5)
        ax.scatter([i + 0.27], [y.mean()], s=36, color=INK, zorder=4)
        ax.text(i + 0.27, high + 0.6, f"{y.mean():.1f}", ha="center", va="bottom", weight="bold", fontsize=9)
    ax.axvline(4.5, color=GRID)
    ax.set_xticks(range(len(order)), [f"{SETS[c]}\n{t[(t.people == p) & (t.condition == c)].subject.nunique()} people" for p, c in order], fontsize=8)
    top = ax.get_ylim()[1]
    ax.text(0, top + 1, "Held-back people", weight="bold", color=INK, ha="center")
    ax.text(5.5, top + 1, "Sealed data, one test", weight="bold", color=INK, ha="center")
    ax.set_ylabel("Balanced accuracy (%)")
    ax.tick_params(length=0)
    ax.set_title("Final method on imagined speech. Dot: one person. Dashed line: chance.", loc="left", pad=26, weight="bold")
    fig.text(0.01, -0.06, "Black: mean and 95 % interval over people. * The time of a trial alone gives the word in part, so this set is not evidence.", color=GREY, fontsize=8)
    save(fig, "final")


def confusion():
    t = log(people="sealed", family="final", name=FINAL)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4))
    for ax, (c, words) in zip(axes, (("araya_covert", COLOURS), ("areeg", ARROWS))):
        M = []
        with np.load(OUT / f"predictions/{t.experiment.iloc[0]}.npz") as z:
            for k in [k for k in z.files if k.startswith(c + "|") and k.endswith("|y")]:
                M.append(confusion_matrix(z[k], z[k[:-1] + "P"].argmax(1), labels=range(5), normalize="true"))
        M = 100 * np.mean(M, 0)
        ax.imshow(M, cmap="Blues", vmin=0, vmax=60)
        for i, j in np.ndindex(5, 5):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", color="white" if M[i, j] > 35 else INK, weight="bold" if i == j else None)
        ax.set_xticks(range(5), words, rotation=35, ha="right")
        ax.set_yticks(range(5), words)
        ax.set_xlabel("Decoded word")
        ax.set_title(SETS[c].replace("\n", " "), loc="left", fontsize=10)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("Imagined word")
    fig.suptitle("Sealed data: share of each word (%), chance 20", x=0.02, ha="left", weight="bold")
    fig.tight_layout()
    save(fig, "confusion")


def curves():
    t = pd.read_csv(OUT / "curves/nets_multiscale.csv")
    n = t.condition.map({"ds_inner": 4, "agu_trad": 4, "agu_game": 4, "bcic": 5, "araya_covert": 5, "coretto": 6})
    t[["train", "val"]] = t[["train_loss", "val_loss"]].div(np.log(n), axis=0)
    t = t[t.epoch <= 15]
    g = t.groupby(["condition", "epoch"])[["train", "val"]].mean().groupby("epoch").mean()
    s = pd.read_csv(OUT / "curves/ssl_pretrain_mae_spec_h0.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    a.plot(g.index, g.train, color=ORANGE, lw=2)
    a.plot(g.index, g.val, color=BLUE, lw=2)
    a.axhline(1, color=INK, lw=1, ls=(0, (4, 3)))
    a.text(g.index[-1], g.train.iloc[-1], " training", color=INK, va="center")
    a.text(g.index[-1], g.val.iloc[-1], " new trials", color=INK, va="center")
    a.set_xticks(range(0, 16, 5))
    a.set_xlabel("Epoch")
    a.set_ylabel("Loss (1 = uniform guess)")
    a.set_title("Network on imagined words", loc="left", weight="bold")
    b.plot(s.step, s.loss, color=BLUE, lw=2)
    b.set_xlabel("Training step")
    b.set_ylabel("Reconstruction error (masked parts)")
    b.set_ylim(0)
    b.set_title("Self-supervised training, no labels", loc="left", weight="bold")
    for x in (a, b):
        x.tick_params(length=0)
        x.grid(axis="y", color=GRID)
        x.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "learning_curves")


def embedding():
    t = pd.read_csv(OUT / "embedding_ssl.csv").query("condition == 'ds_inner'")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.3))
    colours = [BLUE, ORANGE, INK, "#9a9a9a", "#5a3fc0"]
    for ax, column, title in zip(axes, ("subject", "label"), ("Colour = person", "Colour = imagined word")):
        for k, v in enumerate(sorted(t[column].unique())):
            g = t[t[column] == v]
            ax.scatter(g.x, g.y, s=9, color=colours[k], label=f"{'Person' if column == 'subject' else 'Word'} {v if column == 'subject' else k + 1}")
        ax.set_title(title, loc="left", weight="bold")
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=5, handletextpad=0.1, columnspacing=0.8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
    save(fig, "embedding")


def controls():
    c, f = log(people="sealed", family="final_control"), log(people="sealed", family="final", name=FINAL)
    aloud = c[c.name.str.startswith("final_aloud")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 4), gridspec_kw={"width_ratios": [1.3, 1]})
    tasks = {"araya_overt": "Spoken", "araya_minimallyovert": "Whispered", "araya_covert": "Imagined"}
    emg = pd.concat([aloud[aloud.name.str.endswith("@emg")], c[c.name == "final@emg"]])
    eeg = pd.concat([aloud[aloud.name == "final_aloud"], f[f.condition == "araya_covert"]])
    for t, colour, dx, name in ((eeg, BLUE, -0.15, "EEG"), (emg, ORANGE, 0.15, "Lip muscles")):
        for i, k in enumerate(tasks):
            y = 100 * t[t.condition == k].score
            a.scatter([i + dx] * len(y), y, s=30, color=colour, edgecolor="white", lw=0.8, zorder=3, label=name if i == 0 else None)
            a.plot([i + dx - 0.1, i + dx + 0.1], [y.mean()] * 2, color=INK, lw=2, zorder=4)
            a.text(i + dx + 0.12, y.mean(), f"{y.mean():.0f}", va="center", fontsize=9, weight="bold")
    a.set_xticks(range(3), tasks.values())
    a.set_xlim(-0.5, 2.6)
    a.set_title("Same people, same words, same method", loc="left", weight="bold")
    a.legend(frameon=False)
    early = c[c.name == "final_early"].assign(seconds=lambda t: t.params.map(lambda p: json.loads(p)["seconds"]))
    for k, colour, full, name in (("areeg", BLUE, 4.8, "Arabic words"), ("araya_covert", ORANGE, 6.25, "Colour words")):
        g = early[early.condition == k].groupby("seconds").score.mean()
        g.loc[full] = f[f.condition == k].score.mean()
        b.plot(g.index, 100 * g, color=colour, lw=2, marker="o", ms=6, mec="white")
        b.text(full + 0.1, 100 * g.iloc[-1], name, va="center", fontsize=9)
    b.set_xlim(0.5, 8.4)
    b.set_ylim(10, 40)
    b.set_xlabel("Seconds of EEG used")
    b.set_title("Imagined words, accuracy with time", loc="left", weight="bold")
    for x in (a, b):
        x.axhline(20, color=INK, lw=1.2, ls=(0, (4, 3)), zorder=1)
        x.set_ylabel("Balanced accuracy (%), chance 20")
        x.tick_params(length=0)
    fig.tight_layout()
    save(fig, "controls")


if __name__ == "__main__":
    for f in (search, curves, embedding, final, confusion, controls):
        try:
            f()
            print("made", f.__name__)
        except (IndexError, KeyError, FileNotFoundError) as e:
            print("not possible yet:", f.__name__, type(e).__name__)
