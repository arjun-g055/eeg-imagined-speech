"""Figures of phase 3 from results/phase3. ``uv run python -m src.evaluation.phase3_figures``"""

import matplotlib.pyplot as plt
import pandas as pd

from src.evaluation.phase3_test import OUT, ROOT

BLUE, ORANGE, INK, GREY, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID, "figure.dpi": 200})  # fmt: skip


def approach():
    sets = [("movement_people.csv", ["standard", "standard_same_pair", "approach", "csp_all_pairs"], "Imagined movement (known signal)", "9 people, trained on day 1, tested on day 2"),
            ("coretto_people.csv", ["standard", "approach"], "Imagined words (untouched data)", "15 people, 6 electrodes, one day")]  # fmt: skip
    names = {"standard": "Simple\ndecoder", "standard_same_pair": "Simple,\nselected pair", "approach": "Our\napproach", "csp_all_pairs": "CSP decoder,\nnot planned"}
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6), sharey=True, gridspec_kw={"width_ratios": [4, 2]})
    for ax, (file, columns, title, note) in zip(axes, sets):
        t = pd.read_csv(OUT / file)
        if "csp_all_pairs" in columns:  # from the audit
            t["csp_all_pairs"] = pd.read_csv(ROOT / "verification/phase3/movement_audit.csv").csp_all_pairs
        t = 100 * t[columns]
        x = range(len(columns))
        for row in t.to_numpy():
            ax.plot(x, row, color="#c4c4c4", lw=1, zorder=1)
        for i, c in enumerate(columns):
            colour = BLUE if c == "approach" else ORANGE
            ax.scatter([i] * len(t), t[c], s=34, color=colour, edgecolor="white", lw=1, zorder=2)
            ax.plot([i - 0.17, i + 0.17], [t[c].mean()] * 2, color=INK, lw=2.5, zorder=3)
            ax.text(i + 0.2, t[c].mean(), f"{t[c].mean():.1f}", va="center", weight="bold", zorder=4,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1, "alpha": 0.85})  # fmt: skip
        ax.axhline(50, color=GREY, lw=1, ls="--", zorder=0)
        ax.text(-0.42, 47.8, "chance", color=GREY, fontsize=8)
        ax.set(xlim=(-0.45, len(columns) - 0.45), ylim=(35, 100))
        ax.set_xticks(list(x), [names[c] for c in columns])
        ax.set_title(f"{title}\n", loc="left", fontsize=11, weight="bold")
        ax.text(0, 1.02, note, transform=ax.transAxes, color=GREY, fontsize=9)
        ax.tick_params(length=0)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Balanced accuracy, two classes (%)")
    fig.text(0.01, 0.005, "Each dot is one person. Black line: mean. Simple decoder and CSP: mean of all pairs. Research prototype. Not a medical device.", color=GREY, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(ROOT / "figures/phase3/approach.png")


def leak():
    t = pd.read_csv(OUT / "pretrained.csv").query("condition == 'bcic'").set_index(["model", "split"])
    order = {"band_power": "Band power, LDA", "cbramod": "CBraMod (pretrained)", "labram": "LaBraM (pretrained)", "reve": "REVE (pretrained)"}
    fig, ax = plt.subplots(figsize=(7.6, 3.5))
    for y, (m, _) in enumerate(reversed(order.items())):
        a, b = t.loc[(m, "clean")], t.loc[(m, "official")]
        ax.plot([100 * a["mean"], 100 * b["mean"]], [y, y], color="#c4c4c4", lw=2, zorder=1)
        for r, colour, label, dy in ((a, BLUE, "Repeats of a cue stay together", -0.12), (b, ORANGE, "Official split: repeats on both sides", 0.12)):
            ax.plot([100 * r.ci_low, 100 * r.ci_high], [y + dy] * 2, color=colour, lw=1.2, alpha=0.6, zorder=1)
            ax.scatter(100 * r["mean"], y + dy, s=60, color=colour, edgecolor="white", lw=1, zorder=3, label=label if y == 0 else None)
            ax.text(100 * r["mean"], y + dy + (0.17 if dy > 0 else -0.17), f"{100 * r['mean']:.1f}", ha="center", va="bottom" if dy > 0 else "top", fontsize=9)
    ax.axvline(20, color=GREY, lw=1, ls="--", zorder=0)
    ax.text(19.85, 3.62, "chance", color=GREY, fontsize=8, ha="right")
    ax.set_yticks(range(4), reversed(order.values()))
    ax.set(xlim=(17, 38), ylim=(-0.6, 3.8), xlabel="Balanced accuracy, five phrases (%)")
    ax.set_xticks(range(20, 37, 4))
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.2), ncols=2, frameon=False, fontsize=9, handletextpad=0.2)
    fig.text(0.01, 0.01, "15 people. Thin lines: 95 % interval of the mean.", color=GREY, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(ROOT / "figures/phase3/leak.png")


if __name__ == "__main__":
    approach()
    leak()
