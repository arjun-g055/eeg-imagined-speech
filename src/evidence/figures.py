"""Evidence figures, drawn only from the files in results/phase2/evidence/.

    uv run python -m src.evidence.figures            # PNG, 200 dpi, in figures/phase2/evidence/
"""

import numpy as np
import pandas as pd

from src.evaluation.signal_figures import INK, MUTED, plt
from src.evidence.run import OUT, REPEATS, ROOT

FIG = ROOT / "figures/phase2/evidence"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # validated: first three slots of the dataviz palette
TITLE = {"ds_inner": "ds_inner: 1 s windows in one trial", "bcic": "bcic: up to 4 real repetitions",
         "agu_trad": "agu_trad*: up to 3 real repetitions", "agu_game": "agu_game*: 1 s windows in one trial"}  # fmt: skip
NOTE = ("Default decoder, two words. Research prototype. Not a medical device.\n"
        "Accuracy is near chance, so these data cannot show whether the method helps when a real signal exists.")
CAVEAT = "* All people got the same word order, so the trial position gives the word: not evidence for silent speech."


def panels(conditions, height=2.7, width=2.6, **kw):
    fig, axes = plt.subplots(1, len(conditions), figsize=(max(width * len(conditions), 5), height), squeeze=False, **kw)
    for ax, c in zip(axes[0], conditions):
        ax.set_title(TITLE.get(c, c), fontsize=8)
    return fig, axes[0]


def save(fig, name, text=NOTE, caveat=True):
    fig.supxlabel(text + ("\n" + CAVEAT if caveat else ""), fontsize=6.5, color=MUTED, x=0.01, ha="left")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


def chance(ax):
    ax.axhline(50, color=INK, lw=0.8, ls=(0, (4, 3)), zorder=1, label="chance 50 %")


def reliability(conditions):
    fig, axes = panels(conditions, 2.9, sharey=True)
    cal = pd.read_csv(OUT / "calibration.csv").query("config == 'default'").set_index(["condition", "stage"])
    for ax, c in zip(axes, conditions):
        o = pd.read_csv(OUT / f"observations__{c}__default.csv.gz")
        ax.plot([50, 100], [50, 100], color=INK, lw=0.8, ls=(0, (4, 3)))
        for column, color, marker, stage in (("p_raw", ORANGE, "s", "raw"), ("p_calibrated", BLUE, "o", "calibrated")):
            conf = np.maximum(o[column], 1 - o[column])
            ok = (o[column] > 0.5) == o.y
            g = pd.DataFrame({"conf": conf * 100, "ok": ok * 100}).groupby(np.minimum((conf - 0.5) * 20 // 1, 9)).agg(["mean", "size"])
            g = g[g[("conf", "size")] >= 20]
            ece = cal.loc[(c, f"one observation, {stage}"), "ece"] * 100
            ax.plot(g[("conf", "mean")], g[("ok", "mean")], color=color, marker=marker, ms=4.5, mec="white", mew=0.6,
                    label=f"{stage}: ECE {ece:.1f} %")  # fmt: skip
        ax.legend(loc="upper left", fontsize=6.5)
        ax.set(xlabel="Decoder confidence (%)", xlim=(49, 101), ylim=(20, 102))
    axes[0].set_ylabel("Correct (%)")
    save(fig, "reliability", "One observation. Bins with fewer than 20 observations are left out. Dashed: perfect calibration. " + NOTE)


def _curve(c, condition, kind):
    d = c[(c.condition == condition) & c.arm.str.fullmatch(kind + r"_\d+")]
    return d[d.score.notna()]


def accuracy_latency(conditions):
    curves = pd.read_csv(OUT / "curves.csv")
    fig, axes = panels(conditions, sharey=True)
    for ax, c in zip(axes, conditions):
        chance(ax)
        for kind, color, marker, label in (("count", ORANGE, "s", "fixed count"), ("speed", BLUE, "o", "adaptive, forced")):
            d = _curve(curves, c, kind).sort_values("latency_protocol_s")
            ax.fill_between(d.latency_protocol_s, d.score_low * 100, d.score_high * 100, color=color, alpha=0.13, lw=0)
            ax.plot(d.latency_protocol_s, d.score * 100, color=color, marker=marker, ms=4, mec="white", mew=0.6, label=label)
        ax.set(xlabel="Protocol time per decision (s)", ylim=(35, 75))
    axes[0].set_ylabel("Balanced accuracy (%)")
    axes[0].legend(loc="upper left", fontsize=6.5)
    save(fig, "accuracy_latency", "Mean and 95 % interval over people. Time includes cue, cross marks and rests. " + NOTE)


def accuracy_coverage(conditions):
    curves = pd.read_csv(OUT / "curves.csv")
    fig, axes = panels(conditions, sharey=True)
    for ax, c in zip(axes, conditions):
        chance(ax)
        d = _curve(curves, c, "coverage").sort_values("coverage")
        ax.fill_between(d.coverage * 100, d.score_low * 100, d.score_high * 100, color=BLUE, alpha=0.13, lw=0)
        ax.plot(d.coverage * 100, d.score * 100, color=BLUE, marker="o", ms=4, mec="white", mew=0.6, label="adaptive")
        ax.set(xlabel="Trials with a decision (%)", xlim=(0, 102), ylim=(30, 80))
    axes[0].set_ylabel("Balanced accuracy of decisions (%)")
    axes[0].legend(loc="lower right", fontsize=6.5)
    save(fig, "accuracy_coverage", "Adaptive with abstention. Mean and 95 % interval over people. " + NOTE)


def throughput(conditions):
    s = pd.read_csv(OUT / "summary.csv")
    arms = {"single": "one", "fixed_count": "fixed", "majority": "majority", "adaptive": "adaptive", "adaptive_abstain": "adaptive,\nabstain",
            "personalised_adaptive": "personal,\nadaptive"}
    fig, axes = panels(conditions, 3.1, sharey=True)
    for ax, c in zip(axes, conditions):
        d = s[s.condition == c].set_index("arm").loc[list(arms)]
        x = np.arange(len(arms))
        for i, (m, color, label) in enumerate((("correct", BLUE, "correct"), ("wrong", ORANGE, "wrong"))):
            v = d[f"{m}_per_min_protocol"]
            err = np.abs(d[[f"{m}_per_min_protocol_low", f"{m}_per_min_protocol_high"]].T.to_numpy() - v.to_numpy())
            ax.bar(x + (i - 0.5) * 0.4, v, 0.36, color=color, label=label)
            ax.errorbar(x + (i - 0.5) * 0.4, v, err, fmt="none", ecolor=INK, elinewidth=0.7)
        ax.set_xticks(x, arms.values(), rotation=90, fontsize=6.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Outputs per minute of protocol")
    axes[0].legend(loc="upper left", fontsize=6.5, ncols=2)
    axes[0].set_ylim(0, axes[0].get_ylim()[1] * 1.12)
    save(fig, "throughput", "Mean and 95 % interval over people. At chance, correct and wrong outputs are equal. Personal: words, band and electrodes from selected.json. " + NOTE)


def matched(conditions):
    t = pd.read_csv(OUT / "per_subject.csv")
    fig, axes = panels(conditions, 2.9, sharey=True)
    for ax, c in zip(axes, conditions):
        w = t[t.condition == c].pivot(index="subject", columns="arm", values="score") * 100
        chance(ax)
        for _, r in w.iterrows():
            ax.plot([0, 1], [r.fixed_matched, r.adaptive_matched], color="#b0b0b0", lw=0.7, zorder=2)
        for x, arm, color, marker in ((0, "fixed_matched", ORANGE, "s"), (1, "adaptive_matched", BLUE, "o")):
            ax.plot(np.full(len(w), x), w[arm], marker, color=color, ms=4.5, mec="white", mew=0.6, zorder=3)
            ax.plot([x - 0.17, x + 0.17], [w[arm].mean()] * 2, color=INK, lw=1.8, zorder=4)
        n = t[(t.condition == c) & (t.arm == "adaptive_matched")].mean_count.mean()
        gain = (w.adaptive_matched - w.fixed_matched).mean()
        ax.set_xticks([0, 1], ["fixed count", "adaptive"])
        ax.set(xlim=(-0.4, 1.4), xlabel=f"{n:.1f} observations; mean gain {gain:+.1f} points")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Balanced accuracy (%)")
    save(fig, "matched_comparison", "One line for each person, same mean number of observations. Black: mean. Dashed: chance 50 %. " + NOTE)


def paths(conditions):
    """The first two correct and first two wrong adaptive decisions of participant 1 in each condition (no selection)."""
    fig, axes = panels(conditions, sharey=True)
    for ax, c in zip(axes, conditions):
        d = pd.read_csv(OUT / f"decisions__{c}__default.csv.gz").query("arm == 'adaptive' and subject == 1")
        o = pd.read_csv(OUT / f"observations__{c}__default.csv.gz").query("subject == 1")
        for ok, color, ls in ((True, BLUE, "-"), (False, ORANGE, (0, (4, 1.5)))):
            for i, r in enumerate(d[(d.y == d.decision) == ok].head(2).itertuples()):
                e = o[(o.fold == r.fold) & (o.sequence == r.sequence)].sort_values("count")
                p = np.where(r.y == 1, e.posterior, 1 - e.posterior) * 100
                ax.plot(range(r.count + 1), np.r_[50, p[: r.count]], color=color, ls=ls, label=("correct" if ok else "wrong") if not i else None)
                ax.plot(r.count, p[r.count - 1], "o" if ok else "X", color=color, ms=6, mec="white", mew=0.6, zorder=3)
        chance(ax)
        ax.set(xlabel="Observations", xticks=range(o["count"].max() + 1))
    axes[0].set_ylabel("Posterior of the true word (%)")
    axes[-1].legend(loc="upper left", fontsize=6.5)
    save(fig, "evidence_paths", "Person 1: first 2 correct and first 2 wrong decisions of the adaptive rule. A flat path: calibration found no signal. " + NOTE)


def simulated():
    s, cal = pd.read_csv(OUT / "simulated_summary.csv"), pd.read_csv(OUT / "simulated_calibration.csv")
    cases = ["independent, 4", "independent, 20", "correlated, 20", "no signal, 4"]
    fig, axes = plt.subplots(1, 4, figsize=(10.4, 2.9), sharey=True)
    for ax, case in zip(axes, cases):
        chance(ax)
        for kind, color, marker, label in (("count", ORANGE, "s", "fixed count"), ("speed", BLUE, "o", "adaptive, forced")):
            d = s[(s.case == case) & s.arm.str.fullmatch(kind + r"_\d+")].sort_values("mean_count")
            ax.fill_between(d.mean_count, d.score_low * 100, d.score_high * 100, color=color, alpha=0.13, lw=0)
            ax.plot(d.mean_count, d.score * 100, color=color, marker=marker, ms=4, mec="white", mew=0.6, label=label)
        e = cal[cal.case == case].set_index("stage").ece * 100
        ax.set_title("Simulation: " + case, fontsize=8)
        ax.set(xlabel=f"Mean observations\nECE at the end: plain sum {e['all observations, plain sum']:.1f} %, "
                      f"discounted {e['all observations, discounted']:.1f} %", ylim=(40, 100))  # fmt: skip
        ax.xaxis.label.set_size(7)
    axes[0].set_ylabel("Balanced accuracy (%)")
    axes[0].legend(loc="upper left", fontsize=6.5)
    save(fig, "simulated_known_truth", "Simulation, not EEG: the only support for the method itself. 30 simulated people, d' = 0.8 or 0, correlation 0 or 0.3.", caveat=False)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    done = [c for c in ("bcic", "agu_trad", "ds_inner", "agu_game") if (OUT / f"observations__{c}__default.csv.gz").exists()]
    for draw in (reliability, accuracy_latency, accuracy_coverage, throughput, matched, paths):
        draw(done)
    simulated()
    print("drawn for", done, "| real repetitions:", [c for c in done if c in REPEATS])


if __name__ == "__main__":
    main()
