"""Decoding figures, drawn only from results/*.csv, results/predictions/ and experiments/*/history.csv.

uv run python -m src.evaluation.metrics && uv run python -m src.evaluation.ml_figures

Writes PNG (300 dpi), SVG and CAPTIONS.md to figures/ml/. A figure whose runs do not exist yet is skipped and named.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import CHANCE, LIMIT, MODELS, P, ROOT, SPLITS, WORDS
from src.evaluation.signal_figures import BLUES, INK, MUTED, plt
from src.preprocessing.loader import MONTAGES, SITES_8, load_trials

BLUE, ORANGE = "#257de0", "#f47230"  # slots 1 and 2 of the palette used in signal_figures
MODEL_NAME = {"dummy_most_frequent": "most\nfrequent", "dummy_stratified": "random\nguess", "bandpower_lr": "band power\n+ LR",
              "eegnet": "EEGNet", "eegtcnet": "EEG-\nTCNet"}  # fmt: skip
SPLIT_NAME = {"within": "Same person, held-out session", "loso": "Held-out person"}
Y_LABEL = "Balanced accuracy (%)"
TASK = "Cued word/direction, classified while the participant was asked to say the word silently"


class Missing(Exception):
    """A run this figure needs has not been made."""


class Results:
    def __init__(self, root):
        self.root = Path(root)
        self.tables = {n: pd.read_csv(self.root / f"results/{n}.csv") for n in
                       ("per_subject", "summary", "confusion", "reliability")}  # fmt: skip

    def get(self, table, run_id):
        rows = self.tables[table][self.tables[table]["run_id"] == run_id]
        if rows.empty:
            raise Missing(run_id)
        return rows

    def scores(self, run_id):
        return self.get("per_subject", run_id).set_index("subject")["balanced_accuracy"] * 100


def rid(model, split, condition="inner", window="action", picks="eeg", tail=""):
    return f"{model}__{split}__{condition}__{window}__{picks}{tail}"


def chance_line(ax, label=True):
    """Dashed line at 25 %, named in the right margin where no data can cover the words."""
    ax.axhline(CHANCE * 100, color=INK, lw=0.8, ls="--", zorder=1)
    if label:
        ax.annotate("chance\n25 %", (1.01, CHANCE * 100), xycoords=("axes fraction", "data"), va="center", fontsize=7,
                    color=MUTED)  # fmt: skip


def points(ax, res, runs, labels, connect=False):
    """Grey dots are participants; the blue dot and bar are their mean and 95 % bootstrap interval."""
    each = [res.scores(r) for r in runs]
    if connect:
        for subject in each[0].index:
            ax.plot(range(len(runs)), [s[subject] for s in each], color="#cfcfcf", lw=0.7, zorder=2)
    for x, (run, s) in enumerate(zip(runs, each)):
        ax.scatter(np.full(len(s), x) if connect else x - 0.22 + 0.16 * np.linspace(-1, 1, len(s)), s, s=10,
                   color="#a3a3a3", lw=0, zorder=3)  # fmt: skip
        m = res.get("summary", run).iloc[0]
        at = x if connect else x + 0.14
        ax.plot([at, at], [100 * m["ci_low"], 100 * m["ci_high"]], color=BLUE, lw=2, zorder=4)
        ax.scatter(at, 100 * m["mean"], s=34, color=BLUE, edgecolor="white", lw=1, zorder=5)
    ax.set_xticks(range(len(runs)), labels)
    ax.set_xlim(-0.6, len(runs) - 0.4)
    ax.grid(axis="x", visible=False)


KEY = "Grey dots: participants. Blue: mean over participants with 95 % bootstrap interval. Dashed line: chance, 25 %."


def model_comparison(res):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3), sharey=True)
    for ax, split in zip(axes, SPLITS):
        points(ax, res, [rid(m, split) for m in MODEL_NAME], MODEL_NAME.values())
        chance_line(ax, label=split == "loso")
        ax.set_title(SPLIT_NAME[split])
    axes[0].set_ylabel(Y_LABEL)
    return fig, f"{TASK}; `action` window, all 128 electrodes. {KEY} The two panels answer different questions."


def within_vs_loso(res):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True)
    for ax, model in zip(axes, MODELS):
        points(ax, res, [rid(model, s) for s in SPLITS], ["held-out\nsession", "held-out\nperson"], connect=True)
        chance_line(ax, label=model == MODELS[-1])
        ax.set_title(MODEL_NAME[model].replace("-\n", "-").replace("\n", " "))
    axes[0].set_ylabel(Y_LABEL)
    return fig, f"{TASK}. Each participant's score in both splits, joined by a line. {KEY}"


def window_controls(res):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5), sharey=True)
    windows = {"precue": "before\ncue", "cue": "cue on\nscreen", "action": "action",
               "late_action": "late\naction", "end_action": "end\naction"}
    sources = (("EEG band power", "bandpower_lr", "eeg", list(windows)), ("Gaze direction", "signed_eog_lr", "eog", list(windows)[1:4]))
    for row, (source, model, picks, used) in zip(axes, sources):
        for ax, split in zip(row, SPLITS):
            points(ax, res, [rid(model, split, window=w, picks=picks) for w in used], [windows[w] for w in used])
            chance_line(ax, label=split == "loso")
            ax.set_title(f"{source}: {SPLIT_NAME[split].lower()}")
        row[0].set_ylabel(Y_LABEL)
    return fig, (f"{TASK}; by time window: -1.0 to 0.5 s, 0.5 to 1.0 s, 1.0 to 3.5 s, 1.5 to 3.5 s and 2.5 to 3.5 s. Top: band power + LR on EEG. "
                 f"Bottom: LR on the signed eye-movement signal (EOG), an exploratory control. {KEY} "
                 "Above chance before the cue would mean a leak; above chance during the cue is visual, not speech.")  # fmt: skip


def later_windows(res):
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), sharey=True)
    for row, split in zip(axes, SPLITS):
        for ax, model in zip(row, MODELS):
            runs = [rid(model, split, window=w) for w in ("action", "late_action", "end_action")]
            points(ax, res, runs, ["action", "late", "end"], connect=True)
            chance_line(ax, label=model == MODELS[-1])
            ax.set_title(MODEL_NAME[model].replace("-\n", "-").replace("\n", " ") + f", {split}")
        row[0].set_ylabel(Y_LABEL)
    return fig, (f"{TASK}; windows from 1.0, 1.5 and 2.5 s to 3.5 s. {KEY} The high-pass filter carries the response to the cue past "
                 "1.5 s, so `late` does not exclude the cue; about 3 % of a constant response is left at 2.5 s. `end` holds only 1 s of "
                 "data, so chance there is weak evidence.")  # fmt: skip


def transfer(res):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True)
    for ax, model in zip(axes, MODELS):
        runs = [rid(model, "within"), rid(model, "within", "visualized", picks="eeg-from-inner")]
        points(ax, res, runs, ["silent\nspeech", "visualized\ndirection"], connect=True)
        chance_line(ax, label=model == MODELS[-1])
        ax.set_title(MODEL_NAME[model].replace("-\n", "-").replace("\n", " "))
    axes[0].set_ylabel(Y_LABEL)
    return fig, (f"Exploratory. Models trained on the silent-speech task, tested on the held-out session's silent-speech trials and, without "
                 f"retraining, on its trials where the participant pictured the direction. {KEY} Transfer would point to direction, not speech.")  # fmt: skip


def artifact_controls(res):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3), sharey=True)
    labels = ["EEG", "EEG, no\nflagged", "eye\npower", "eye\ndirection", "mouth\nEMG", "shuffled\nlabels"]
    for ax, split in zip(axes, SPLITS):
        runs = [rid("bandpower_lr", split, picks=p) for p in ("eeg", "eeg-noflag", "eog", "emg")]
        runs.insert(3, rid("signed_eog_lr", split, picks="eog"))
        points(ax, res, runs + [rid("bandpower_lr", split, tail="__shuffled")], labels)
        chance_line(ax, label=split == "loso")
        ax.set_title(SPLIT_NAME[split])
    axes[0].set_ylabel(Y_LABEL)
    return fig, (f"{TASK}; band power + LR, `action` window, with other inputs. {KEY} `Eye direction` uses the signed EOG "
                 "time course instead of band power. `EEG, no flagged` drops the trials "
                 "that the dataset authors flagged for mouth EMG. If eye or mouth channels match EEG, the EEG score is not evidence of "
                 "a brain signal. The eye channels are referenced to the earlobes and also hold some brain signal, so a match is a "
                 "warning, not proof, of eye movement.")  # fmt: skip


def twin_sensitivity(res):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True)
    for ax, model in zip(axes, MODELS):
        runs = [rid(model, "loso", picks=p) for p in ("eeg", "eeg-notwin", "eeg-noother")]
        side = pd.concat([res.scores(r) for r in runs], axis=1).dropna()
        ax.plot(range(3), side.T.to_numpy(), color="#a3a3a3", lw=1, marker="o", ms=4)
        ordered = side.iloc[:, -1].sort_values()
        for _, close in ordered.groupby((ordered.diff() > 1.5).cumsum()):  # one label for points this close
            ax.annotate(", ".join(f"{s:02d}" for s in close.index), (2, close.mean()), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=7, color=MUTED)  # fmt: skip
        ax.set_xticks(range(3), ["all", "without\ntwin", "without\nanother"])
        ax.set_xlim(-0.3, 2.9)
        ax.grid(axis="x", visible=False)
        chance_line(ax, label=model == MODELS[-1])
        ax.set_title(MODEL_NAME[model].replace("-\n", "-").replace("\n", " "))
    axes[0].set_ylabel(Y_LABEL)
    return fig, (f"{TASK}; held-out person. The four participants (numbered) who share a word order with another one (the twin): trained on "
                 "everybody else, without the twin, and without one other participant instead. Dashed line: chance, 25 %. Four people are "
                 "too few to test.")  # fmt: skip


def shuffled_labels(res):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3), sharey=True)
    names = [MODEL_NAME[m] for m in MODELS]
    for ax, split in zip(axes, SPLITS):
        points(ax, res, [rid(m, split, tail="__shuffled") for m in MODELS], names)
        chance_line(ax, label=split == "loso")
        ax.set_title(SPLIT_NAME[split])
    axes[0].set_ylabel(Y_LABEL)
    return fig, f"Label-shuffle control: the whole training repeated on labels permuted within session. {KEY} Must be at chance."


def ablation(res):
    sizes = (8, 16, 32, 64, 128)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), sharey="row", sharex=True)
    for row, condition in zip(axes, ("inner", "pronounced")):
        for ax, split in zip(row, SPLITS):
            runs = [rid("bandpower_lr", split, condition, picks="eeg" + (str(n) if n != 128 else "")) for n in sizes]
            points(ax, res, runs, sizes, connect=True)
            chance_line(ax, label=split == "loso")
            ax.set_title(f"{'Silent' if condition == 'inner' else 'Spoken'}: {SPLIT_NAME[split].lower()}")
        row[0].set_ylabel(Y_LABEL)
    for ax in axes[1]:
        ax.set_xlabel("Electrodes (nested sets, chosen by position)")
    return fig, (f"Band power + LR with fewer electrodes. {KEY} Pronounced speech contains muscle activity, so its score is a check of "
                 "the pipeline, not of brain signals.")  # fmt: skip


def confusion(res):
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.2), sharex=True, sharey=True)
    for row, split in zip(axes, SPLITS):
        for ax, model in zip(row, MODELS):
            c = res.get("confusion", rid(model, split)).pivot(index="y_true", columns="y_pred", values="count").to_numpy()
            share = 100 * c / c.sum(1, keepdims=True)
            image = ax.imshow(share, cmap=BLUES, vmin=0, vmax=100)
            for (i, j), v in np.ndenumerate(share):
                ax.text(j, i, f"{v:.0f} %\n{c[i, j]}", ha="center", va="center", fontsize=7, color="white" if v > 35 else INK)
            ax.set_xticks(range(4), WORDS, rotation=30, ha="right")
            ax.set_yticks(range(4), WORDS)
            ax.grid(False)
            ax.set_title(MODEL_NAME[model].replace("-\n", "-").replace("\n", " ") + f", {split}")
        row[0].set_ylabel("True word")
    for ax in axes[1]:
        ax.set_xlabel("Predicted word")
    fig.colorbar(image, ax=axes, shrink=0.6, label="Share of the true word's trials (%)")
    return fig, (f"{TASK}; `action` window. Rows add up to 100 %. The lower number counts predictions over all participants and seeds, "
                 "so each trial counts once per seed (band power + LR: one seed; networks: three).")  # fmt: skip


def learning_curves(res):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), sharey=True)
    for row, model in zip(axes, MODELS[1:]):
        for ax, split in zip(row, SPLITS):
            path = res.root / "experiments" / rid(model, split) / "history.csv"
            if not path.exists():
                raise Missing(rid(model, split))
            h = pd.read_csv(path)
            fits = h.groupby(["fold", "seed"]).ngroups
            by_epoch = h.groupby("epoch")[["train_loss", "val_loss"]]
            by_epoch = by_epoch.quantile([0.25, 0.5, 0.75]).unstack()[by_epoch.size() >= fits / 2]
            for column, label, color in (("train_loss", "training", BLUE), ("val_loss", "validation", ORANGE)):
                q = by_epoch[column]
                ax.fill_between(q.index, q[0.25], q[0.75], color=color, alpha=0.18, lw=0)
                ax.plot(q.index, q[0.5], color=color, label=label, lw=2)
            ax.axhline(np.log(4), color=INK, lw=0.8, ls="--")
            ax.set_title(MODEL_NAME[model].replace("-\n", "-") + f": {SPLIT_NAME[split].lower()}")
        row[0].set_ylabel("Cross-entropy loss")
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    axes[0, 0].legend()
    return fig, (f"{TASK}. Median and middle half over folds and seeds, up to the epoch that at least half of the fits reached before early "
                 "stopping. Dashed line: loss of guessing all four words equally (ln 4 = 1.386). Training loss falling while "
                 "validation loss does not is overfitting.")  # fmt: skip


def reliability(res):
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.9), sharex=True, sharey=True)
    for row, split in zip(axes, SPLITS):
        for ax, model in zip(row, MODELS):
            bins = res.get("reliability", rid(model, split))
            ece = res.get("summary", rid(model, split))["ece"].iloc[0]
            ax.plot([25, 100], [25, 100], color=INK, lw=0.8, ls="--")
            ax.plot(100 * bins["confidence"], 100 * bins["accuracy"], color=BLUE, lw=1)
            ax.scatter(100 * bins["confidence"], 100 * bins["accuracy"], s=12 + 160 * bins["n"] / bins["n"].sum(),
                       color=BLUE, edgecolor="white", lw=0.8, zorder=3, clip_on=False)  # fmt: skip
            ax.set(xlim=(22, 102), ylim=(0, 102))
            ax.set_title(MODEL_NAME[model].replace("-\n", "-").replace("\n", " ") + f", {split}")
            ax.text(0.04, 0.95, f"ECE {100 * ece:.1f} points", transform=ax.transAxes, va="top", fontsize=7, color=MUTED)
        row[0].set_ylabel("Correct (%)")
    for ax in axes[1]:
        ax.set_xlabel("Highest class probability (%)")
    return fig, (f"{TASK}; pooled over participants and seeds. Points on the dashed line are well calibrated; dot area shows the share of "
                 "trials. ECE: expected calibration error.")  # fmt: skip


def example_trials(res):
    run = rid("bandpower_lr", "within")
    path = res.root / f"results/predictions/{run}.csv"
    if not path.exists():
        raise Missing(run)
    pred = pd.read_csv(path)
    pred["confidence"] = pred[P].max(axis=1)
    pred["correct"] = pred["y_true"] == pred["y_pred"]
    chosen = [pred[pred["correct"] == c].nlargest(1, "confidence").iloc[0] for c in (True, False)]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), width_ratios=(4, 1), sharex="col")
    for (ax, bar), t in zip(axes, chosen):
        X, meta, info = load_trials(subjects=[t["subject"]], window=(0.0, 4.0), picks=MONTAGES[8])
        x = X[meta.index[meta["trial_id"] == t["trial_id"]][0]]
        x = x - x.mean(1, keepdims=True)
        step = np.ptp(x, axis=1).max() * 0.8
        for k, site in enumerate(SITES_8):
            ax.plot(info["times"], x[k] - k * step, color=INK, lw=0.6)
        ax.axvspan(1.0, 3.5, color="#eaf3fe", zorder=0, lw=0)
        ax.set_yticks(-step * np.arange(8), SITES_8)
        ax.grid(axis="y", visible=False)
        verdict = "Correct" if t["correct"] else "Wrong"
        ax.set_title(f"{verdict}: word {WORDS[int(t['y_true'])]}, predicted {WORDS[int(t['y_pred'])]} ({t['trial_id']})")
        ax.annotate("", (4.03, 0), (4.03, -step), xycoords="data", arrowprops={"arrowstyle": "-", "color": INK}, annotation_clip=False)
        ax.text(4.06, -step / 2, f"{step:.0f} uV", fontsize=7, color=MUTED, va="center", clip_on=False)
        bar.barh(range(4), 100 * t[P].to_numpy(float), color=[BLUE if i == t["y_pred"] else "#cfcfcf" for i in range(4)], height=0.6)
        bar.set_yticks(range(4), WORDS)
        bar.invert_yaxis()
        bar.set_xlim(0, 100)
        bar.grid(axis="y", visible=False)
    axes[1, 0].set_xlabel("Time from concentration onset (s)")
    axes[1, 1].set_xlabel("Probability (%)")
    return fig, ("Rule: the correct and the wrong test prediction with the highest class probability, among all silent-speech trials of band power "
                 "+ LR in the held-out-session split. Shown on the 8 electrodes proposed for the hardware; the model used all 128. Shaded: the "
                 "`action` window. High confidence in the wrong trial shows that confidence alone is not evidence.")  # fmt: skip


FIGURES = (model_comparison, within_vs_loso, confusion, learning_curves, window_controls, later_windows, artifact_controls,
           transfer,
           twin_sensitivity, shuffled_labels, ablation, reliability, example_trials)  # fmt: skip


def main(root=ROOT):
    res, out = Results(root), Path(root) / "figures/ml"
    out.mkdir(parents=True, exist_ok=True)
    captions = ["# Decoding figures\n", "Drawn by `src/evaluation/ml_figures.py` from the CSV files in `results/`. "
                "Research prototype. Not a medical device.\n", LIMIT + "\n"]  # fmt: skip
    for draw in FIGURES:
        name = draw.__name__
        try:
            fig, caption = draw(res)
        except Missing as run:
            plt.close("all")
            print(f"skipped {name}: no run {run}")
            continue
        fig.suptitle("Classifying the cued word/direction from recorded EEG", fontsize=9, fontweight="bold")
        fig.savefig(out / f"{name}.png")
        fig.savefig(out / f"{name}.svg", metadata={"Date": None})
        plt.close(fig)
        captions.append(f"**{name}.** {caption}\n")
    (out / "CAPTIONS.md").write_text("\n".join(captions))
    print(f"{len(captions) - 3} of {len(FIGURES)} figures written")


if __name__ == "__main__":
    main()
