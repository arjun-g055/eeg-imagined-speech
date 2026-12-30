"""Print the measured facts quoted in documentation/dataset.md.

uv run python -m src.preprocessing.describe
"""

from itertools import pairwise

import numpy as np
import pandas as pd
from scipy import stats

from src.preprocessing.events import CONDITIONS, SFREQ_RAW
from src.preprocessing.loader import DERIVED, HEOG_SIGN, SITES, VEOG_SIGN, WORDS, load_trials

SESSION = ["subject", "session"]
RUN = [*SESSION, "run"]


def shuffles(sequences, statistic, n=2000):
    """Statistic of the real runs, and its mean and two-sided p-value when words are shuffled within each run."""
    rng = np.random.default_rng(0)
    real = statistic(sequences)
    null = np.array([statistic([rng.permutation(s) for s in sequences]) for _ in range(n)])
    centre = null.mean(0)
    p = (1 + (np.abs(null - centre) >= np.abs(real - centre)).sum(0)) / (n + 1)
    return real, centre, p


def electrode_signs():
    """Which of EXG3/EXG4 is the right temple, and which of EXG5/EXG6 is above the eye. No word labels are used.

    EXG3 - EXG4 is correlated with right minus left scalp pairs after the blink signal (Fpz) is regressed out, and
    EXG6 - EXG5 with Fpz, where blinks are positive. `bad_flag` trials are left out.
    """
    pairs = ("F8", "F7"), ("AF8", "AF7"), ("FT8", "FT7"), ("T8", "T7")
    channels = ["EXG3", "EXG4", "EXG5", "EXG6", SITES["Fpz"], *(SITES[s] for pair in pairs for s in pair)]
    print("sub  " + "  ".join(f"{a}-{b}" for a, b in pairs), "| EXG6-EXG5 with Fpz, per session")
    for subject in HEOG_SIGN:
        x, meta, _ = load_trials("model", None, [subject], (-1.0, 4.5), channels)
        good = ~meta["bad_flag"].to_numpy(bool)
        x -= x.mean(2, keepdims=True)
        y = x[good].transpose(1, 0, 2).reshape(len(channels), -1)
        rest = y - np.outer(y @ y[4] / (y[4] @ y[4]), y[4])
        across = [np.corrcoef(rest[0] - rest[1], rest[5 + 2 * i] - rest[6 + 2 * i])[0, 1] for i in range(len(pairs))]
        up = []
        for session in (1, 2, 3):
            z = x[good & (meta["session"] == session).to_numpy()].transpose(1, 0, 2).reshape(len(channels), -1)
            up.append(np.corrcoef(z[3] - z[2], z[4])[0, 1])
        print(f"{subject:3d}  ", np.round(across, 2), np.round(up, 2))
        assert (np.sign(across) == HEOG_SIGN[subject]).all() and (np.sign(up) == VEOG_SIGN[subject]).all()


def main():
    t = pd.read_csv(DERIVED / "events.csv", keep_default_na=False, na_values={"rest": "", "relax": "", "action": ""})
    pd.set_option("display.width", 160)

    print("== trials per word (all four words equal:", end=" ")
    per_word = t.groupby([*SESSION, "condition", "label"]).size().unstack()
    print((per_word.nunique(axis=1) == 1).all(), ")")
    print(per_word[0].unstack()[list(CONDITIONS)].unstack())
    print(t.groupby("condition").size().to_dict(), "total", len(t))
    print("runs per session:", t.groupby(SESSION)["run"].nunique().unique(), "trials per run:",
          t.groupby(RUN).size().value_counts().to_dict())  # fmt: skip
    print(t.groupby(RUN)["condition"].first().unstack().apply(tuple, axis=1).value_counts())

    print("\n== triggers against corrected labels")
    differs = t[t["difference"] != ""]
    print(differs.assign(difference=differs["difference"].str.replace(r"by -?\d+", "by N", regex=True))
          .groupby([*SESSION, "run", "difference"]).size().to_string())  # fmt: skip
    print("onset rebuilt from the cue:", int(t["onset_repaired"].sum()))

    print("\n== seconds from trigger 42")
    ok = t[~t["onset_repaired"]]
    timing = pd.DataFrame({c: (ok[c] - ok["onset"]) / SFREQ_RAW for c in ("cue", "action", "relax", "rest")})
    timing["triangle shown"] = timing["action"] - timing["cue"]
    timing["cue to relax"] = timing["relax"] - timing["cue"]
    same = ok["trial_in_run"].diff() == 1
    timing["to next trial"] = (ok["onset"].diff().where(same) / SFREQ_RAW).shift(-1)
    print(timing.describe(percentiles=[0.5]).T[["count", "min", "50%", "max"]].round(4))
    medians = timing[["cue", "action", "relax"]].groupby([ok[c] for c in SESSION]).median()
    print("largest distance of a session median from the sub-01 median (s):")
    print((medians - timing[ok["subject"] == 1].median()[medians.columns]).abs().max().round(4).to_dict())
    print("cues earlier than 0.5 s:", int((timing["cue"] < 0.5).sum()))
    print("by word: median (s), and p of a Kruskal-Wallis test on session-centred times")
    for c in timing.columns[:-1]:
        centred = timing[c] - timing[c].groupby([ok[k] for k in SESSION]).transform("mean")
        groups = [centred[ok["label"] == w].dropna() for w in range(4)]
        print(f"  {c:15s}", timing[c].groupby(ok["label"]).median().round(4).tolist(), "mean",
              timing[c].groupby(ok["label"]).mean().round(4).tolist(), f"p={stats.kruskal(*groups).pvalue:.3f}")  # fmt: skip

    print("\n== order of words")
    runs = [g["label"].to_numpy() for _, g in t.groupby(RUN)]
    strings = pd.Series({key: "".join(map(str, g["label"])) for key, g in t.groupby(RUN)})
    same = strings.groupby(strings).apply(lambda s: tuple(s.index))
    print(len(runs), "runs. Runs with the same word order (subject, session, run):")
    for keys in sorted(k for k in same if len(k) > 1):
        print("  ", *(tuple(map(int, k)) for k in keys))

    def transitions(sequences):
        m = np.zeros((4, 4))
        for s in sequences:
            np.add.at(m, (s[:-1], s[1:]), 1)
        return m

    def quarters(sequences):
        m = np.zeros((4, 4))
        for s in sequences:
            np.add.at(m, (np.arange(len(s)) * 4 // len(s), s), 1)
        return m

    def longest(sequences):
        best = 0
        for s in sequences:
            length = 1
            for a, b in pairwise(s):
                length = length + 1 if a == b else 1
                best = max(best, length)
        return np.array(best)

    for name, f in (("transitions, from row to column", transitions), ("quarter of the run by word", quarters),
                    ("immediate repeats", lambda s: np.trace(transitions(s))), ("longest repeat", longest)):  # fmt: skip
        real, centre, p = shuffles(runs, f)
        print(name, WORDS if np.ndim(real) else "")
        print(
            real.astype(int), "\nexpected", np.round(centre, 1).tolist(), "\nsmallest p", p.min().round(4), "of", p.size
        )
        if p.size == 16:
            chi = lambda x: ((f(x) - centre) ** 2 / centre).sum()  # noqa: E731
            print("chi-square against shuffled runs, p =", round(float(shuffles(runs, chi)[2]), 4))

    print("\n== flags")
    print(t.groupby("condition")[["emg_flag_authors", "bad_flag"]].sum())
    print(t.groupby("word")[["emg_flag_authors", "bad_flag"]].sum())
    print(t.groupby(SESSION)[["emg_flag_authors", "bad_flag"]].sum().unstack())

    print("\n== eye electrode positions")
    electrode_signs()


if __name__ == "__main__":
    main()
