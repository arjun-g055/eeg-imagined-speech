"""Held-out evaluation. The evaluation sessions enter here and nowhere else.

Each method gets its own temperature and threshold from the same validation trials. Then it meets the evaluation session
once. Networks are compared on all accepted windows of the interval, because a score at the moment of the decision also
depends on how early a method stops. The score at the decision compares adaptive with fixed-duration decoding.
"""

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import balanced_accuracy_score

from src.decoding.models import ShrinkageLDA
from src.evaluation.metrics import bootstrap_ci
from src.vocoder import decoder as dec
from src.vocoder import pipeline as pl
from src.vocoder.protocol import CHANNELS, SFREQ
from src.vocoder.speech import run_trial

METHODS = {
    "current": "Personalized EEGNet, latest accepted version, adaptive stopping",
    "fixed_network": "Personalized EEGNet, no updates, adaptive stopping",
    "fixed_duration": "Personalized EEGNet, latest accepted version, decision at the end of the interval",
    "standard": "Standard EEGNet: all 8 electrodes, 1-45 Hz, no updates",
    "fbcsp": "FBCSP: all 8 electrodes, nine bands from 4 to 40 Hz, no updates",
}
COMPARISONS = [  # title, first method, second method, score
    ("Personalized and standard EEGNet", "fixed_network", "standard", "interval_accuracy"),
    ("Personalized EEGNet and FBCSP", "fixed_network", "fbcsp", "interval_accuracy"),
    ("Updated and fixed network", "current", "fixed_network", "interval_accuracy"),
    ("Adaptive and fixed-duration decoding", "current", "fixed_duration", "decision_accuracy"),
]
METRICS = ("interval_accuracy", "decision_accuracy", "latency_s", "rejection_rate", "correct_per_min", "rest_activations_per_min")


def measure(words_out, truth, quiet_out, rest_s, interval):
    """Scores of one method from its finished attempts. ``interval``: the best word of each trial from all its windows.

    Both balanced accuracies count every trial: a withheld trial counts with its best word, so silence cannot raise a score.
    """
    spoken = [(a.decision == y, a.elapsed_s) for a, y in zip(words_out, truth) if a.decision is not None]
    right = sum(ok for ok, _ in spoken)
    minutes = sum(a.elapsed_s + rest_s for a in words_out) / 60
    rest = [a for kind, a, _ in quiet_out if kind == "rest"]
    rest_minutes = sum(n for kind, _, n in quiet_out if kind == "rest") / SFREQ / 60
    cue = [a for kind, a, _ in quiet_out if kind == "cue_only"]
    return dict(
        interval_accuracy=float(balanced_accuracy_score(truth, interval)),
        decision_accuracy=float(balanced_accuracy_score(truth, [a.mean.argmax() for a in words_out])),
        latency_s=float(np.mean([s for _, s in spoken])) if spoken else None,
        rejection_rate=1 - len(spoken) / len(words_out),
        correct_per_min=right / minutes,
        rest_activations_per_min=sum(a.decision is not None for a in rest) / rest_minutes if rest_minutes else None,
        cue_only_activation_rate=float(np.mean([a.decision is not None for a in cue])) if cue else None,
        spoken=len(spoken), spoken_correct=int(right), trials=len(words_out))  # fmt: skip


def artifact_only(train, test, label):
    """Accuracy of a classifier that sees only EOG and EMG. It is a control and never drives speech. ``label``: trial to class."""
    bands = [(1, 4), (4, 15), (20, 45), (45, 110)]
    f = lambda t: pl.log_power(np.concatenate([t["eog"], t["emg"]], 1).astype(float), bands).mean(0).ravel()  # noqa: E731
    if not train or np.ptp(np.concatenate([t["eog"] for t in train])) < 1e-9:
        return None
    model = ShrinkageLDA().fit(np.stack([f(t) for t in train]), [label(t) for t in train])
    return float(balanced_accuracy_score([label(t) for t in test], model.predict(np.stack([f(t) for t in test]))))


def evaluate(decoder, sessions, progress=lambda text: None):
    """All methods on the evaluation sessions of one participant."""
    info, words = decoder.info, decoder.words
    held_out = [s for s in sessions if s.info["phase"] == "evaluation"]
    learning = [s for s in sessions if s.info["phase"] != "evaluation"]
    if not held_out:
        raise ValueError("there is no evaluation session")
    test_keys = {s.key for s in held_out}
    seen = set(info["trained_on"]) | {i.rsplit("/", 1)[0] for i in info["train_ids"] + info["validation_ids"]}
    if seen & test_keys:
        raise ValueError("the decoder has seen an evaluation session")
    if any(s.info["mode"] != info["mode"] for s in sessions):
        raise ValueError("one evaluation cannot mix recording modes")
    calibration = [s for s in learning if s.info["phase"] == "calibration"]
    updated = {u["after"] for u in info["updates"]}
    progress("Preparing validation trials")
    later = [s for s in learning if s.key in updated]
    cal = decoder.trials(calibration)
    known = cal + decoder.trials(later)
    wide = dec.Decoder(dict(info, band="1-45 Hz"), decoder.nets, decoder.intention)
    cal_wide, known_wide = (cal, known) if info["band"] == "1-45 Hz" else (w := wide.trials(calibration), w + wide.trials(later))
    train, val = (dec.pick(cal_wide, ("imagery",), part, words) for part in ("train", "validation"))
    X_val, y_val = dec.stack(val, words)
    progress("Training the comparison decoders on the calibration sessions")
    standard = dec.Network(range(len(CHANNELS))).fit(*dec.stack(train, words), X_val, y_val, seed=info["seed"], **dec.NETWORK)
    fbcsp = dec.FBCSP().fit(*dec.stack(train, words))

    def ready(model, trials, rule="adaptive"):
        X, y = dec.stack(dec.pick(trials, ("imagery",), "validation", words), words)
        temp = dec.temperature(model.logits(X), y)
        return model, temp, rule, dec.thresholds(model, temp, decoder.intention, trials, words, info["intent_threshold"], rule)

    methods = {"current": ready(decoder.net, known), "fixed_network": ready(decoder.nets[0], known), "fixed_duration": ready(decoder.net, known, "fixed"),
               "standard": ready(standard, known_wide), "fbcsp": ready(fbcsp, known_wide)}  # fmt: skip
    progress("Testing on the evaluation session")
    test = decoder.trials(held_out)
    test_wide = test if info["band"] == "1-45 Hz" else wide.trials(held_out)
    rest_s, out = held_out[0].info["protocol"]["rest_s"], {}
    for name, (model, temp, rule, threshold) in methods.items():
        rows = test_wide if name in ("standard", "fbcsp") else test
        spoken, quiet = dec.pick(rows, ("imagery",), words=words), dec.pick(rows, ("rest", "cue_only"))
        run = lambda part: [run_trial(*o, threshold, info["intent_threshold"], rule) for o in part]  # noqa: B023, E731
        seen_windows, silent = (dec.outputs(model, temp, decoder.intention, part) for part in (spoken, quiet))
        interval = [int(P[~r].mean(0).argmax()) if (~r).any() else 0 for P, _, r in seen_windows]
        out[name] = measure(run(seen_windows), [words.index(t["word"]) for t in spoken], [(t["kind"], a, t["n"]) for t, a in zip(quiet, run(silent))], rest_s, interval)
        out[name]["threshold"] = threshold
    cue = [t for t in dec.pick(test, ("cue_only",)) if t["word"] in words]
    words_test, word, speech = dec.pick(test, ("imagery",), words=words), lambda t: words.index(t["word"]), lambda t: int(t["kind"] == "imagery")
    intention = [decoder.intention(t["eeg"][~t["rejected"]] if (~t["rejected"]).any() else t["eeg"]).mean() >= (info["intent_threshold"] or 0.5) for t in test]
    return dict(
        mode=info["mode"], participant=info["participant"], group=held_out[0].info["group"], words=words, chance=0.5, methods=out,
        cue_only_accuracy=dec.trial_scores(decoder.net, info["temperature"], cue, words)["balanced_accuracy"] if cue else None,
        artifact_only_accuracy=artifact_only(dec.pick(known, ("imagery",), "train", words), words_test, word),
        intention_accuracy=float(balanced_accuracy_score([speech(t) for t in test], intention)),
        artifact_only_intention=artifact_only(dec.pick(cal, split="train"), test, speech),
        rejected_windows=float(np.mean(np.concatenate([t["rejected"] for t in test]))), version=info["version"],
        evaluation_sessions=sorted(test_keys), learning_sessions=sorted(seen), n_trials=len(words_test))  # fmt: skip


def group_difference(a, b):
    """Difference of two group means and its exact two-sided permutation p value."""
    from itertools import combinations

    x = np.r_[a, b]
    observed = np.mean(a) - np.mean(b)
    every = []
    for rows in combinations(range(len(x)), len(a)):
        k = np.zeros(len(x), bool)
        k[list(rows)] = True
        every.append(x[k].mean() - x[~k].mean())
    return float(observed), float(np.mean(np.abs(every) >= abs(observed) - 1e-12))


def summarise(results):
    """The dashboard numbers from the ``evaluate`` output of each participant. Spread is over participants."""
    out = dict(n=len(results), people=[dict(participant=r["participant"], group=r["group"], version=r["version"], words=r["words"]) for r in results], methods={}, comparisons=[])
    value = lambda r, m, k: r["methods"][m][k]  # noqa: E731
    for m, label in METHODS.items():
        row = dict(label=label)
        for k in METRICS:
            v = [value(r, m, k) for r in results]
            known = [x for x in v if x is not None]
            row[k] = dict(people=v, mean=float(np.mean(known)) if known else None, ci=[float(x) for x in bootstrap_ci(known)] if len(known) > 2 else None)
        out["methods"][m] = row
    for title, a, b, score in COMPARISONS:
        d = np.array([value(r, a, score) - value(r, b, score) for r in results])
        moved = np.round(d, 12).any()
        out["comparisons"].append(dict(title=title, first=a, second=b, score=score, difference=float(d.mean()), ci=[float(x) for x in bootstrap_ci(d)] if len(d) > 2 else None,
                                       p=float(wilcoxon(np.round(d, 12)).pvalue) if moved and len(d) > 2 else None))  # fmt: skip
    member = {g: [r for r in results if r["group"] == g] for g in ("neurofeedback", "control")}
    groups = {g: [value(r, "current", "interval_accuracy") for r in rs] for g, rs in member.items()}
    if min(map(len, groups.values())) >= 2:
        difference, p = group_difference(groups["neurofeedback"], groups["control"])
        average = lambda v: float(np.mean(v)) if (v := [x for x in v if x is not None]) else None  # noqa: E731
        out["groups"] = dict(**groups, difference=difference, p=p, metrics={k: {g: average([value(r, "current", k) for r in rs]) for g, rs in member.items()} for k in METRICS})
    for r in results:
        r["cue_only_speech"] = value(r, "current", "cue_only_activation_rate")
    for k in ("artifact_only_accuracy", "cue_only_accuracy", "cue_only_speech", "intention_accuracy", "artifact_only_intention", "rejected_windows"):
        v = [r[k] for r in results if r[k] is not None]
        out[k] = dict(people=[r[k] for r in results], mean=float(np.mean(v)) if v else None)
    return out
