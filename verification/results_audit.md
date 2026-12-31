# Results audit: inner-speech runs and write-up

Research prototype. Not a medical device. Agent F (an AI agent, not a human expert). Written as checks finish; sections missing below were not done.

## 1. Numbers

- All 80 prediction files scored again with my own code (`verification/check_results.py`: balanced accuracy, exact signed-rank test by full enumeration, own bootstrap): 0 differ from `summary.csv` (mean and p within 0.0005, interval ends within 0.0025).
- Holm over the six primary tests: 0.583, 0.244, 0.758, 0.758, 0.059, 0.336. Same as the document. Macro F1 same.
- 91 table cells of preliminary_results.md checked against my values (`check_doc_tables.py`): 0 differ. Confusion table and "6 of 49 tests": same.

## 2. Run records (`verification/check_runs.py`)

- 77 runs: 0 failures. Labels, participant and session agree with `trials.csv`; every trial is predicted once per seed; the predicted trials are the test list in `splits.json`; no trial, session, run (within) or participant (new-person) shared; the twin, or another person, is removed where stated.
- The plan became final in commit 111eb35 (20:34:11). The first inner run started at 20:34:14 on that commit, and all 61 inner sessions ran with committed code of one fingerprint. No source file changed until after the planned inner runs; amendment 13 came afterwards and says so.
- Checkpoints of two folds for each network reproduce the stored probabilities (largest difference 1e-7, no label change), and their scaling matches the training trials alone.

**R1 MINOR.** The six spoken-word (positive control) runs were made on uncommitted code, before the code fingerprint was recorded, so they cannot be tied to a commit.

## 3. Reproducibility

Rerun into a temporary folder: band power within (30 fits), band power pre-cue new-person (10 fits), EEGNet new-person fold sub-08 seed 0 on the GPU. All probabilities identical to the last stored digit.

**R1, continued.** I reran the spoken-word band-power runs (both splits) and one fold of each network with the committed code: same predictions, largest probability difference 1e-8. The missing commit record therefore has no visible effect.

## 4. The pre-cue warning (27.1 %, p = 0.008, new people)

I tried to find a real leak (`check_precue.py`, `check_precue_fragility.py`) and did not.

| Possible cause | Test | Result |
|---|---|---|
| Overlap with the previous trial | trial onsets at least 6.2 s apart, window 1.5 s long; it starts at least 0.5 s after the previous rest cue | none |
| The cue itself | earliest cue 0.532 s, window ends 0.5 s, filter causal (state only carries the past) | none |
| Response to the previous word | previous word decoded from the same window: 25.2 %; word repeats 25.3 % of the time, as in random order; hit rate the same after a repeat or a change | none |
| Shared word orders | only the known pairs (04/06: 3 runs, 05/09: 6 runs with silent speech) are identical; other pairs agree 25.1 % on average; dropping any one participant from training leaves 25.7-28.1 % | not the cause |
| Slow drift | removing each run's mean lowers 27.5 to 26.6 % (fixed C = 0.001); removing each participant's mean: 26.9 %. Drift would need words tied to time, and they are not | not the cause |
| A pattern shared by the recordings | trained on inner, tested on visualized 25.1 % and pronounced 24.9 %; the reverse 25.9 and 24.8 %; all 5,640 trials together 25.7 % (p = 0.20) | does not repeat |

It is fragile: 25.6, 27.5 and 25.9 % for C = 0.0001, 0.001, 0.01; 24.9 to 27.8 % when the training trials are drawn again ten times. A test that keeps the predictions and permutes the true words within runs gives p = 0.005, so the Wilcoxon p-value is not an artefact.

**"Probably chance, cause not proven" is fair**, with two corrections (R2).

**R2 MINOR.** (a) "Chance among many tests" is only half of the picture. Among 49 independent tests a p this small turns up 32 % of the time. But this was one of just two pre-cue tests planned as a leak alarm, and there it turns up 1.6 % of the time. The stronger argument is that it does not repeat. (b) The visualized and pronounced trials are other trials of the *same people and sessions*, not independent people. Say "separate sets of trials".

## 5. Replay demo (`check_demo.py`)

- `tests/test_demo.py`: 6 passed. Whole suite: 92 passed.
- Inner model, whole recording streamed in 125 ms chunks: 80 of 80 trials, same order, largest probability difference from offline 1e-8, 20 correct.
- Held out: retraining on participant 1 without session 1 gives exactly the shipped weights.
- The banner is shown on every page load. With the inner model the page states that the classifier is not better than guessing and that "its confidence values mean nothing". Confidences lie between 0.2516 and 0.2524. (Read in the code and covered by the page test; I did not open a browser.)

## 6. Claims and figures

**The statement that nothing was decoded is right.** No primary test survives Holm (smallest 0.059). No blocker and no major finding.

**R3 MINOR, understated. Random guessing itself scored 26.1 %.** `dummy_stratified`, held-out session, three seeds: 26.1 % (25.2-27.1), 8 of 10 people above 25 %, p = 0.041. It is drawn in `model_comparison.png` but not mentioned in the text. It is the clearest proof that 26-27 % means nothing here. Add it next to the primary table.

**R4 MINOR, slightly understated. "6 of 49 tests have p <= 0.05 ... about 1 in 20 is normal."** Chance predicts 2 to 3, so 6 is more than twice that (3 % likely if the tests were independent, which they are not). Two of the six are the cue window or gaze during the cue, where a real effect of the triangle is plausible. Give the expected number.

**R5 MINOR, a little too strong. "If there is an effect, it sits in the first half second."** For EEGNet on new people, `action` beats `late_action` (26.5 against 24.1 %, two-sided p = 0.01, my test, not planned) but not clearly `end_action` (p = 0.13), and `late_action` itself is below chance, which exaggerates the gap. Write "may sit".

**R6 MINOR. "Gaze seems to follow the triangle in some people"** (28.2 %) leans on participant 08 (40 %). Without that person the mean is 26.9 %.

**R7 MINOR. README status table:** "plan and its dated amendments: fixed before the inner-speech runs". Amendment 13 came after, as limitations.md says. README's AI section says the audits covered the schematic, data and statistics; add the board and the results.

**R8, a number.** Median best epoch of EEG-TCNet (session) is 20.5, printed as 20. This is the only difference found in any table.

Also checked: training table (fits, minutes, epochs, losses), per-person permutation p-values recomputed from the null files (02: 0.016, 09: 0.010, 08: 0.010), "no participant in both splits", demo 20 of 80. No overstated claim found in limitations.md or system_overview.md. The AI-use section agrees with what the repository shows (agents, audits, no human expert); what the student did cannot be checked from files.

Figures: `model_comparison`, `window_controls` and `artifact_controls` compared with `summary.csv` and `per_subject.csv` by eye: means, intervals, dots and chance line agree. The other ten figures were not compared.

## Not checked

- Whether the published network defaults are good choices; other models; the power of the study.
- Results on other computers. Reruns were on the same Mac.
- Every checkpoint and every network fit: I loaded four and retrained three.
- The dataset itself beyond the earlier data audit.
- I am an AI agent of the same kind as the authors and can share their blind spots.

## Verdict

**Pass.** No blocker, no major finding. The numbers are right, the runs are traceable and repeatable, and the conclusion is supported.
