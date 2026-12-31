# Decoding figures

Drawn by `src/evaluation/ml_figures.py` from the CSV files in `results/`. Research prototype. Not a medical device.

Each word was always cued by the same arrow direction, so no score here can separate inner speech from remembering, imagining or attending to a direction. The strongest possible statement is that the cued word/direction was classified above chance while the participant was asked to say the word silently.

**model_comparison.** Cued word/direction, classified while the participant was asked to say the word silently; `action` window, all 128 electrodes. Grey dots: participants. Blue: mean over participants with 95 % bootstrap interval. Dashed line: chance, 25 %. The two panels answer different questions.

**within_vs_loso.** Cued word/direction, classified while the participant was asked to say the word silently. Each participant's score in both splits, joined by a line. Grey dots: participants. Blue: mean over participants with 95 % bootstrap interval. Dashed line: chance, 25 %.

**confusion.** Cued word/direction, classified while the participant was asked to say the word silently; `action` window. Rows add up to 100 %. The lower number counts predictions over all participants and seeds, so each trial counts once per seed (band power + LR: one seed; networks: three).

**learning_curves.** Cued word/direction, classified while the participant was asked to say the word silently. Median and middle half over folds and seeds, up to the epoch that at least half of the fits reached before early stopping. Dashed line: loss of guessing all four words equally (ln 4 = 1.386). Training loss falling while validation loss does not is overfitting.

**window_controls.** Cued word/direction, classified while the participant was asked to say the word silently; by time window: -1.0 to 0.5 s, 0.5 to 1.0 s, 1.0 to 3.5 s, 1.5 to 3.5 s and 2.5 to 3.5 s. Top: band power + LR on EEG. Bottom: LR on the signed eye-movement signal (EOG), an exploratory control. Grey dots: participants. Blue: mean over participants with 95 % bootstrap interval. Dashed line: chance, 25 %. Above chance before the cue would mean a leak; above chance during the cue is visual, not speech.

**later_windows.** Cued word/direction, classified while the participant was asked to say the word silently; windows from 1.0, 1.5 and 2.5 s to 3.5 s. Grey dots: participants. Blue: mean over participants with 95 % bootstrap interval. Dashed line: chance, 25 %. The high-pass filter carries the response to the cue past 1.5 s, so `late` does not exclude the cue; about 3 % of a constant response is left at 2.5 s. `end` holds only 1 s of data, so chance there is weak evidence.

**artifact_controls.** Cued word/direction, classified while the participant was asked to say the word silently; band power + LR, `action` window, with other inputs. Grey dots: participants. Blue: mean over participants with 95 % bootstrap interval. Dashed line: chance, 25 %. `Eye direction` uses the signed EOG time course instead of band power. `EEG, no flagged` drops the trials that the dataset authors flagged for mouth EMG. If eye or mouth channels match EEG, the EEG score is not evidence of a brain signal. The eye channels are referenced to the earlobes and also hold some brain signal, so a match is a warning, not proof, of eye movement.

**transfer.** Exploratory. Models trained on the silent-speech task, tested on the held-out session's silent-speech trials and, without retraining, on its trials where the participant pictured the direction. Grey dots: participants. Blue: mean over participants with 95 % bootstrap interval. Dashed line: chance, 25 %. Transfer would point to direction, not speech.

**twin_sensitivity.** Cued word/direction, classified while the participant was asked to say the word silently; held-out person. The four participants (numbered) who share a word order with another one (the twin): trained on everybody else, without the twin, and without one other participant instead. Dashed line: chance, 25 %. Four people are too few to test.

**shuffled_labels.** Label-shuffle control: the whole training repeated on labels permuted within session. Grey dots: participants. Blue: mean over participants with 95 % bootstrap interval. Dashed line: chance, 25 %. Must be at chance.

**ablation.** Band power + LR with fewer electrodes. Grey dots: participants. Blue: mean over participants with 95 % bootstrap interval. Dashed line: chance, 25 %. Pronounced speech contains muscle activity, so its score is a check of the pipeline, not of brain signals.

**reliability.** Cued word/direction, classified while the participant was asked to say the word silently; pooled over participants and seeds. Points on the dashed line are well calibrated; dot area shows the share of trials. ECE: expected calibration error.

**example_trials.** Rule: the correct and the wrong test prediction with the highest class probability, among all silent-speech trials of band power + LR in the held-out-session split. Shown on the 8 electrodes proposed for the hardware; the model used all 128. Shaded: the `action` window. High confidence in the wrong trial shows that confidence alone is not evidence.
