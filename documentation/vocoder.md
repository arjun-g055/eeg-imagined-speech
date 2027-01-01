# Vocoder: application, protocol and decoder

Research prototype. Not a medical device. Not evaluated for safety on people.

Date: 2027-01-01. Vocoder replaces the earlier replay application. The earlier application is still available at `/archive`.

**No person used Vocoder. No amplifier was connected to it.** Simulated results show only that the software runs.

## 1. Run the application

```sh
uv sync --locked
uv run python -m src.vocoder.simulate_study   # optional: a complete simulated study of 8 people, about 10 minutes
uv run python -m src.vocoder.recorded         # optional: real EEG of 10 people; needs the ds003626 download of phase 1
uv run python -m app                          # then open http://127.0.0.1:8765
```

- Add `--port NUMBER` for a different port, and `--data FOLDER` for a different folder of studies.
- Open the participant screen from the link on the left. Put it on the display of the participant.
- The application accepts connections from this computer only.
- Studies are in `data/derived/vocoder/`. Git ignores this folder.
- Tests: `uv run pytest tests/test_vocoder.py tests/test_app.py`.

## 2. Recording modes

| Mode | Source of the signals | What a result means |
|---|---|---|
| Simulated EEG | A random generator with a small artificial word signal | The software runs. It tells nothing about people |
| Prerecorded real EEG | Public data set ds003626, 10 people | A test on real EEG with a different protocol. See section 6 |
| Live EEG acquisition | An amplifier that sends a Lab Streaming Layer stream | No result exists |

A coloured strip on each researcher page always shows the mode. The participant screen and the exported file also show it.
One decoder or one evaluation cannot mix modes.

## 3. Protocol

| Item | Value | Where to change it |
|---|---|---|
| Target word | Large, in the centre, 1.5 s | Study settings |
| Neutral screen | 2 to 4 s, random in each trial | `src/vocoder/protocol.py` |
| "+" and imagined speech | 5 s | Study settings |
| Rest | 4 s | Study settings |
| Participants | 8, in two equal random groups | Study settings |
| Calibration | 2 sessions on different days, 4 words, 40 trials for each word in a session | Words and trials: study settings. Sessions: `src/vocoder/protocol.py` |
| Training | 5 sessions, 2 words, 40 trials for each word in a session | Words and trials: study settings. Sessions: `src/vocoder/protocol.py` |
| Evaluation | 1 session, 2 words, 40 trials for each word, no feedback | `src/vocoder/protocol.py` |
| Cue-only trials | 10 for each word in calibration and evaluation, in separate blocks | Study settings |

- Each session has its own random word order. A word does not come more than three times in sequence.
- No shape and no flash is on the screen. All participant screens have the same background.
- Only the EEG of the five-second interval goes to the word classifier.
- In a cue-only block the participant sees the same screens and does not imagine the word.
- The application keeps a stopped recording apart and does not use it. It never replaces a recording.
- In live mode, the software refuses two calibration sessions on one day.

### Separation of the data

| Part | Use |
|---|---|
| Blocks 1 to 3 of calibration and training sessions | Selection, normalisation, artifact limits, training |
| Last block of these sessions, without feedback | Choice of the training step, temperature, thresholds, acceptance of updates |
| Evaluation session | The final test, one time. The code refuses it in all other steps |

## 4. Decoder

1. **Channels:** F7, FC5, T7, CP5, Fz, Cz, FC6, CP6 at 250 Hz.
2. **Filter:** causal Butterworth filter, 1 to 45 Hz. It keeps its state between samples, so real-time and stored signals give the same values.
3. **Eye correction:** regression with weights from calibration. Calibration also gives the limits for each artifact measure.
   The software rejects a window that is above a limit.
4. **Selection:** for each word pair, a simple classifier trains on one calibration session and is tested on the other, in both
   directions. The pair with the best worse direction is selected. The same score selects the electrodes (4 or more) and the band.
5. **Windows:** 250 samples, one each 250 ms. 250 ms is 62.5 samples, so the steps are 62 and 63 samples in turn.
6. **Network:** EEGNet for one person, in the Braindecode version, with two different settings: batch momentum 0.1 and the weight limit of the
   published last layer. We selected them on simulated data. Calibration data give the normalisation values.
7. **Evidence:** the mean of the calibrated probabilities of all accepted windows in this attempt.
8. **Speech:** the word is spoken when the mean is above the threshold, the last three windows agree, and the speech-intention classifier
   finds speech. After 5 s without these conditions there is no speech.
9. **Threshold:** the lowest value that gives 80 % correct words on validation trials, is better than a guess (p < 0.01) and speaks
   in 10 % or less of the rest trials and of the cue-only trials. If no value passes, the decoder never speaks.
10. **Updates:** after each training session the network continues its training with all earlier and new training blocks. The
    software accepts the new network only if the log loss falls and the balanced accuracy does not fall on validation trials. The next
    session cannot start before this step.

EOG and EMG channels do not enter the word classifier or the speech-intention classifier. They give the limits, the correction
and a control score.

## 5. Evaluation

| Comparison | First | Second | Score |
|---|---|---|---|
| Personalized and standard EEGNet | Selected electrodes and band, no updates | 8 electrodes, 1 to 45 Hz, no updates | All windows |
| EEGNet and FBCSP | Selected electrodes and band, no updates | 8 electrodes, nine bands | All windows |
| Updated and fixed network | After the last accepted update | After calibration | All windows |
| Adaptive and fixed duration | Adaptive stop | Decision at 5 s | At the decision |
| Neurofeedback and no feedback | Neurofeedback group | Control group | All windows |

- For each method the page shows balanced accuracy, latency, rejection rate, correct words each minute and unintended speech in rest.
- All methods use the same validation trials for their temperature and threshold.
- "All windows" is the mean over the five seconds. A score at the decision also depends on how early a method stops, so it does not
  compare networks correctly.
- Controls: words from EOG and EMG only, speech intention from EOG and EMG only, words in cue-only trials, and speech in
  cue-only trials.

## 6. Results

### Real EEG (prerecorded, 10 people)

**The decoder did not recognise imagined words.** Chance is 50 %. The evaluation session is session 3 of each person.

| Method | Balanced accuracy, all windows | 95 % interval | With shuffled words |
|---|---|---|---|
| Personalized EEGNet | 48.7 % | 43.0 to 54.7 % | 47.5 % |
| Standard EEGNet | 53.0 % | 49.7 to 56.4 % | 50.2 % |
| FBCSP | 54.2 % | 50.7 to 57.7 % | 49.6 % |

- No threshold passed validation for any person. Thus the decoder withheld each word, and the speech output stayed silent. This is the
  correct behaviour for a decoder at chance.
- Selection scores were 61 to 76 %, and the test was at chance. Selection scores are not results.
- The FBCSP interval is a little above chance. Do not use it as a finding. Earlier phases used these data, the test is one of many, and there is
  no correction.
- Words from EOG and EMG only: 48.1 %.
- **Speech intention: 58.5 % from EEG and 75.5 % from EOG and EMG only.** In these data, eye and muscle activity shows better than
  EEG when a person does the task. A speech-intention score from EEG thus needs this control.
- These data differ from the protocol: 2.5 s of imagined speech, an arrow as cue, three sessions on one day, no cue-only trials and no training
  sessions. Thus two comparisons are not possible: neurofeedback, and updated and fixed network.

Files: `results/vocoder/prerecorded.csv`, `results/vocoder/prerecorded_summary.json`.

### Simulated EEG (8 artificial people)

These numbers are a test of the software. Their size comes from the signal strength that we selected.

| Method | Balanced accuracy, all windows | Latency | Withheld |
|---|---|---|---|
| Personalized EEGNet, updated | 75 % | 2.2 s | 33 % |
| Personalized EEGNet, fixed | 72 % | 2.1 s | 47 % |
| Standard EEGNet | 74 % | 2.1 s | 49 % |
| FBCSP | 73 % | 2.5 s | 81 % |

- At the decision, adaptive decoding scored 70 % in 2.2 s. Fixed-duration decoding scored 75 % in 5 s.
- Continuous decoding without cues, 20 minutes and 100 imagined words for each artificial person: two decoders had no threshold and did not speak.
  The other six spoke 559 times for 600 words: 433 correct, 112 wrong and 14 during rest.
- The simulated neurofeedback group scored 11 points more than the control group (p = 0.46). The simulator gives the two groups the same
  signals. Thus this difference is chance only, and it shows how large a chance difference is with four people in each group.

## 7. Comparison with the requirements

| Requirement | State |
|---|---|
| Five sections, three recording modes, separate participant screen | Done |
| Word, neutral screen, "+", five seconds, rest. No shapes. Random order | Done, tested |
| Cue-only trials | Done, tested |
| 8 people, 2 calibration sessions, 4 words, selection of 2 words, electrodes and bands | Done in software |
| Separate training, validation and test data | Done, tested |
| Neurofeedback each 250 ms, control group, feedback-free evaluation | Done, tested. The bar shows the mean up to now, not one window |
| Result for each way of imagining | Done. Blocks are not random, so a difference can also come from time |
| Updates that must improve validation trials | Done, tested |
| Eight live signals, probabilities, confidence, threshold, time, state, earlier words | Done |
| Speech output | Done with the voices of the browser. The page shows if the browser did not speak |
| Artifact panel, limits, rejected windows, correction, artifact-only score | Done, tested |
| Five comparisons with five measures | Done, tested |
| Live acquisition | Software only. Tested with a test stream on one computer |

## 8. Choices that the brief did not fix

Examine these choices and change them if the proposal has different values.

- The words "yes", "no", "help" and "water" are examples.
- The word stays for 1.5 s and the rest is 4 s.
- Cue-only trials are in separate blocks, 10 for each word.
- One evaluation session comes after the training.
- The last block of each training session has no feedback, because it is validation data. Thus 30 of the 40 trials of a word can have feedback.
- "Standard EEGNet" is a network for the same person without selection of electrodes and bands.

## 9. Limits

- No person and no amplifier was tested. The 8-channel board is a design. Nobody built it.
- Live mode needs a reference for the ethics approval, consent and a safety examination of the hardware. The software
  records the answers. It cannot examine them.
- A loss of less than 0.1 s in a live stream is not found. Test this with the amplifier.
- Four people in each group can show only a very large effect. The intervals are too narrow with so few people.
- Five comparisons have no correction for multiple tests, and no comparison is the main one. Select the main comparison before the study.
- The validation trials also select the network, so validation scores are too high. They are not results.
- The unintended speech in rest on the evaluation page comes from the rest periods of trials. Continuous use was tested for 20 minutes for each
  artificial person, and not with real EEG.
- The screen changes when the computer draws the page. Nobody measured this delay with a light sensor.
- The artifact limits come from the person. If a person blinks in most windows, the limit for vertical eye movement becomes very high (1391 µV
  for one person in the real data). Then only the regression removes the blinks, and the software rejects almost no window.
- There is no mains filter. The 45 Hz limit decreases 50 and 60 Hz but does not remove it.

## 10. What changed

| Before | Now |
|---|---|
| "EEG Replay Bench", one replay page | Vocoder with five sections. The old page is at `/archive` |
| Geometric shapes as cues, in the phase 2 experiment | Written words. The old code stays in `src/neurofeedback/` for the record |
| Selection and decoders of phase 2 | `src/vocoder/`: one protocol, one signal path and one decoder for all modes |
| Practice session with artificial signals | Full study with calibration, training, updates and evaluation |

Two separate audits examined the method and the software. They found these faults, which we corrected before the results in section 6:

- The control with shuffled words used the true words for two of the methods.
- The comparison of networks used the score at the decision.
- A researcher could change the random group of a person.
- An error in a session lost the recording.
- A lost live signal gave no warning.
- With two researcher pages open, each word was spoken two times.

A later check found one more fault, which we corrected: after a long artifact, old values could start an attempt during rest.

Screenshots, all with simulated EEG: `figures/vocoder/` (`calibration.png`, `neurofeedback.png`, `realtime.png`, `evaluation.png`, `participant.png`).

Code: `src/vocoder/`, `app/server.py`, `app/static/`. Tests: `tests/test_vocoder.py`.
