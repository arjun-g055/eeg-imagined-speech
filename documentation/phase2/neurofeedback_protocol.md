# Neurofeedback study: protocol draft

Research prototype. Not a medical device. Not evaluated for safety on people.

**A newer protocol exists (2027-01-01): `documentation/vocoder.md`. It uses written words and not shapes. This draft stays for the record.**

Status on 2026-12-31: this is a draft. No person did this protocol. No ethics committee examined it.
The software runs only with synthetic signals. A simulated session shows that the software runs. It shows nothing about
people. We do not claim that neurofeedback works.

## 1. Research question

Does feedback from a word decoder change how well a decoder separates two imagined words?
The comparison is ordinary practice for the same time without feedback.

The cue must not explain the score. Thus the test uses cue symbols that the participant did not see before.

## 2. What must happen first

Do these steps in this order. Do not recruit a participant before step 6 is complete.

1. Find a decoder that scores above chance on held-out data when the cue does not carry the word.
2. Stop here if no decoder does this. Feedback from a decoder at chance is random feedback.
3. Name a qualified supervisor who is responsible for the study.
4. Get approval from an ethics committee for the full protocol, and for the sham condition separately.
5. Use a commercial EEG amplifier that a qualified person approved for use on people. Do not use the board in this
   repository.
6. Record the final version of this protocol in a public register.
7. Test the timing of the screen, the triggers and the feedback with a photodiode.
8. Do a small pilot study to measure the values that section 7 assumes.

## 3. Conditions

| Condition | What the participant sees in the imagery period |
|---|---|
| Feedback | A disc whose size shows the probability of the correct word |
| Practice | The same white ring, without a disc |
| Sham (optional) | The disc from the session of a different participant (yoked) |

- Practice is the primary control condition.
- Sham feedback deceives the participant. It needs approval from an ethics committee and a debriefing.
- The software refuses the sham condition until the operator confirms this note.
- Practice, feedback and sham have the same number of trials and the same trial timing.

The classifier has two modes:

- Static: the classifier learns from the calibration trials only.
- Adaptive: the classifier also learns from finished training trials. The operator sets the number of trials between
  updates, and the number of trials that the classifier keeps.

An update uses only labelled trials that are complete. The software predicts each trial before it learns from that
trial. Test trials never train the classifier. Use one mode for all participants in the confirmatory study.

## 4. Randomisation

- A computer assigns each participant to a group. It uses blocks of random size, and stratifies by the baseline score.
- A person who does not test participants keeps the assignment list.
- One seed makes each trial schedule. Record the seed.
- Each symbol set has one mapping to the words in each block. The mapping changes in each block.
- In each phase, each symbol stands for each word in the same number of trials. Thus a symbol does not predict a word.
- The delay from cue to go signal is 0.5, 1.0, 1.5 or 2.0 s. Each word has each delay in the same number of trials.
- The test phase uses a new symbol set. No earlier phase shows these symbols.

The tests in `tests/test_neurofeedback.py` check this balance for 20 seeds.

## 5. Trial timing

| Step | Time | Screen |
|---|---|---|
| Block start | 3 s | The symbols and their words |
| Cue | 1.0 s | One symbol, no word |
| Delay | 0.5 to 2.0 s, random | A small cross |
| Go signal | 0 s | One white ring, the same for all words |
| Imagery | 3 s (can be set from 1.5 to 10 s) | The ring, with or without the disc |
| Rest | 1.5 s | Empty |

The disc starts 1 s after the go signal, because the decoder needs 1 s of signal. It changes every 0.25 s.

A session has three phases:

1. Calibration: 4 blocks without feedback.
2. Training: 4 blocks for each cycle, with the assigned condition.
3. Test: 2 blocks with new symbols and without feedback, for all groups.

## 6. Control trials and control channels

- Cue-only trials show the symbol, but no go signal. Tell the participant to imagine the word only after the go signal.
- The decoder must stay at chance in cue-only trials. A higher score shows that the cue or early imagery carries the word.
- Record eye channels (EOG) and muscle channels (EMG). They never enter the feedback decoder. The software refuses them.
- A separate classifier uses only EOG and EMG. If it scores above chance, eye or muscle activity can explain the result.
- A second person examines video of the face for speech movement in a random sample of trials.

These controls make some explanations less probable. They do not prove that a score comes from imagined speech.

## 7. Number of participants

`uv run python -m src.neurofeedback.power` simulates the study 4000 times for each cell. The table shows power, which is
the part of the simulated studies with p < 0.05.

| True gain of feedback over practice | 12 per group | 20 per group | 30 per group | 40 per group | 60 per group |
|---|---|---|---|---|---|
| 0 points | 0.05 | 0.05 | 0.05 | 0.05 | 0.06 |
| 3 points | 0.20 | 0.28 | 0.36 | 0.45 | 0.61 |
| 5 points | 0.38 | 0.55 | 0.70 | 0.80 | 0.93 |
| 8 points | 0.69 | 0.88 | 0.96 | 0.99 | 1.00 |

These are the assumptions. We did not measure them:

- the mean baseline accuracy is 55 %, with a standard deviation of 6 points between people;
- the gain has a standard deviation of 6 points between people;
- each person has 96 test trials before training and 96 after training;
- the trials are independent;
- no person leaves the study.

If the assumptions are correct, 40 people in each group give 80 % power for a gain of 5 points. Recruit more people to
replace those who leave. Do the simulation again with values from the pilot study. Correlated trials decrease the power.

One simulated session here has 16 test trials with the default settings. The real study needs more test blocks.

## 8. Primary outcome

The primary outcome is the balanced accuracy in the test phase after training, with new symbols and without feedback.
A static decoder from the calibration data of that day gives this score. The participant is the statistical unit.

Secondary outcomes are exploratory: accuracy in the training phase, change in band power, and the opinion of the
participant about effort.

## 9. Analysis

1. Exclude data only by the rules in the registered protocol. Do not look at the groups before this step.
2. Compare feedback with practice in a linear model of the final score. Put the baseline score in the model.
3. Use a one-sided test with a limit of 0.05 for this one comparison.
4. Report the difference with its 95 % confidence interval, and show each participant.
5. Report the cue-only score, the EOG and EMG score, and the score with new symbols next to the primary result.
6. Shuffle the words between trials and do the analysis again. The score must fall to chance.
7. Report sham against practice as exploratory, unless the study has power for it.
8. Report all sessions, also the failed sessions.

If a control scores as high as the decoder, do not say that the decoder reads imagined speech.

## 10. Stopping rules

- Stop the session immediately if the participant asks. The participant does not give a reason.
- Stop the session if the participant has pain, a skin reaction, dizziness or distress.
- Stop the session if the equipment or the timing fails. Record the fault.
- Stop the study if the ethics committee or the supervisor tells you to stop.
- Do not stop the study early because of a good result. This protocol has no interim test of the primary outcome.

## 11. Safety, ethics approval and supervision

- An ethics committee must approve the study before the first participant.
- Each participant must read the information and give written consent. A participant can leave at any time.
- A trained person must be in the room during each session. The supervisor must be available.
- The amplifier must have certified isolation or battery operation. Do not connect mains-powered equipment to a person.
- Ask about epilepsy, skin conditions and implanted devices before a session. The ethics committee sets the exclusions.
- Limit a session to the time that the ethics committee approves. Give a rest between blocks.
- Tell participants that this is research and not a treatment. Do not promise a benefit.
- Debrief each participant in the sham condition. Let the participant withdraw the data after the debriefing.
- Keep identity data apart from EEG data. Do not put identity data in git, prompts or online tools.

## 12. Software limits

- The software makes synthetic signals. It does not connect to an amplifier for neurofeedback.
- The configuration rejects a session that is not a simulation. File names, logs and the page show "simulation".
- The synthetic word effect is the same in all conditions. Thus a simulation cannot show a benefit of feedback.
- The software does not do the group assignment, the video examination or the group analysis.
