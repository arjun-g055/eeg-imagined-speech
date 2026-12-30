# Signal figures

Research prototype. Not a medical device. Data: OpenNeuro ds003626 v2.1.2. Written by `uv run python -m src.evaluation.signal_figures`; each figure also exists as SVG.

## Raw multichannel recording

![Raw multichannel recording](01_raw_multichannel.png)

13.5 s of participant sub-01, session 3, run 2 (inner speech). Black: 16 of the 128 EEG electrodes, labelled with the nearest 10-10 position and the BioSemi name. Purple: eye and mouth electrodes. Signals are referenced to the mean of the two earlobes; a straight line is subtracted from each channel for display; no filter is applied. Vertical lines are the recorded triggers. Large deflections shared by the frontal and eye channels are blinks. FC5 (D10) is a noisy contact in this recording: such channels are kept, not repaired.

## Before and after filtering

![Before and after filtering](02_filtering.png)

Participant sub-01, session 3. (a) The same 6 s at electrode Oz before and after each filter; the causal filter delays the signal. (b) Power spectra over the whole recording. The peak at 50 Hz is mains interference and is removed by the notch. (c) Gain of the causal filter before decimation: at and above 64 Hz, which would fold back into the 128 Hz signal, it is -60 dB or lower.

## Electrode positions and montages

![Electrode positions and montages](03_electrodes.png)

Top view of the head, nose up. Grey: the 128 BioSemi electrodes. Blue: the nested subsets used for the electrode ablation, named by the nearest 10-10 position (and BioSemi name for 16 and 8). The circle lies 90 degrees from the top of the head. The subsets were chosen by position, before any decoding. Positions are the MNE biosemi128 template, not measured on the participants.

## Power spectra by condition

![Power spectra by condition](04_psd_conditions.png)

Mean over 10 participants of the log power spectrum in the action window (1.0–3.5 s after concentration onset); bands are the standard error between participants. The gap at 50 Hz is where mains was filtered out. Pronounced speech has more power below about 5 Hz and above about 20 Hz, most of all at the mouth. That is the pattern of face movement and muscle activity, not evidence of speech in the brain signal. The three conditions were recorded in separate runs in a fixed order, so time on task also differs between them.

## Band power over the scalp

![Band power over the scalp](05_topographies.png)

Mean over 10 participants, action window, earlobe reference. Top: power in inner speech, each band on its own scale. Middle and bottom: difference between conditions; blue means less power in inner speech, red more, and colour ranges differ between maps. Differences at the edge of the map in beta and low gamma are where face and neck muscles are recorded.

## Trial and session structure

![Trial and session structure](06_trial_structure.png)

(a) Trial timeline from the recorded triggers: medians over 5640 trials; range: cue 0.532–0.566 s; action 1.066–1.116 s; relax 3.600–3.666 s; rest 4.633–4.717 s. The next trial starts 6.18 s or more after the previous one. Black bars are the analysis windows of the plan, which used the nominal times 0.5, 1.0 and 3.5 s, so window action still includes the end of the triangle. (b) Order of words and conditions in one session. Conditions are blocked by run; words are mixed within each run.

## Evoked response per word, inner speech

![Evoked response per word, inner speech](07_class_evoked.png)

Mean over 10 participants, inner-speech runs, time 0 = cue trigger, baseline −0.2 to 0 s, 20 Hz low-pass for display, earlobe reference, no trials dropped. Grey: triangle on screen. Bands: within-participant standard error. The word is shown by a triangle that points in its direction, so any difference between words can come from the picture, from eye movement or from planning. It cannot be read as speech-specific.

## Band power per word, inner speech

![Band power per word, inner speech](08_class_bandpower.png)

Action window (1.0–3.5 s), mean over 10 participants with 95 % within-participant intervals, not corrected for the 80 comparisons shown. Bands in Hz. Differences between words are a fraction of a decibel. The figure is descriptive: it does not test decoding, and a difference would not be speech-specific, because the cue and eye movements also differ between words.

## Eye movement and cue direction

![Eye movement and cue direction](09_eye_movements.png)

Mean over 10 participants, baseline −0.2 to 0 s, 20 Hz low-pass, no trials dropped; bands: within-participant standard error. Positive is gaze to the right (top) or up, or a blink (bottom). The eye electrodes are not wired alike in every participant, so their sign was corrected without using word labels (documentation/dataset.md). Difference right − left cue in the horizontal channel, mean ± standard error (cue: 0.2–0.55 s after the cue; action: 0.55–2.9 s): pronounced, cue: +3.1 ± 1.9 µV (6 of 10 participants positive); pronounced, action: +1.1 ± 1.2 µV (5 of 10 participants positive); inner, cue: +2.7 ± 1.2 µV (8 of 10 participants positive); inner, action: +2.3 ± 1.1 µV (7 of 10 participants positive); visualized, cue: +0.9 ± 0.8 µV (8 of 10 participants positive); visualized, action: +3.4 ± 1.5 µV (10 of 10 participants positive). Difference up − down cue in the vertical channel: pronounced, cue: -4.6 ± 4.0 µV (3 of 10); pronounced, action: +5.6 ± 4.0 µV (7 of 10); inner, cue: +2.2 ± 1.6 µV (7 of 10); inner, action: +0.2 ± 3.1 µV (6 of 10); visualized, cue: -2.1 ± 2.4 µV (4 of 10); visualized, action: +1.1 ± 2.3 µV (6 of 10). A difference means that gaze carries information about the word, which a decoder could use without any speech signal. The 0.5 Hz high-pass filter makes a held gaze position decay, so sustained gaze is under-estimated.

## Muscle activity in pronounced and silent conditions

![Muscle activity in pronounced and silent conditions](10_muscle_activity.png)

(a) Power at the mouth electrodes EXG7 and EXG8, mean over 10 participants and standard error. (b) Scalp map of the difference in 60–95 Hz power in the action window. (c–e) Change from the 0.45 s before the cue to the action period per word; grey: participants, coloured: mean; the vertical scales differ. Mean change over words: pronounced +7.9 dB; inner -0.3 dB; visualized -0.1 dB. In inner speech the change is positive in 2 of 10 participants. Low mouth activity in inner speech does not exclude small movements of the tongue or throat, which were not recorded.
