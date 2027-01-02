# System overview

**Research prototype. Not a medical device. Not evaluated for safety on people.**

The project has two parts that are not connected to each other:

1. **Software that runs on recorded data.** It takes a public EEG dataset, prepares the signals, trains baseline models
   to tell four cued words apart, and tests them. A demo replays one recording as if it were a live stream.
2. **A paper design for an 8-channel EEG board.** It has a schematic, a circuit board layout and calculations. It has
   not been built, measured or connected to anyone.

No result in this repository comes from the board. The decoding results are in `preliminary_results.md`: no model
classified silently said words significantly better than guessing.

![End-to-end diagram](figures/end_to_end.png)

## Status on 2026-12-30

| Part | Run on recorded data | Designed, not built | Not started |
|---|---|---|---|
| Dataset checks and preprocessing | yes: 10 participants, 30 sessions | | |
| Decoding of words said aloud (positive control) | yes: three models, two kinds of split | | |
| Decoding of silently said words, with its controls | yes: three models, two kinds of split, all planned controls | | |
| Replay demo | yes: words said aloud and silently, participant 1 | | |
| Schematic, circuit board, parts list | | yes | |
| Electrode cable and cap | | | yes |
| Board firmware | | register settings only | code |
| Receiver software and live decoding | | | yes |
| Assembly and bench measurement | | | yes |
| Safety review, ethics approval, recording from people | | | yes |

## Software

| Step | What it does | Where |
|---|---|---|
| Dataset | OpenNeuro ds003626: 10 people, 3 sessions each, 128 EEG channels at 1024 Hz | `dataset.md` |
| Preprocessing | Earlobe reference, 0.5-40 Hz filter, 50 Hz notch, 128 Hz | `src/preprocessing/` |
| Models | Band power with logistic regression; two small neural networks, EEGNet and EEG-TCNet | `src/models/` |
| Evaluation | Test on a session, or on a person, that was not used for training | `src/training/`, `src/evaluation/` |
| Replay demo | Plays back a stored recording through a filter that uses past samples only, then a classifier | `demo/` |

The demo classifier is trained separately from the evaluated models, on participant 1 only. The demo shows how a
stream would be processed. It is not live EEG, and it does not turn brain activity into speech.

The dataset has a limit that no processing removes: each word was always cued by the same arrow direction. A score above
chance can therefore reflect the direction and not speech. The controls and the allowed wording are in `methodology.md`.

## Hardware

![Hardware block diagram](figures/hardware_block_diagram.png)

Ten electrode lines (eight channels, a reference and a bias) enter through ESD clamps and series resistors. An ADS1299
converts them, and an nRF52840 module would send the samples by Bluetooth. One removable battery cell supplies
everything. There is no USB port or charger on the board.

Revision B adds eight lines on a second connector: two EOG pairs and two facial EMG pairs. An ADS1299-4 converts them at the same time as
the EEG. They only monitor artifacts. The block diagram above shows revision A.

- `hardware/kicad/` holds the authoritative circuit. `hardware_design.md` gives the reasons, calculations and open issues.
- `hardware/fritzing/eeg_afe8_modules.fzz` shows the same circuit as six modules, for reading only. `check_modules.py`
  compares it with the KiCad netlist.

The checks so far are design-rule checks and calculations. They show that the files agree with each other. They do not
show that the circuit works or is safe.

## How the hardware specification follows from the decoding pipeline

| Pipeline choice | Hardware consequence |
|---|---|
| The smallest electrode set in the planned ablation has 8 sites, chosen by position and not by score: F7, FC5, T7, CP5, Fz, Cz, FC6, CP6 | Eight EEG channels, so one ADS1299 is enough for the EEG. Channels 1 to 8 follow this order. |
| Models use 0.5-40 Hz | The input filter must leave this band almost untouched and block interference far above it. |
| Models use 128 samples/s | 250 samples/s is the lowest rate the ADS1299 offers and is above 128. Software must resample. |
| EEG is a few microvolts | Calculated noise is 0.48 uVrms in 0.5-40 Hz, without the electrodes. |
| Earlobe reference | One electrode on the right earlobe. |
| The demo filter uses past samples only | The same kind of filter could run on live samples. |

What does **not** match yet, and would have to be solved before any model could be used with the board:

- **Reference.** The dataset uses the mean of both earlobes; the board uses the right one only.
- **Channels.** The main models use 128 channels. A model for the board must be trained on the 8 sites alone.
- **Sampling.** The demo filter takes 1024 samples/s. It needs a version for 250 samples/s.
- **Mains interference.** The dataset needs a 50 Hz notch. A recording in a 60 Hz country needs a 60 Hz notch.
- **Converter roll-off.** The ADS1299's own digital filter weakens 40 Hz by about 1.1 dB (calculated from equation 7 of its
  datasheet at 250 samples/s). The droop figure in `hardware_design.md` covers the input filter only.
- **People and equipment.** A model trained on this dataset has not been tested on other equipment or on new recordings.
