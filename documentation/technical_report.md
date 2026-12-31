# Technical report

Research prototype. Not a medical device. Not evaluated for safety on people. 2026-12-30.

**In short.** Three standard models were tested on a public recording of ten people silently saying four words. None was
significantly better than guessing. The same code works on words said aloud, so the result is not a broken pipeline. An
8-channel battery-powered EEG board was designed to the stage of fabrication files; it has not been built.

## 1. Tools used

| Tool | Used for |
|---|---|
| `claude-eeg` skill, MNE-Python, SciPy | filtering, epoching, signal checks |
| scikit-learn, PyTorch, Braindecode | the three models |
| `kicad-schematic-layout`, `kicad-pcb-placement` skills, `kicad-cli`, KiCad 10.0.7 | schematic, board, checks, exports |
| Konnect MCP | read-only checks and part data |
| `kicad-skill` 0.13.1 | second opinion on the netlist |
| Fritzing MCP, Fritzing 0.9.4 | module wiring picture |
| `dataviz` skill, Streamlit | figures, replay demo |

Not used: Seeed's KiCad MCP server (duplicates Konnect and is left out of this project on purpose), PyTorch Lightning
(a plain training loop was enough), and Freerouting (its version needs a newer Java; a small router script was written).

## 2. Work by each agent

| Agent | Work |
|---|---|
| Lead | dataset choice, analysis plan and amendments, interfaces, faster network layers, running the inner-speech experiments, results text, this report |
| A, data | download, labels, three filter versions, signal figures, `dataset.md` |
| B, machine learning | models, splits, controls, evaluation code, figures, demo |
| C, electronics | parts, calculations, schematic, BOM, `hardware_design.md` |
| D, circuit board | placement, routing, checks, fabrication files, renders |
| E, Fritzing and documentation | wiring picture, system diagrams, `system_overview.md` |
| F, reviewer | four audits in `verification/`, `verification_report.md`; changed nothing it reviewed |

## 3. Dataset

OpenNeuro ds003626 v2.1.2, CC0: 10 people, 3 sessions each on one day, 128 EEG and 8 other channels, 1024 Hz; 1,128
spoken, 2,236 silent and 2,276 visualized trials; all 93 downloaded files match their checksums. The work found two
things not described in the paper as far as we could see: participants 05/09 and 04/06 share word orders, and the eye
electrodes appear to be swapped in some people. Check the literature before calling either new.

## 4. Results

Balanced accuracy in %, silent speech; guessing gives 25.

| Model | Same person, new session | New person | Spoken words, new session |
|---|---|---|---|
| Band power + logistic regression | 26.7 | 25.1 | 49.3 |
| EEGNet | 26.5 | 26.5 | 41.7 |
| EEG-TCNet | 25.2 | 25.7 | 42.9 |

The smallest corrected p-value for silent speech is 0.059. The spoken-word scores probably rest on muscle and eye
activity. One control failed: for new people the window *before* the cue scored 27.1 % (p = 0.008). No leak was found; it
is probably chance, but that is not proven.

## 5. Figures

All in `figures/ml/`, with captions: `model_comparison`, `confusion`, `window_controls`, `artifact_controls`,
`learning_curves`, `ablation`, `reliability` and others. Tables: `preliminary_results.md`.

## 6. Hardware

Ten electrode lines, each with ESD protection and 160 kilohm, into an ADS1299; an nRF52840 module sends data by Bluetooth;
one removable cell supplies it; no USB and no charger. 62 x 47 mm, four layers. Calculated: 0.48 uVrms noise, 17.7 h
run time. Priced parts cost about USD 152, of which USD 128 is the ADS1299; board, cable and assembly are not included.
Files: `hardware/kicad/`, `hardware/gerbers/`, `hardware/renders/`, `hardware/BOM.csv`, `hardware/fritzing/`.

## 7. Verification

92 automatic tests pass. The reviewer recomputed every score and found no leakage. DRC, unconnected items and parity are 0;
ERC has one explained error. The audits changed the work: they removed a rule that could have led to a false claim of
decoding, and added start-up protection to the board. Details: `verification_report.md`.

## 8. Limits and open issues

The main ones; the full list is in `limitations.md`.

- Each word was always cued by the same arrow, so speech cannot be separated from direction with this dataset.
- Ten people, one day each, standard models only: a weak effect could have been missed.
- The board is unmeasured. Its start-up margin (0.02 V in the worst case) and safety are open.
- No human expert has reviewed any of this.

## 9. Reproduce it

See `README.md`. Same computer, same seeds: identical predictions. Other computers were not tested.

## 10. What remains to be investigated

These are gaps, not a proposal; the choice of question is the student's.

- An experiment in which words have no direction, or cues vary, so that speech can be separated from cue and gaze.
- Recording eyes, face and throat muscles well enough to rule them out.
- Whether more data per person, over several days, changes the picture.
- Bench measurement of a built board: noise, start-up, fault currents, before any thought of wearing it.
- Firmware, a receiver, and only then live signals, with ethics approval and qualified supervision.
