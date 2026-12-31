# Verification report

Research prototype. Not a medical device. Not evaluated for safety on people. Date: 2026-12-30.

**Who did this.** The reviewer was an AI agent (Claude), not a human expert. It did not write the work it reviewed and
only reported findings; other agents fixed them. But it is the same kind of system as the authors and can share their
blind spots. No engineer, neuroscientist or statistician has checked anything here.

**Result.** The software and its results pass. The hardware design passes as a paper design, with points to settle
before anyone orders a board. Nothing was built or measured. "Verified" below means that files, calculations and
datasheets agree, not that the board works or is safe.

## Software and results

| What | How it was checked | Outcome |
|---|---|---|
| Labels and trial times | Triggers read again from the raw recordings with separate code | Agree |
| Filters | Test pulses; the filter for the pre-cue control uses past samples only | Correct |
| No shared data between training and test | Trial lists of all 77 runs compared with the trial table | 0 faults |
| Order of work | Commit stored with every run | All inner-speech runs came after the plan was final |
| Scores, intervals, p-values | Recomputed from the predictions with separate code: 80 files, 91 table cells | All agree; one rounding slip elsewhere (a median of 20.5 printed as 20) |
| Stored networks | Four loaded and run again | Same predictions |
| Repeatability | Two silent-speech and two spoken-word band-power runs in full, and three network fits | Same predictions, on the same computer |
| Replay demo | Whole recording streamed and compared with offline results; model trained again without the replayed session | Same; the session was held out, and the page says that the confidence values mean nothing |
| Automatic tests | Whole suite | 92 passed |

**The main conclusion is supported: no model classified silently spoken words significantly better than guessing.** The
smallest corrected p-value is 0.059. A dummy that guesses at random scored 26.1 % in one of the two tests, so scores of
26-27 % mean nothing here.

## Hardware

| What | How it was checked | Outcome |
|---|---|---|
| Chip pins | 164 pins compared with tables written from the datasheets | All agree |
| Board against schematic | All 359 pads compared; KiCad's rule check run again | All agree; 0 violations |
| Electrode and battery copper kept apart | Distance measured with separate code; the 2.0 mm rule broken on purpose for all 88 net pairs | 18.1 mm; every case reported |
| Noise, fault currents, battery life | Calculated again | Agree, or differences stated in the audits |
| Part outlines | Pads of the main chips, connectors, switch and D5 compared with drawings | Usable; the pads of J3 are shorter than Samtec advises |
| Factory files | Exported again and compared; parts lists compared; LCSC stock looked up | Same as the board |
| Fritzing picture | Connections compared with the netlist | Agree |

ERC shows one error. It is explained in `hardware_design.md` and harmless.

## What failed and was fixed

- **A rule that could have produced a false claim.** The plan would have allowed "possible inner-speech decoding" if a
  later time window scored above chance. A simulation showed that the filter carries the response to the triangle into
  that window. The rule was withdrawn before any inner-speech run, and a later window was added.
- **Wording.** Each word always came with the same arrow. The plan now says that no score can separate silent speech from
  remembering a direction.
- **Uncommitted code.** It was committed before the inner-speech runs.
- **Weak spots in the leakage check.** It accepted five kinds of faulty split. None occurred in the real data; the check was
  extended.
- **Start-up voltage** at the ADC's negative supply came close to its limit. A larger capacitor and a diode were added.
- **Electrode-to-battery spacing** had no number. It is now a 2.0 mm rule that KiCad enforces.
- **Parts out of stock, floating digital inputs, a capacitor sensitive to vibration.** Replaced or corrected.

## What is unresolved

- **The pre-cue control failed for new people**: 27.1 %, p = 0.008, where only chance was expected. The review looked for
  overlap with earlier trials, responses to the previous word, drift, shared word orders and filter errors, and found no
  leak. The effect does not repeat in other trials or with another model, and it changes with small changes in
  training. It is probably chance, but the cause is not proven.
- **Speech and direction cannot be separated** with this dataset, whatever the model.
- **A weak effect could have been missed** with ten people.
- **Start-up margin.** If the negative supply never starts, the calculation gives +0.18 V against a limit of +0.2 V, and it
  may be worse in the cold. Only a measurement can settle this.
- **Single faults.** Battery voltage on electrode-side copper would give 87-90 uA, above the project's 50 uA comparison value.
  Only spacing prevents it.
- **Before ordering a board:** part rotations in the placement file are uncorrected, 22 parts have no printed name, and no
  enclosure is specified.

## What no one checked

- Anything physical: noise, ripple, heat, radio, battery life, electrode currents.
- Electrical safety, by a qualified person, against current standards. The 50 uA figure comes from an excerpt of a 2005 edition.
- Firmware and receiver software, which do not exist.
- Circuit simulation (SPICE).
- Pads of the ordinary resistors and capacitors, the fuse, the transistor and the LED against their own datasheets.
- Whether participants really said the words silently.
- Whether other models or settings would do better, and whether results repeat on another computer.
- Three of the 13 result figures were compared with the data; the others were not.

Details, evidence and scripts: `verification/data_audit.md`, `results_audit.md`, `schematic_audit.md`, `board_audit.md` and the
`check_*.py` files beside them.
