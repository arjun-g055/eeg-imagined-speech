# EEG inner-speech decoding: preliminary study and acquisition-board design

Research prototype. Not a medical device. Not evaluated for safety on people.

Project by Arjun Gulati. Built and checked with AI coding tools under the author's direction.

Preliminary work for a research proposal. It asks two narrow questions:

1. Can standard baseline models tell which of four words a person silently says, from scalp EEG in a public dataset,
   better than chance, and can cues, eye movement or muscle activity explain the score?
2. What would a low-cost, battery-powered 8-channel board for this kind of recording look like?

It does **not** restore speech, decode free speech, or record live EEG. The board is a design on paper.

## Status

| Part | State | Where |
|---|---|---|
| Dataset (OpenNeuro ds003626, 10 people, 5,640 trials) | downloaded, checked, audited | `documentation/dataset.md` |
| Analysis plan and its dated amendments | fixed before the inner-speech runs, except one exploratory amendment (13) made after them | `documentation/methodology.md` |
| Spoken-word runs (positive control) | done | `results/summary.csv` |
| Inner-speech runs | done: **not significantly better than guessing** | `documentation/preliminary_results.md` |
| Replay demo | works; the silent-speech model is at chance, and the page says so | `demo/` |
| Schematic | audited separately, corrected | `documentation/hardware_design.md`, `verification/schematic_audit.md` |
| Circuit board | passes DRC and parity; reviewed separately, open points listed | `hardware/kicad/`, `hardware/renders/`, `verification/board_audit.md` |
| Fritzing wiring picture | matches the schematic netlist | `hardware/fritzing/` |
| Wearable cap, electrode holders and enclosure | CAD design and renders only; nothing built | `hardware/mechanical/mechanical_design.md` |
| Limits of all of this | | `documentation/limitations.md` |

Start with `documentation/technical_report.md`, then `documentation/system_overview.md`. `documentation/figures/end_to_end.png` shows what runs and what is only
proposed.

## Vocoder: the application for the proposed experiment

Vocoder runs the complete proposed protocol: calibration, neurofeedback training, feedback-free evaluation and real-time decoding with speech
output. It has three labelled modes: simulated EEG, prerecorded real EEG and live EEG acquisition.
**No person used it, and no amplifier was connected to it.** Simulated results show only that the software runs.

```sh
uv run python -m src.vocoder.simulate_study   # optional: a complete simulated study, about 10 minutes
uv run python -m app                          # http://127.0.0.1:8765
```

![Real-time decoding of simulated EEG](figures/vocoder/realtime.png)

Protocol, decoder, results, limits and choices: `documentation/vocoder.md`. Code: `src/vocoder/` and `app/`.

## Phase 4: wide search and sealed test

Phase 4 (2026-12-31) tried classical, deep, self-supervised and neuroscience-based decoders of imagined words, and logged each attempt.
One final method had one test on sealed data. **It did not decode imagined words significantly above chance.**

| Test of the final method | Accuracy | Chance |
|---|---|---|
| Imagined words, sealed: 12 people, 5 Arabic words | 20.4 % | 20 % |
| Imagined words, sealed: 6 people, 5 colour words | 22.7 % | 20 % |
| The same 6 people, whispered and spoken (muscles can help) | 44.1 and 61.7 % | 20 % |

Report: `documentation/phase4/findings.md`. Plan with its amendments: `documentation/phase4/plan.md`. Log: `results/phase4/experiments.csv`.
Code: `src/phase4/`.

## Phase 3: tests of the fixed method

Phase 3 (2026-12-31) froze the method of phase 2 and tested it on data that nobody had used in this project.

| Test | Approach | Simple band power decoder | Chance |
|---|---|---|---|
| Imagined movement, new day, 9 people (**not speech**) | **82.4 %** | 69.8 % | 50 % |
| Imagined words, 15 people, untouched data | 48.5 % | 51.4 % | 50 % |

The method is better than a simple decoder when the EEG has a known signal, but not better than a CSP decoder (80.3 %). It does not
decode words from the public data. Report:
`documentation/phase3/findings.md`. Plan with one correction: `documentation/phase3/plan.md`. Repeat the tests with
`uv run python -m src.preprocessing.nemar nm000258 nm000139`, then `src.evaluation.phase3_test run` and
`src.evaluation.phase3_control`. These two stop if a result file exists.

## Phase 2: personal decoding and evidence accumulation

Phase 2 (2026-12-31) adds two public data sets, personal selection of words and electrodes, evidence accumulation, a replay
application and neurofeedback software. **None of the 14 planned tests is significant. The result is inconclusive.**

| Part | State | Where |
|---|---|---|
| Short report for the application | done | `MIT_THINK_PRELIMINARY_PROGRESS.md` |
| Plan, amendments, corrections | fixed before the scores, with dated changes | `documentation/phase2/plan.md` |
| Findings and limits | done | `documentation/phase2/findings.md`, `documentation/phase2/limitations.md` |
| Data sets nm000113 and nm000174 | downloaded and checked. nm000113: the official split leaks | `documentation/phase2/datasets.md` |
| Decoding and evidence accumulation | done | `src/decoding/`, `src/evidence/`, `results/phase2/` |
| Replay application | works with recorded data only. Now at `/archive` in Vocoder | `app/archive.py`, `src/streaming/` |
| Neurofeedback software | works with artificial signals only | `src/neurofeedback/`, `documentation/phase2/neurofeedback_protocol.md` |
| Separate audit | no leak and no wrong score found | `verification/phase2/audit.md` |

```sh
uv run python -m src.preprocessing.nemar        # downloads 3 GB and compares the checksums
uv run python -m src.preprocessing.cue_groups   # finds the repetitions of each cue in nm000113
uv run python -m src.preprocessing.unified      # builds the cache
zsh experiments/phase2/run_decoding.sh          # all decoding results
uv run python -m src.evidence.run default       # evidence accumulation
uv run python -m src.evidence.run personalised  # the same with the personal configuration
uv run python -m src.evaluation.confirm_phase2  # the 14 planned tests
uv run python -m app                            # Vocoder; the replay application is at http://127.0.0.1:8765/archive
```

nm000174 has the licence CC-BY-NC-ND. Its signals, and models trained on it, stay out of Git.

## Reproduce the analysis (phase 1)

Needs macOS or Linux, [uv](https://docs.astral.sh/uv/), about 25 GB of disk and an internet connection. Training was
run on an Apple M4 GPU (MPS).

```sh
uv sync --locked
uv run python -m src.preprocessing.download   # 19.6 GB, resumes, checks every file
uv run python -m src.preprocessing.build      # filters and cuts all trials
uv run pytest
zsh experiments/reproduce.sh pronounced       # spoken-word control
zsh experiments/reproduce.sh primary          # inner speech, the planned main analysis
zsh experiments/reproduce.sh controls         # shuffles, time windows, eyes, muscles, fewer electrodes
uv run streamlit run demo/app.py              # recorded-data replay
```

Finished runs are skipped, so any stage can be stopped and started again. Each run saves its settings, split, seeds,
package versions, device and git commit in `experiments/`, and every prediction in `results/predictions/`.

## Reproduce the hardware files

Needs KiCad 10.0.7. The files are generated: change the scripts, not the drawings.

```sh
uv run python hardware/kicad/gen_schematic.py     # schematic
uv run python hardware/kicad/check_netlist.py     # compare with the datasheet-based netlist
uv run python hardware/calculations.py            # noise, fault currents, battery life
/Applications/KiCad10.0.7.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3 hardware/kicad/gen_pcb.py
uv run python hardware/kicad/export_pcb.py        # checks, Gerbers, renders
```

Running `gen_schematic.py` can rewrite the project file; run `gen_pcb.py` after it to restore the board settings.

**Do not build this board and connect it to a person** without review and measurement by a qualified person.


## Data and licence

No recording is stored in this repository. The scripts download the data from the sources.

| Data set | Licence | Source | First author |
|---|---|---|---|
| ds003626, Inner Speech | CC0 | doi:10.18112/openneuro.ds003626.v2.1.2, doi:10.1038/s41597-022-01147-2 | Nieto |
| ds005262, ArEEG | CC0 | doi:10.18112/openneuro.ds005262.v1.0.1, doi:10.1038/s41597-025-05387-w | Metwalli |
| ds007591, speech decoding with 128 channels | CC0 | doi:10.18112/openneuro.ds007591.v1.0.3 | Sato |
| ds006465, 3M-CPSEED (examined, not decoded) | CC0 | doi:10.18112/openneuro.ds006465.v2.0.0 | Ma |
| nm000113, 2020 BCI competition, track 3 | CC-BY-4.0 | doi:10.82901/nemar.nm000113 | Jeong |
| nm001812, spoken and imagined speech | CC-BY-4.0 | doi:10.82901/nemar.nm001812 | Rekrut |
| nm000139, BNCI 2014-001 imagined movement | CC-BY-ND-4.0 | doi:10.82901/nemar.nm000139 | Tangermann |
| nm000174, imagined speech, two paradigms | CC-BY-NC-ND-4.0 | doi:10.82901/nemar.nm000174 | Aguilera-Rodriguez |
| nm000258, Spanish words, 6 electrodes | see the source | NEMAR nm000258 | Pressel Coretto |

We use these data for analysis only. The authors of the data do not endorse this work.

## Public copy

The public repository is a filtered copy of the private one:

- It has no output for single trials of nm000174 (`results/phase2/**/*agu_*`), because of the licence of these data. Summary scores stay.
- It has no settings and helper scripts of the development computer. `hardware/kicad/gen_*.py` need two of these scripts
  (`kicad-pcb-placement` and `kicad-schematic-layout`), which other authors wrote.
- The commit identifiers are thus different. `documentation/commit_map.tsv` gives the private identifier for each public one, because
  the plans and result files use the private identifiers. The dates and the order of the commits are not changed.

No licence is given for the code, the text and the hardware files yet.
