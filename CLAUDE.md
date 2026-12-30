# EEG imagined-speech recognition and biomedical PCB design

Research prototype. Not a medical device.

## Commands

- `uv run <cmd>` for all Python; `uv add <pkg>` for dependencies. Never `pip`, and never a system Python (several on
  this Mac are x86_64).
- `uv run pytest` runs the toolchain smoke tests.
- KiCad scripts that import `pcbnew` need KiCad's own interpreter, not the venv:
  `/Applications/KiCad10.0.7.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3`.
  Skill docs name `/Applications/KiCad/KiCad.app`, which no longer exists here; substitute the 10.0.7 path.
  The `wxApp` assert that `pcbnew` prints on import is harmless.

## Which tool to use

| Task | Use |
|---|---|
| EEG preprocessing, decoding, evaluation | `claude-eeg` skill: open only the reference file it points to |
| BIDS layout, metadata, validation | `bids` skill |
| ECG, EDA, EMG, respiration, PPG | `neurokit2` skill. Its scripts require 0.2.13 and the project has 0.3.0: run them with `uv run --with neurokit2==0.2.13 python ...` |
| scikit-learn pipelines and tuning | `scikit-learn` skill |
| Trial order, randomisation, blocking, before recording | `experimental-design` skill (`doe_designs.py` needs `uv run --with pydoe==1.5.0`) |
| Test choice, effect sizes, reporting | `statistical-analysis` skill |
| Inspecting or editing an existing KiCad project | Konnect MCP with its `kicad-*` and `konnect` skills |
| New schematic generated from a written netlist spec | `kicad-schematic-layout` skill |
| Schematic to PCB and placement without the KiCad GUI | `kicad-pcb-placement` skill |
| ERC, DRC, parity, exports | `kicad-cli` directly |
| Second opinion on schematic/board connectivity | `uvx kicad-skill==0.13.1 netlist same X.kicad_sch X.kicad_pcb --json` |
| Breadboard sketches and pictures | `fritzing` MCP |

- **One writer per KiCad file.** A generated design is changed in its generator script and regenerated. A design
  edited by hand or through Konnect stays with Konnect. Never run a generator over hand edits, and never edit
  `.kicad_*` files as text.
- Konnect's `update_pcb_from_schematic` works only while that board is open in KiCad with the IPC API enabled. It leaves
  the footprint Description blank, so parity reports `footprint_symbol_field_mismatch` warnings; net mismatches are real.
- Fritzing here is 0.9.4, but fritzing-mcp targets 1.0.8. Pass `breadboard="Half_breadboard.fzp"` to `create_sketch`
  (the default part does not exist in 0.9.4) and find part names with `search_parts`.
- Fritzing is for bench wiring pictures. KiCad holds the authoritative circuit.
- Not installed on purpose: Seeed kicad-mcp-server and the kicad-skill MCP server, which duplicate Konnect. Do not add
  a second KiCad MCP server.

## Keeping context small

- Start with one skill and add another only when the task crosses into its area.
- Grep large references for a heading and read that range.
- Load Konnect tools by exact name, in one ToolSearch call. Do not search for "kicad" broadly.
- Prefer one batch call (`batch_add_wire`, `batch_connect_to_net`) to many single calls.
- Do not re-read a file or repeat a query whose result is still in the conversation. Rerun checks after a change.
- Write arrays, logs, ERC/DRC JSON and netlists to disk, then print counts and failures only.

## Preventing data leakage

Imagined-speech datasets are small and noisy, so leakage easily looks like a good result.

1. Choose the claim first, then the split:
   - new people: hold out whole subjects;
   - same person on another day: hold out whole sessions;
   - same session: hold out whole runs or contiguous blocks, and call the result within-session.
2. Split before windowing or augmenting. All windows, crops and augmented copies of a trial stay in one fold.
3. Fit everything learned from data on training folds only: scalers, CSP, covariance references, ICA, autoreject
   thresholds, channel or feature selection, PCA, Euclidean alignment. Use a scikit-learn `Pipeline`. Fixed filters
   and resampling may run on the continuous recording, but causal filters are needed for any real-time claim.
4. Tune with nested, grouped cross-validation. Early stopping and checkpoint choice use a validation split taken from
   the training groups, never the test fold.
5. Keep a final test set and evaluate on it once.
6. Pretrained models: confirm the pretraining data excludes the test subjects.
7. Using unlabelled test-subject data (alignment, adaptation) is transductive. State it.
8. Look for shortcuts: words recorded in blocks (the model learns time, not speech), cue-evoked responses, eye
   movement, and muscle or subvocal activity. Randomise word order, and compare against EOG/EMG-only and pre-cue
   baselines.
9. Each evaluation needs a test that no subject, session or trial group is in both train and test, and a
   label-permutation run that falls to chance.
10. Report chance level, class balance, per-subject scores, and spread across subjects rather than windows.

An unexpectedly high score is a suspected leak until these checks pass.

## Reproducibility

- Commit `pyproject.toml`, `uv.lock` and `.python-version`; recreate the environment with `uv sync --locked`.
- Raw data is read-only. Derived data goes elsewhere and can be regenerated by script.
- Each run saves its config, git commit, dataset version or checksum, split assignments (as IDs), seeds, package
  versions, device, and per-fold metrics.
- Seed Python, NumPy and PyTorch. Report several seeds, not the best one.
- MPS results can differ slightly from CPU and between PyTorch versions. Use CPU when exact repeatability matters, and
  record the device with every result.
- MPS is not always faster: a small EEGNet batch ran about 3x faster on this Mac's CPU. Time both for each model.
  With 16 GB of memory, keep batches modest and watch for swapping.
- Record the filter type, cut-offs, reference, epoch window, rejection rule, and trials dropped per class.
- Decide the primary metric and exclusions before looking at test results. Report failed runs too.

## Verifying circuits and boards

Run these after every change. Every exit must be zero, or each finding explained in writing:

```sh
kicad-cli sch erc --severity-all --exit-code-violations -o erc.rpt X.kicad_sch
kicad-cli sch export netlist --format kicadxml -o X.xml X.kicad_sch
kicad-cli pcb drc --severity-all --schematic-parity --exit-code-violations -o drc.rpt X.kicad_pcb
```

1. Write the expected netlist (reference, pin, net) from the datasheets first, then compare the exported netlist with
   it pin by pin. ERC does not know what the circuit should do.
2. Parity must be 0. Unconnected items must be 0 once routed.
3. Check each symbol's pin numbers and each footprint's pad numbers against the manufacturer's datasheet. ERC, DRC and
   parity all pass when a symbol and its footprint are wrong in the same way.
4. Render and look at every schematic page and both board sides.
5. Review what the tools cannot: input bias return path, reference and driven-right-leg stability, common-mode range,
   anti-alias filter, decoupling, analogue/digital separation, guarding, ESD, creepage and clearance.
6. For Fritzing, compare the net list from `show_sketch` with the KiCad netlist, then look at the render.

Passing means "consistent and manufacturable by these rules". It does not mean the circuit works or is safe.

## Preliminary design or validated medical device

Everything here is a preliminary engineering design unless a document in this repo proves otherwise.

- Label schematics, boards and reports: "Research prototype. Not a medical device. Not evaluated for safety on people."
- Never describe an output as medical grade, clinically validated, FDA cleared, CE marked, or IEC 60601 compliant.
  "Designed with reference to IEC 60601-1" is allowed when true.
- Keep these apart in writing: simulated, bench-measured, tested on people under ethics approval, clinically validated.
  Say which one supports each claim.
- Anything with electrodes on a person is a safety matter. The design must address battery-only operation or certified
  isolation, patient leakage and auxiliary current under normal and single-fault conditions, current-limiting at every
  electrode, defibrillation and ESD exposure, and no connection to mains-powered equipment while worn. A qualified
  person must review and measure the hardware before it touches anyone.
- Real validation needs work outside this repo: risk management (ISO 14971), quality system (ISO 13485), software
  life cycle (IEC 62304), accredited IEC 60601 testing (including 60601-1-2 and 60601-2-26 for EEG), clinical
  evidence, and regulatory review. Check current editions; do not quote limits from memory.
- Human EEG recordings need ethics approval and consent. Keep identifiable data out of git, prompts and online tools.
- Decoding accuracy on a public dataset is a benchmark result, not evidence that the system helps a patient.
