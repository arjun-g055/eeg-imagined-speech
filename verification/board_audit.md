# Board audit: eeg_afe8, final hardware verification

**Research prototype. Not a medical device. Not evaluated for safety on people.**
Agent F. Paper check only. Written as checks finish; sections missing below were not done.

## Checked and correct (1, 2)

- Netlist exported again: 164 IC pins match my datasheet tables, 91 BOM lines match, 359 of 359 board pads carry the schematic net (`verification/check_board.py`, own comparison). Board footprints have the names in the schematic. Only H1-H4 are extra.
- D5 polarity: K to GND, A to -2V5. C31: + (pad 1) to VCAP1, 6.3 V part on 4 V or less.
- Smallest electrode-to-battery copper distance, measured by me on pads, tracks, vias and pours: **18.1 mm** (+BATT, F.Cu, 114.49/72.64 to 122.81/88.76), any pair of layers in plan view. The other seven nets: 21.5 to 37.5 mm.

- DRC rerun on a copy: 0 violations, 0 unconnected, 0 parity. ERC rerun: the one `pin_to_pin` error (U2 PGOOD to GND) that hardware_design.md section 9 explains; the datasheet asks for that connection. `.kicad_pro` holds no severity settings and no exclusions, before or after the layout script: KiCad's defaults apply, none lowered.
- 2 mm rule (`verification/check_dru.py`, tracks added to a copy): all 8 battery nets against all 11 electrode nets, 1.7 mm apart, on F.Cu, In2.Cu and B.Cu: 264 of 264 pairs reported. All 8 battery nets inside the guard area on another layer: reported.
- S1 pads, holes and terminal order match C&K page I-52; terminal 2 is the common. D5: terminal 1 is the cathode, as KiCad's pad 1 (Infineon p.5).

## Findings

**N1 MINOR. The 2 mm rule is not three-dimensional everywhere.** An electrode track over a +BATT track on another layer, outside ELECTRODE_GUARD (x 100.1-120, y 54-75.9), gives no report: clearance is per layer, and no rule keeps electrode nets inside their zone. No effect on this board (18.1 mm). Section 8 says "on all layers", which is true only while electrode nets stay in the guard. Resolve: add a rule that ELEC_*/BIAS_MID may not leave ELECTRODE_ZONE.

**N2 MINOR. 22 parts have no printed reference** (C2 C3 C6 C35 C36 C45 C46 C49 R11-R18 R24 R32 R35 R36 among the fitted parts, plus J1 and S1, which have text labels instead). Hand assembly and bench debugging need the assembly drawing. The "+" for C31 stands between C31 and the unlabelled C36. Resolve: print them, or say on the board or in the document that `eeg_afe8_7_assembly_top.pdf` is needed.

**N3 MINOR. S1's lever ends 1.2 mm inside the board edge** (fab outline to y 95.85, edge 97.05). It is a side-operated switch, so it is hard to reach, and cannot pass through a case wall. Resolve: move S1 about 2-3 mm toward the edge.

## Checked and correct (3): layout

- All 13 electrode, input, REF_IN and bias nets run on F.Cu only, no vias, over one unbroken In1 ground plane. Nearest net that is not analogue or a quiet supply: 4.0 mm (BIASINV to CLKSEL, a fixed level); REF_IN: 6.0 mm.
- REF_IN, 68 mm: not a noise concern. My estimate: about 6 pF of extra track capacitance on 160k is -69 dB of common-mode conversion at 60 Hz, against -41 dB already caused by eight ADC inputs sharing REF_IN. It adds no resistance, so no thermal noise.
- ADC capacitors sit 0.7 to 4.6 mm from their supply pin on the top layer, all in the reports; C31 (100 uF tantalum) is 4.6 mm from VCAP1, acceptable for a slow reference node. C3 flying-capacitor loop 2.2 mm2, 21 mm from the nearest ADC input.
- 590 tracks, 290 vias, no via in a solder pad except the three thermal vias of U2. Battery path 0.5 mm wide; 0.2 mm only on short sense/enable stubs.
- Antenna strip x > 157.75, y 50-74 is free of copper on all four layers, and so is the small top-layer patch.
- Pin 1 marks right for U1, U2, U3, U4, Q1, D1-D3; cathode marks right for D4 and D5; J1 + is pin 1 (VBAT_IN); J2 names agree with the nets of pins 1-10 on both sides.

**N4 MAJOR, only if the board is ordered assembled. The placement file has uncorrected KiCad rotations.** `eeg_afe8_cpl.csv` equals KiCad's raw export (91 of 91 rotations unchanged), and its BOM partner is named `_bom_jlcpcb.csv`, which suggests it is ready to send. JLCPCB's zero angle belongs to its own footprint for each part and can differ from KiCad's; the project's own `kicad-pcb-placement` skill says so and gives examples of 180 and 270 degrees. A turned U1, U2, U3, Q1, D5 or C31 can destroy parts. limitations.md mentions rotations in one line; hardware_design.md and the file itself do not. I did not fetch JLCPCB's footprints, so I do not know which parts are affected. Resolve: check every polarised part in the assembler's placement preview before paying, and say so in hardware_design.md section 11.

**N5 MINOR. hardware_design.md does not describe the board that exists.** Section 9 lists ERC and netlist checks only: no DRC, parity, 18.1 mm distance, rule test, board size (62.1 x 47.1 mm) or stack-up. The results are only in `hardware/reports/`. Resolve: add them to section 9.

**N6 MINOR. Revision.** The silkscreen says "rev A"; the board file has no revision, and the Gerber job file says "rev?". Resolve: set the revision in the board's title block.

**N7 MINOR. system_overview.md, status table, is out of date.** It says no silent-speech run is in `experiments/` yet, while README says the runs are in progress. (I opened no result.)

**N8 MINOR. No enclosure is specified.** +BATT is bare copper on TP1, VNEG_CP on its test point, and J1's battery pins stand out underneath. The 2.0 mm rule covers board copper only, not sweat, gel or skin touching the bare board. hardware_design.md section 10 does not list it. Resolve: add "insulating enclosure" to what must exist before use, and to "not covered".

## Checked and correct (4, 5, 6)

- 102 board footprints have the same pads as the stock KiCad library (`verification/check_lib_pads.py`). With my earlier library-to-datasheet comparison: U1 (against the package outline; TI gives no land pattern), U2, U3, U4 (61 pads), D1-D3, J1, J2 and now S1 agree. D5: KiCad's pads are shorter than Infineon's (0.6 x 0.45 against 0.8 x 0.6 mm) but cover the leads. J3 is shorter than Samtec's, already accepted in writing.
- Board checksum equals `eeg_afe8_pcb.sha256`. I exported Gerbers and drills again: 11 of 11 Gerber layers and both drill files are identical apart from dates, and the zip equals the folder. In1 is ground, In2 is power, job file says 4 layers, 1.6 mm. NPTH: 4 x 2.2 mm and 2 x 0.9 mm (S1).
- CPL, fabrication BOM and BOM.csv list the same 91 parts, no duplicates; all on the top side. Only U4 has no LCSC number (known, stated in BOM.csv).
- All LCSC lines looked up again: numbers match the parts, all in stock, including the replaced C3, C8, C31, D5, R6, S1.
- Fritzing: `check_modules.py` passes (33 nets, 38 wires, Fritzing itself opens the file); I read its method and the picture. It is a module-level drawing, as labelled. The left-out J2 solder tabs are declared in the script.
- `calculations.py` 35 of 35; `check_netlist.py` 0 faults. No claim of medical grade, compliance or testing found in the four documents.

## Not checked

- JLCPCB's part orientations, and any factory's design-rule acceptance of the files.
- Impedance and radio performance of the antenna; heat; ripple; anything that needs simulation or a real board.
- Land patterns of ordinary resistors, capacitors, F1, Q1 and D4 against their own datasheets (stock KiCad footprints assumed).
- The body of each part against its neighbours for hand soldering, beyond KiCad's courtyard rule.

## Verdict

**Pass with fixes. No blockers.** Paper design only: the files agree with each other. This does not show that the board works or is safe. N4 must be done before any assembly order.
