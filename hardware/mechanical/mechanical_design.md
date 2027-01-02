# Vocoder wearable: mechanical design

**Research prototype. Not a medical device. Not evaluated for safety on people.**

Project by Arjun Gulati. Built and checked with AI coding tools under the author's direction.

This is a proposed design. Nobody made it, tested it or put it on a person. All figures are CAD renders.

## 1. What comes from the board files, and what is proposed

| From the KiCad files and data sheets | Proposed here, not tested |
|---|---|
| Board (revision A) 62 × 47 mm, 1.6 mm thick, corner radius 2 mm | Cap, electrode holders, lead clips, ear clip |
| Four 2.2 mm holes. They are not in a rectangle: H2 is 5 mm nearer to the centre than H4 | Enclosure, tray, lid, power slider, foam pad |
| Parts are 6.45 mm high above the underside. Pins of J1 go 1.8 mm below it | Positions on the reference head |
| J2: ten electrode lines at one short side. J1 and switch S1: on one long side | Routes of the leads |
| Battery: one cell, 36 × 29 × 4.75 mm, 10.5 g (size and mass from a shop page) | Mass and cost of all printed parts |

`cad/pcb_geometry.py` reads the board file and does not change it. The CAD uses these numbers directly.

KiCad has no 3D model of switch S1. The CAD has a model from its data sheet. The height of the lever comes from the drawing (±0.5 mm).

## 2. Figures

| File in `renders/` | Shows |
|---|---|
| `1_worn.png` | The device on a neutral reference head |
| `2_electrodes_and_wires.png` | Electrode positions and lead routes from above |
| `3_enclosure_exploded.png` | The enclosure and its contents |
| `4_labeled_components.png` | All main parts with labels, and a section of one electrode holder |

![Labeled components](renders/4_labeled_components.png)

## 3. Electrodes

| Group | Electrodes | Goes to |
|---|---|---|
| EEG, for speech decoding (8) | F7, FC5, T7, CP5, Fz, Cz, FC6, CP6 | ADS1299 channels 1 to 8 |
| Reference (1) | A2, clip on the right ear lobe | SRB1 on the board |
| Bias (1) | Fpz | Bias amplifier on the board |
| EOG, for validation only (4) | Outer corner of each eye; above and below the left eye | J4 on the same board |
| EMG, for validation only (4) | Above and below the left corner of the mouth (EMG1); below the chin (EMG2) | J4 on the same board |

The EOG and EMG electrodes connect to J4 on the same board (revision B). One clock and one START line control all 12 channels, so a common
time mark is not necessary. **The enclosure in this document is for the revision A board of 62 × 47 mm.** The revision B board is 62 × 76 mm and does
not fit. The enclosure also has no opening for the second cable: in the figures, the ochre leads stop at its wall.

The EOG and EMG signals find artifacts. They never go into the speech classifier. They have a different color (ochre) in all figures.

The public data set has these electrodes at the right eye and at the right side of the mouth. This design uses the left side. For a blink, the
two eyes give almost the same signal. For the mouth, this was not checked.

### How the positions were calculated

`cad/electrodes.py` uses the 10-10 rules on the head mesh:

1. Measure the curve from nasion to inion and the curve from ear to ear. Cz is at the middle of both.
2. Fpz and Fz are at 10 % and 30 % of the nasion-inion curve. T7 is at 10 % of the ear-to-ear curve.
3. F7, FT7 and TP7 are at 30, 40 and 60 % of the half circumference Fpz-T7-Oz.
4. FC5, FC6, CP5 and CP6 are at 1/8 and 7/8 of the curves FT7-FCz-FT8 and TP7-CPz-TP8.

The reference head is a mean of six MakeHuman adult models (CC0 license). It is not a scan of a person. Its circumference is 56 cm.

### Checks of the positions

- A separate program with a different method (plane sections, no rays) found the same nine positions. The largest difference was 0.3 mm.
- After a fit for size, the positions differ from the MNE template `standard_1005` by 2.5 mm (RMS) and 4.0 mm at most. They differ from a BioSemi
  template by 6 mm (RMS). The heads have different shapes, so differences of some millimetres are normal.
- **The landmarks are the largest uncertainty.** The mesh has no inion bump. If the inion is 10 mm higher or lower, Cz moves 5.5 mm and the other
  electrodes move 1 to 3.5 mm. If the points in front of the ears move 5 mm, T7 moves up to 5 mm.

On a person, measure the head with a tape before each session. Move the cap until Cz is at the middle of both curves.

## 4. Cap and electrode holders

- **Cap:** two stretch panels with a seam on the midline, an elastic edge, and a hook-and-loop strap at the neck. The model has one size, for a head
  circumference of 56 cm. A cap that stretches moves its electrodes apart in proportion, as the 10-10 rules need. Plan three sizes for adults.
- **Holder:** a base below the fabric and a ring above it hold the fabric. In the base, a carrier holds a 10 mm cup electrode. A ring of soft foam
  pushes the carrier to the scalp. The carrier moves 1.5 mm up or down from its middle position. Thus the electrode follows small differences in head shape.
- The cap of the holder turns 38° into a lock with two lugs. A ridge of 0.3 mm keeps it there. The ring has two notches for the lugs, and it snaps
  over a small edge.
- A slot on one side lets you put in an electrode that already has its lead and its plug.
- Gel goes in through the hole in the cap of the holder.
- No contact force was calculated or measured. Select the foam with a force gauge.

## 5. Enclosure

| Item | Value |
|---|---|
| Outside, without the strap lugs | 77.0 × 61.5 × 21.6 mm |
| Inside | 73.0 × 57.5 × 17.2 mm |
| Wall / floor / lid | 2.0 / 2.0 / 2.4 mm |
| Board to tray | 0.75 mm |
| Pins below the board to the floor | 1.2 mm |
| Cell to board, with the tray between | 4.1 mm |
| Cell to lid | 1.05 mm |
| Power slider to board | 1.1 mm |

Order of the layers, from the head out: foam pad, base, board, insulating tray, battery, lid.

- **The battery is on the outside.** It can come out for charging and the electronics stay covered. It is also farther from the head.
- The tray covers the board, test point TP1 (battery voltage) and the debug connector J3. A small window gives access only to the battery plug.
- There is no charger and no USB connector. To charge: take the cap off, set the power to off, remove the lid, pull the plug, take the cell out, and
  charge it in a separate charger. Never charge it while a person wears the cap.
- The lever of S1 stops inside the edge of the board. A printed slider moves it from the outside.
- The openings for the cable and the slider go to the top edge of the base, so these parts go in from above. Tongues on the lid close them, but about 4 mm² stays open at the cable.
- A cable tie on a post in the base takes the pull of the ten wires. The soft grommet has two halves and only closes the opening.
- Three ribs in the lid and the two screw posts make the lid stiffer above the cell.
- Two webbing straps go through four lugs and are sewn to the cap. The enclosure does not hang on the wires.
- The electrode zone of the board (J2) is at the top, on the side away from the battery plug.

### Lead clips

Ten touch-proof plugs (DIN 42802) connect the electrodes to the cable. Two clips on the cap hold them. Thus you can replace one electrode without a
change to the cable. Each block has a rear wall that stops the plug. The size of the plugs is assumed (5.4 mm diameter). Measure the real plugs before you print the clips.

## 6. Checks of the assembly

`cad/vocoder_cad.py` calculates the overlap of all enclosure parts and the gaps, and stops with an error if a rule fails. The results are in
`reference/fit_report.json`.

| Check | Result |
|---|---|
| Overlap of enclosure parts that must not touch | none |
| Slider and tray go in from above without a collision | yes, at each step that was calculated |
| Lid: tabs first, then turn down from 15° | clear at the eight angles that were calculated. The movement between them was not calculated |
| Holder: ring goes past the lugs, cap goes on, turns and locks | yes |
| Each printed part is one piece | yes |
| Carrier of the electrode holder at both ends of its travel | no collision |
| Nine holders against the scalp | 0.5 to 1.1 mm outside the skin at the middle of each holder |
| Leads that pass another holder | 3.2 mm or more between them |
| Enclosure, pads and clips against the cap | no overlap |

These checks use exact dimensions. They do not include print tolerances, bending or the stretch of the fabric.

**Separate review.** A reviewer who did not make the model examined the first version and found nine faults. The reviewer exported the board from KiCad
again and found the same 93 solids in the same place. The faults were, for example: the slider and the plug could not go in, the foam pushed the holder
cap off, and nothing held the enclosure on the cap. The model was changed,
and the same reviewer examined it again. Three faults were fully corrected and six in part. The largest fault that stayed was a ring that could not go
past the lugs of the holder. These points were then corrected, and `cad/vocoder_cad.py` now has a check for each of the large ones. The reviewer did not
examine this last change. Section 8 gives the points that stay open.

## 7. Materials, mass and cost

| Part | Material | Mass |
|---|---|---|
| Base, tray, lid, slider, grommet | PETG, grommet TPU | 51 g |
| Nine electrode holders | PETG, foam ring | 26 g |
| Two lead clips, ear clip | PETG | 8 g |
| Cell | LiPo | 10.5 g (shop page) |
| Board without parts | FR-4 | 9 g |
| **Sum of these parts** | | **about 104 g** |

The mass of printed parts is for solid plastic. The fabric, cup electrodes, leads, plugs, screws and board components are not in the sum.
PETG, TPU and the foam were not examined for contact with skin.

Cost of one device in US dollars. Nobody asked for a quotation. Shipping and tax are not included.

| Item | Cost | Source |
|---|---|---|
| Electronics that have a price in `hardware/BOM.csv`, with the cell | 152 | parts list, 2026-12-30 |
| Ten cup electrodes with leads | from 45 | [OpenBCI](https://shop.openbci.com/products/openbci-gold-cup-electrodes), sold out on 2027-01-01 |
| Ear clip electrode | 20 | [Florida Research Instruments](https://fri-fl-shop.com/products/gold-cup-ear-clip-electrodes) |
| Cable with ten touch-proof sockets, to cut and crimp | 40 | [OpenBCI](https://shop.openbci.com/products/touch-proof-electrode-cable-adapter) |
| PETG, about 85 g of a 1 kg spool (17 to 30 for the spool) | 3 | [Polymaker](https://us-wholesale.polymaker.com/products/polylite-petg) |
| Bare board, small order | 10 to 30 | **estimate** |
| Stretch fabric, elastic, webbing, hook-and-loop, foam | 15 to 30 | **estimate** |
| Inserts, nylon and steel screws, cable tie, TPU | 10 to 20 | **estimate**. Packs of 100 inserts cost about 10 |
| **Total** | **about 295 to 340** | |

Assembly of the board, tools and the EOG and EMG electrodes are not in the total. The cost of the board is for revision A.

## 8. Limits

- **Nothing is built.** Fit, comfort, contact quality, strength and signal quality are unknown.
- **Safety is not evaluated.** A qualified person must review and measure the hardware before it touches a person. See `documentation/hardware_design.md`.
- The enclosure is 22 mm thick and is at the back of the head. In a fall, or if the person lies down, it presses on the head. Use it only while the
  person sits, with a second person present.
- A hand calculation by the reviewer shows that a force of about 58 N at the centre of the lid (ribs not included) lets it touch the battery. Nobody tested it.
- The lead clip stops a pull on the cable from the enclosure. Only friction holds a plug against a pull on the electrode lead.
- There is no seal against sweat or water. The opening at the slider is near the battery contacts of S1.
- With the tray removed, battery voltage is open on test point TP1. Remove the cell before you remove the tray.
- The two metal lid screws can be touched. In the model they touch only plastic.
- There is no chin strap, because it would cover the EMG electrodes below the chin. It is not known if the cap stays in place.
- The size of the touch-proof plugs and the height of the S1 lever need a measurement on real parts.
- One shop lists the battery as discontinued. The space is for 36 × 29 × 4.75 mm. Measure the cell, and find its lead length and lead exit.
- The ear clip is a simple U shape without a spring.
- The effect of the head and the battery on the Bluetooth antenna was not calculated.
- The model has one head size and no hair, other than a gap of 2 mm.
- The enclosure does not fit the revision B board and has no opening for the EOG and EMG cable.

## 9. Files and how to build them

| Path in `hardware/mechanical/` | Contents |
|---|---|
| `cad/vocoder_cad.py` | Parametric model (CadQuery). Change the values in `P` and run it again |
| `cad/pcb_geometry.py`, `cad/electrodes.py`, `cad/check_positions.py` | Board geometry, electrode positions, comparison with templates |
| `cad/render.py`, `cad/figures.py` | Renders (Blender) and labels |
| `step/` | One STEP file for each part, and the two assemblies (compressed) |
| `stl/` | Printed parts, each in its print position, and the foam pad |
| `reference/` | Head mesh, positions, board geometry, fit report |

```sh
zsh hardware/mechanical/cad/build.sh /tmp/vocoder_cad                  # CAD, STEP, STL, checks: about 6 minutes
for f in worn elevated exploded section; do
  /Applications/Blender.app/Contents/MacOS/Blender -b -P hardware/mechanical/cad/render.py -- /tmp/vocoder_cad $f
done
uv run python hardware/mechanical/cad/figures.py /tmp/vocoder_cad       # the four figures; the renders take about 5 minutes
```
