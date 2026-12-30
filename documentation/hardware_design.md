# 8-channel wireless EEG board: hardware design

**Research prototype. Not a medical device. Not evaluated for safety on people.**

This is a paper design. Nothing has been built, simulated in SPICE, bench-measured or connected to a person. Every number is
calculated from datasheets by `hardware/calculations.py` unless a source is named. Datasheet revisions and checksums are in
`hardware/datasheets/SOURCES.md`; "SBAS499C" is the ADS1299 datasheet.

## 1. What the decoder needs

| Need | Source | How the board meets it |
|---|---|---|
| F7, FC5, T7, CP5, Fz, Cz, FC6, CP6 | `MONTAGES[8]` | ADS1299 channels 1 to 8, in that order; nets `IN1_F7` to `IN8_CP6` |
| 0.5-40 Hz, resampled to 128 Hz | `interfaces.md` | 250 samples/s, DC-coupled; droop at 40 Hz below 0.03 dB |
| Signals of a few microvolts | EEG in general | 0.48 uVrms calculated noise in 0.5-40 Hz, electrodes excluded |
| Earlobe reference | `interfaces.md` | Right-earlobe electrode on SRB1 (section 4) |
| No mains path while worn | `interfaces.md` | One removable cell; no USB or charger; data only by Bluetooth |

## 2. Architecture

```mermaid
flowchart LR
  E[8 electrodes, reference, bias] --> J2[J2 locking connector] --> D[ESD clamps] --> R[160k per line + 220 pF]
  R --> ADC[ADS1299, 8 x 24 bit]
  ADC -->|bias drive, 2 x 160k| J2
  ADC <-->|SPI 2 MHz| MCU[nRF52840 module]
  MCU -->|Bluetooth LE| PC[Receiver]
  B[1S cell, removable] --> P[fuse, reverse protection, switch]
  P --> U2[LM27762] -->|+2.5 V, -2.5 V| ADC
  P --> U3[TPS7A20] -->|3.0 V| MCU
  U3 -->|3.0 V| ADC
```

Five sheets: a root diagram, `power`, `electrodes`, `adc` and `mcu`. PDF: `hardware/kicad/eeg_afe8_schematic.pdf`.

## 3. Main choices

| Function | Chosen | Alternative | Reason |
|---|---|---|---|
| Converter | ADS1299IPAGR | Discrete amplifiers and ADC | Made for EEG: 24 bit, bias amplifier and lead-off test on one chip. It is about 84 % of the priced parts. |
| Radio | MDBT50Q-1MV2 (nRF52840) | ESP32-S3-WROOM-1 | Radio at 0 dBm: 6.4 mA transmit, 6.3 mA receive (Nordic product specification, DC/DC on), against 176 mA and 93 mA peak (ESP32-S3 v2.2, table 5-8). Smaller bursts mean less supply disturbance and a smaller cell. An ESP32-S3 module was not priced. |
| Analogue supply | +2.5/-2.5 V from LM27762 | Single 5 V boost | The body, ground and ESD clamps sit at 0 V, so clamp leakage is near zero. One chip makes both rails without an inductor. Cost: up to 8.4 V exists between +4.2 V and the charge-pump node. |
| Digital supply | TPS7A2030, 3.0 V | LP5907 | The LP5907 allows at most 10 uF of output capacitance; this rail carries more. The ADC and radio share 3.0 V, so logic levels match. |
| Electrode connector | JST GH, 10-way, locking, 1.25 mm | Ten 1.5 mm touchproof sockets on the board | Much smaller and lighter on the head. The cable ends in DIN 42802 touchproof sockets. It cannot mate with the 2.0 mm battery plug or a mains lead, and it carries only electrode lines. |

The connector order on J2 is 1 BIAS, 2 CP6, 3 FC6, 4 Cz, 5 Fz, 6 CP5, 7 T7, 8 FC5, 9 F7, 10 REF.

EMG: a channel can be moved from the scalp to a muscle by moving its electrode. No circuit was added for it.

## 4. Reference and bias electrodes

**Reference: one electrode on the right earlobe (A2).** Four of the eight channels are on the left, near T7. A left-earlobe
reference would sit close to them and remove part of the left temporal signal that this montage is meant to record.

The training data uses the mean of both earlobes. The board therefore records something slightly different:

`board - training = (left earlobe - right earlobe) / 2`, the same waveform added to all eight channels.

That waveform includes temporal-lobe activity, so a model trained on the mean reference can lose accuracy. Its size is not known here.
Two ways to remove the mismatch, both in software:

1. Re-reference the training data to its right-earlobe channel alone, then retrain. Check in the dataset paper whether that is
   EXG1 or EXG2; this was not checked here.
2. Subtract the eight-channel average in both training and live data. The reference then cancels exactly, at the cost of one
   independent channel.

**A passive linked pair was not chosen.** Two earlobe electrodes, each through its own equal resistor, would give the training
reference directly. It needs an eleventh electrode line. Joining the two leads in the cable instead would let electrode contact,
not the resistors, set the weights: with 5k and 20k contacts, for example, the mix would be 80/20 and not 50/50. If
re-referencing proves costly, an eleventh line is the right change: D3 has two spare clamp channels.

**Bias: Fpz.** It is hair-free, on ordinary caps, away from the right earlobe (gel must not bridge bias and reference), and
leaves the left earlobe free. Muscle and eye activity there does not enter the recording, because bias is not measured.

## 5. Signal path

- The reference feeds SRB1 and, on the board, IN1N to IN8N (SBAS499C section 10.2.2, figure 73). SRB2 would put it on the
  positive inputs. SRB2 is open, as section 10.1.1 allows.
- Each line has an ESD clamp at the connector, then 160k. A 220 pF C0G capacitor joins each input to the reference.
- The bias amplifier inverts the average of the inputs and drives Fpz through 2 x 160k. R10 (1M) and C12 (10 nF) set its gain.
- Gain 12 gives a range of +/-375 mV, so a 300 mV electrode offset fits. Gain 24 (+/-187.5 mV) would not allow that.

## 6. Results

| Quantity | Value | Basis |
|---|---|---|
| Analogue supply, typical and range | 5.01 V, 4.88-5.21 V | allowed 4.75-5.25 V, SBAS499C section 7.3 |
| Step size (LSB) | 44.7 nV | equation 8 |
| Noise, 0.5-40 Hz | 0.48 uVrms | resistors 0.465, ADC 0.125 (table 1) |
| Filter corner | 2.3 kHz one channel; 0.50 kHz if all channels carry the same signal | shared reference resistor |
| Attenuation at 1.024 MHz | 53 dB | first alias band of the modulator |
| Channel-to-channel coupling, 40 Hz | -41 dB | through R19 |
| 60 Hz common mode turned into signal | -41 dB | before the bias loop reduces it |
| Bias loop | gain 12 at 60 Hz; phase margin 55-82 degrees | body-to-board capacitance 500-50 pF, assumed |
| Bluetooth load | 54 kbit/s, 8 % of 702.8 kbit/s | Nordic S140 throughput table, LE 1M, 50 ms interval |
| Average current | 21.6 mA; 4 mA of it is an estimate for the radio module | datasheet typical values |
| Run time | 18.5 h | 500 mAh cell, 80 % used |
| Regulator heating | below 7 K | thermal resistance from each datasheet |

Firmware must stop at a 3.3 V battery, where the 3.0 V regulator loses its 0.3 V headroom.

### Fault current

Limit used for comparison: 50 uA d.c. in single-fault condition and 10 uA d.c. in normal condition, patient auxiliary and
leakage current, IEC 60601-1:2005 (third edition), table 3, page 171. It was read in a
[university excerpt](https://www.ele.uri.edu/Courses/bme484/iec60601-1ed3.0_parts.pdf). The current edition was not checked.
**This comparison is not a claim of compliance.** Body resistance is taken as zero.

| Fault | Current in the worst electrode |
|---|---|
| ADC input stuck at one rail, bias at the other | 11 uA |
| ADC failed, one input against the other eight | 29 uA |
| +BATT touches the chip side of a resistor | 38 uA |
| U2 shorted, rails at +4.2 and -4.2 V, ADC failed as a result | 47 uA |
| +BATT touches the **electrode** side of a resistor | **87 uA: not covered** |
| An electrode resistor shorted **and** the ADC failed | **263 uA: not covered (two faults)** |

- R is 160k and not 100k because of the 47 uA row: with 100k it is 75 uA. The price is 0.1 uVrms more noise.
- The 87 uA case can only be prevented by spacing. It is the most important layout rule in section 8.
- The ADS1299 lead-off source can be set to 24 uA (LOFF register). That is above 10 uA. Firmware must allow only 6 nA.

## 7. Firmware settings

Power-up order: the cell feeds U2; its +2.5 V output enables U3, so the 3.0 V rail rises last. R28 to R30 hold PWDN, RESET and
START low until the MCU drives them. Then (SBAS499C section 11.1, figure 67):

1. Drive PWDN and RESET high. Wait at least 2^18 clock periods (128 ms) and until VCAP1 is above 1.1 V.
2. Pulse RESET low for at least 2 clock periods, then wait 18.
3. Send SDATAC, write CONFIG3 to start the reference, and wait at least 150 ms for it to settle.
4. Write the registers below, read them back, then START and RDATAC.

| Register | Value | Meaning |
|---|---|---|
| CONFIG1 | 0x96 | 250 samples/s, internal clock not driven out |
| CONFIG2 | 0xC0 | no test signal |
| CONFIG3 | 0xEC | internal reference, bias amplifier on, internal mid-supply |
| CH1SET-CH8SET | 0x50 | gain 12, normal input |
| BIAS_SENSP, BIAS_SENSN | 0xFF | all inputs drive the bias loop |
| MISC1 | 0x20 | reference on SRB1 |

Contact check only, never while recording: LOFF 0x00 (6 nA d.c.), LOFF_SENSP 0xFF, LOFF_SENSN 0x01, CONFIG4 0x02. SPI: 2 MHz,
clock idle low, data sampled on the falling edge.

## 8. Rules for the board layout

1. **Electrode zone.** Between J2 and the electrode side of R11-R21, only `ELEC_*`, `BIAS_MID` and GND may exist, on every
   layer. No +BATT, `VNEG_CP`, +2V5, -2V5 or +3V0 track, via, pour or test point. Keep the widest practical gap.
2. Order: J2, then D1-D3, then R11-R21, then C21-C28 at the ADC pins. Give the clamps a short, wide path to GND.
3. Four layers: signal, unbroken GND, power, signal. Keep digital tracks off the input side. Join analogue and digital ground at
   the ADC (SBAS499C section 12.1).
4. ADC capacitors on the ADC's side of the board, with no via between capacitor and pin. Pins: C38 and C39 at 54-53, C40 at 59-58,
   C41 at 56-57, C42 and C43 at 21/22-23, C44 at 19-20, C45 and C46 at 48-49, C47 at 50-51. C31-C37 at their VCAP and VREFP pins.
5. Sensitive nets: `IN*`, `REF_IN`, `BIASINV`, `VREFP`. Keep them short, over solid ground, and away from `CFLY_*`, SPI and the antenna.
   Track leakage matters: clean the flux off.
6. U2 far from the inputs. C2, C3, C4, C5 and C6 beside it on the same layer (LM27762 section 7.4). R2-R5 at its FB pins.
7. U4 at a board edge, antenna outward. No copper on any layer in the 12.4 x 3.8 mm antenna area; follow the drawing in module
   specification sections 2.2-2.3. U4's SPI pins face the ADC when the antenna points away from it.
8. R31 and R32 at U4, R33 at U1.
9. Print on the silkscreen: the label at the top of this document, J1 polarity, J2 pin names, "SWD: bench only".

## 9. Checks run

| Check | Result |
|---|---|
| `calculations.py` | all 31 margins pass |
| ERC, all severities | 1 error, explained below |
| `check_netlist.py` | 351 pins, 98 parts, 66 nets, 0 faults; also compares pin names and footprint pad numbers |

**The ERC error** is `pin_to_pin` on U2 pin 1. PGOOD is an unused open-drain output, and the LM27762 datasheet says to connect it
to ground (table 4-1). KiCad treats the flag that marks GND as supplied as a power output and objects to the pair. It is
harmless and has been left visible.

Footprint dimensions were compared with the manufacturer drawings by eye and by sampled pads, not pad by pad. The Samtec
catalogue page for J3 gives no recommended pads, so that footprint was checked only against the header's outline.

## 10. Safety: what is and is not covered

Covered on paper: battery only; no connector that can reach the mains; series resistance in all ten lines; ESD clamps; keyed
connectors of different pitch; fuse; reverse-cell protection.

Not covered: defibrillation; electrosurgery; burns or fire from the cell; skin reaction; a.c. leakage; radio exposure; firmware
faults; any measurement at all.

**Before anything touches a person, a qualified person must** review this design against current standards; measure electrode
currents in normal and single-fault conditions on the built board; check the electrode-zone spacing; confirm that firmware
cannot select a higher lead-off current; check the cell's own protection. Ethics approval and consent are also needed. Remove
every electrode before connecting the SWD debugger, which links the board to a mains-powered computer.

## 11. Open issues

- U2 runs in a pulsed mode at light load, so its ripple may reach the EEG band. Measure it at TP5 and TP6.
- At start-up AVSS must not rise above ground by more than 0.2 V (SBAS499C section 7.1). Check with an oscilloscope.
- The bias loop margin depends on body-to-board capacitance, which was assumed. Test with a body model.
- Battery plug polarity is not standard. J1 pin 1 is positive. Meter the cell first; Q1 protects against a mistake.
- S1, the 1 uF capacitors and the 4.7 ohm resistors showed zero stock at LCSC on 2026-12-30.
- The priced parts total USD 151.58 (`hardware/BOM.csv`). The electrode cable, electrodes and bare board are not priced.
