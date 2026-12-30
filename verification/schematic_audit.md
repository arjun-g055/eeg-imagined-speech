# Schematic audit: eeg_afe8, gate before PCB layout

**Research prototype. Not a medical device. Not evaluated for safety on people.**
Agent F, 2026-12-30. Everything here is a paper check: nothing was built, simulated in SPICE or measured.

**Verdict: pass with fixes.** No BLOCKER. Three MAJOR findings; M1 and M2 should be settled before placement starts, because
they change a part or a layout rule.

Page numbers are PDF pages. "ADS" is SBAS499C, "LM" is SNVSAF7C. Scripts: `check_u_pins.py`, `check_bom.py`, `dump_netlist.py`,
`pads.py`, `lcsc_check.py`, `hw_calc.py`, all in `verification/`. `hw_calc.py` was run before `calculations.py` was opened.

## Findings

### M1. MAJOR: start-up can push AVSS close to, or past, its absolute maximum
- Limit: AVSS may be at most 0.2 V above DGND (ADS p.7).
- U2 enables both outputs together. LM p.7, figure 5-10, shows OUT- starting to fall roughly 20 us after OUT+ rises (read from a
  plot at 200 us per division, so about +/-10 us). In that gap, 3.4 uF between AVDD and AVSS (C38-C44) pulls AVSS up
  against C8 (10 uF).
- My estimate of the peak: +0.08 V at 10 us, **+0.16 V at 20 us**, +0.22 V at 30 us, +0.27 V at 40 us. This is a simple RC model,
  not SPICE. It does not prove a violation; it shows that there is no dependable margin. It happens at every switch-on.
- `hardware_design.md` section 11 only says to check it with an oscilloscope, after the board exists.
- Resolve: raise C8 to 22 uF (+0.12 V at 30 us) or 47 uF (+0.06 V). C8 sits behind R7, so U2's own output capacitor is
  unchanged. Also reserve a low-drop Schottky footprint, anode on -2V5 and cathode on GND, and keep the oscilloscope check.

### M2. MAJOR: a single fault exceeds the project's own limit, and its only barrier has no number
- +BATT touching electrode-side copper gives 87 uA (author) or 90 uA (mine) against the 50 uA comparison value. The document states
  this openly. `VNEG_CP` (-4.2 V) is the same hazard.
- The barrier is spacing, but section 8 rule 1 says only "keep the widest practical gap". That cannot be checked by DRC.
- Resolve: before placement, set a numeric clearance between {`ELEC_*`, `BIAS_MID`} and every supply net, enforce it as a DRC rule on all
  layers, and record why the number was chosen. A qualified person must still review it. I will check it at the PCB audit.

### M3. MAJOR (supply, not circuit): parts that cannot be bought today from the listed source
- Zero stock at LCSC, read live 2026-12-30 16:53 EST: C15849 (1 uF, nine places), C23164 (4.7 ohm, R6 and R7), C221841 (S1).
  SparkFun showed two MDBT50Q-1MV2 left.
- Resolve: name an in-stock alternative for each. S1 matters before layout, because another switch means another footprint.

### Minor
| # | Finding | Evidence | Resolve |
|---|---|---|---|
| m1 | C31 (100 uF, VCAP1) is X5R. TI advises tantalum or C0G where the board vibrates, because VCAP1 noise reaches the result. A head-worn board moves, and signals are DC-coupled on large offsets. Not mentioned in the design document. | ADS p.70 | Choose tantalum now (its footprint differs) or record the risk |
| m2 | Common mode becomes signal at -41 dB (60 Hz) because REF_IN carries eight input loads and each channel one. The ADC's 110 dB must never be quoted for the board. | ADS p.9, `hw_calc.py` | Accept; state that 50/60 Hz must be filtered digitally; measure |
| m3 | J3 pads differ from Samtec's: KiCad 2.40 x 0.74 mm, 6.30 mm overall; Samtec 2.79 x 0.74 mm, 6.86 mm overall. Leads span 5.84 mm, so the toe is 0.23 mm and not 0.51 mm. Solderable, less margin. Pitch and numbering agree. | Samtec FTSH-1XX-XX-XXX-DV footprint rev. G, sheet 1, from a [copy at DESY](https://www.zeuthen.desy.de/~sulanke/Projects/ICECUBE/mDOM/mainboard/datasheets/con_1.27mm_2x5_st_hdr_smd_SAMTEC_FTSH.pdf) | Use Samtec's pads or accept in writing |
| m4 | LED numbering is opposite: Everlight terminal 1 is the **anode**, KiCad pad 1 is the **cathode**. The circuit is right; assembly by terminal number would reverse it. | Everlight p.6 | Mark the cathode on silkscreen; add a BOM note |
| m5 | nCS, ADC_SCLK and ADC_DIN have no pull resistor, so they float until firmware runs and while U4 is programmed. TI says not to float digital inputs. | ADS p.61, p.70 | Pull nCS up and SCLK, DIN down, or accept in writing |
| m6 | AVDD pins 19 and 56 get only 100 nF (C44, C41). The pin table asks for 1 uF at AVDD pins. Figure 78 shows one 1 uF + 0.1 uF pair per rail, so this is a recommendation missed, not an error. | ADS p.6, p.71 | Make C41 and C44 1 uF, or place C40 and C42 very close |
| m7 | Bias margin was checked only to 500 pF with 330k internal resistors. The datasheet also shows 220k. My phase margin: 500 pF, 55 deg (330k) or 45 deg (220k); 1 nF, 42 or 34 deg; 2 nF, 32 or 25 deg. Stable, but it can ring. | ADS p.67 fig. 73, p.68 | State both values; keep C12 changeable |
| m8 | Run time of 18.5 h assumes no light-load loss in the charge pump. LM figure 5-9 shows low efficiency near 10 mA. With an assumed 3-6 mA loss I get 15-17 h. | LM p.7 | Say "about 15-18 h, not measured" |
| m9 | The Nordic current figures and the S140 throughput table are cited, but neither file nor URL is in `SOURCES.md`. I could not trace them. | `SOURCES.md` | Add the sources |
| m10 | "Reset after VCAP1 is above 1.1 V" cannot be seen by firmware, and VCAP1 has no test pad. | ADS p.70 | Add a pad, or use a long fixed delay and measure once |

## ERC
One error, zero warnings, exit code 5: U2 PGOOD (open drain) on GND. The datasheet says "Connect to ground if not used" (LM p.3) and
repeats it on p.8, p.12 and p.13. The connection is **correct** and the author's explanation holds.

## Answers to the lead's questions
- **SRB1 or SRB2: SRB1 is right.** ADS figure 73 (p.67) and p.68 put the reference on SRB1, which MISC1 bit 5 connects to all *inverting*
  inputs (p.59). Output is electrode minus reference. Figure 18 (p.20) shows SRB2 switching to the *positive* side, so using it
  would mean electrodes on INxN and inverted polarity.
- **BIASREF on GND with the internal reference selected:** no conflict. Figure 33 (p.28) shows a separate switch that disconnects the pin.
- **ESD leakage through 160k:** acceptable. Maximum 0.5 nA at 2.5 V, 25 C (TPD4E1B06 p.5; no hot figure is given). The clamps are on the
  electrode side, so this current does not cross the 160k. ADC input current of 300 pA gives about 0.05 mV.
- **Does 220 pF spoil common-mode rejection by mismatch?** No. It is differential, as TI recommends (p.68). 1 % resistor mismatch with 20 pF
  gives about -92 dB. The shared reference node dominates (m2).
- **Lead-off:** usable for "connected or not". 6 nA drops 0.96 mV in 160k, and at least 4.3 nA remains after clamp leakage. Contact
  impedance is poor: a 20k contact adds 120 uV to 1920 uV, and 1 % resistor tolerance is 19 uV.
- **Anti-alias:** adequate on paper. 2.26 kHz corner, 53 dB at fMOD = 1.024 MHz (p.24, p.68).
- **Bias through 320k:** adequate for a battery device. It limits its own fault current to 15 uA; gain is 12.4 at 60 Hz (see m7).

## Independent recalculation
| Quantity | Mine | Author |
|---|---|---|
| ADC analogue supply, min / typ / max | 4.89 / 5.02 / 5.21 V | 4.88 / 5.01 / 5.21 V |
| Input against the other eight | 29.1 uA | 29 uA |
| +BATT on the chip side | 38.2 uA | 38 uA |
| Rails at +/-4.2 V | 47.0 uA | 47 uA |
| Bias electrode, ADC failed | 15.4 uA | 16 uA |
| One electrode resistor shorted and ADC failed (two faults) | 277 uA | 263 uA |
| Noise, 0.5-40 Hz | 0.47 uVrms | 0.48 uVrms |
| Range at gain 12; common-mode window with 300 mV offset | +/-375 mV; +/-0.5 V | +/-375 mV; not given |
| BLE payload | 54 kbit/s | 54 kbit/s |

The resistors make almost four times the ADC's noise. That is the price of the current limit and is stated.

**50 uA limit:** confirmed in the linked excerpt, IEC 60601-1:2005 table 3, printed page 171 (PDF p.88): patient auxiliary current, d.c.,
10 uA normal and 50 uA single fault. The current edition was not checked. No compliance claim was found in the document or the schematic.

## Checked and correct
- **Pins: 164 of 164 match the manufacturers' tables:** U1 64, U2 13, U3 5, U4 61, D1-D3 18, Q1 3. I typed the tables from the datasheets, not from
  the symbols or `expected_netlist.csv`.
- **ADS1299:** RESV1 and DAISY_IN to DGND; NC and RESERVED open; GPIOs through 10k; CLKSEL high; VREFN to AVSS; VCAP and VREFP values;
  3.0 V logic on both sides; +3V0 rises last. Register values in section 7 match the register maps (CONFIG1-4, LOFF, CHnSET, MISC1) and table 6.
- **U2:** feedback values and the 50k minimum, all five capacitors, enables (p.3-5, p.13-16). **U3:** pins, 1 to 200 uF output range, enable
  threshold 0.9 V, dropout 145 mV maximum at 300 mA (p.4-7).
- **Q1:** drain to battery, source to load, gate to GND. The body diode conducts toward the load, so a reversed cell is blocked.
- **U4:** VDD tied to VDDH as in module section 8.3; SPI avoids the pins marked low-frequency only (p.16-19).
- **Footprints, pad count, numbering, pitch and size:** U1, U2 (exact match to LM p.28), U3, D1-D3, J2, J1 (hole and pitch), S1; U4 all 61 positions against
  module p.7 and p.10. U1 has no TI land pattern in this datasheet: pads were compared with the package outline (p.81).
- **Safety constraints:** no USB, charger or mains path. D+ and D- are open and VBUS is on GND. SWD is marked bench only. J2 (1.25 mm) cannot mate with J1 (2.0 mm).
- **BOM:** 87 references match the schematic in value, MPN, footprint and quantity. All 29 LCSC lines had the stated MPN, value, package and price. Total recomputed: USD 151.58.
  SparkFun (USD 8.95) and Adafruit (USD 7.95) confirmed.
- **ADS1299 price, read 2026-12-30:** LCSC USD 127.83, 413 in stock. DigiKey Canada CAD 181.45 for one, **0 in stock**, 1,196 expected 3 June 2027.
  So the BOM price is genuine and not an outlier. A search result quoted USD 86.00 at DigiKey US, but it was undated and the page refused access.
- All datasheet checksums match `SOURCES.md`. All five schematic pages were rendered and viewed at 80 dpi: no overlaps seen, correct label.

## Not checked
- Polarity of the Adafruit 1578 plug against J1 pin 1. Adafruit says only that it matches its own boards. Meter it; Q1 protects.
- The datasheets of the passives, including capacitance lost under d.c. bias (C2, C4, C5, C6).
- Mouser and TI prices (page timed out; no price shown). Current edition of IEC 60601-1.
- U2 ripple in the EEG band, radio interference, a.c. leakage, and anything that needs hardware or SPICE.
- Pin 1 side of J1 and J2 relies on KiCad's library agreeing with JST drawings viewed "from the connector mounting surface".

Schematic audited (SHA-256, first 12): root 013ecbf6ec4a, adc 46d953d3ed94, electrodes 28afaa8898d1, mcu 515fa93d6190, power b5c6fcc40905.
