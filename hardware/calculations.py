"""Design calculations for eeg_afe8. Run: uv run python hardware/calculations.py

Research prototype. Not a medical device. Not evaluated for safety on people.
All results are calculated, not measured. Page numbers refer to the files listed in hardware/datasheets/SOURCES.md.
"""
import numpy as np

K, T = 1.380649e-23, 310.0          # Boltzmann constant; body temperature is the conservative choice for noise
R_E, C_DIFF = 160e3, 220e-12        # R11-R19, C21-C28; C71-C74
R_X = 390e3                            # R51-R58, EOG and EMG lines
R_BIAS = 2 * R_E                    # R20 + R21 in series
R_FB, C_FB = 1e6, 10e-9            # R10, C12
R_FILT = 4.7                        # R6, R7
TOL = 0.01                          # all resistors 1 %
GAIN, FS, F_MOD = 12, 250, 1.024e6  # default gain, samples/s, modulator clock (SBAS499C p.9)
F_LO, F_HI = 0.5, 40.0              # decoder band (documentation/interfaces.md)
V_BAT = (3.3, 3.7, 4.2)             # firmware cut-off, nominal, full
LIMIT_SFC, LIMIT_NC = 50e-6, 10e-6  # d.c. patient auxiliary current: IEC 60601-1:2005 Table 3 p.171, see hardware_design.md

rows = []


def show(name, value, unit, note="", ok=None):
    rows.append(ok)
    print(f"  {name:<58}{value:>10.4g} {unit:<8}{'' if ok is None else 'ok  ' if ok else 'FAIL'} {note}")


def par(*r):
    return 1 / sum(1 / x for x in r)


print("Supply rails (LM27762 VFB p.5, dividers 110k/100k, IAVDD typ. p.10: ADS1299 7.14 mA, ADS1299-4 4.06 mA)")
i_avdd = 7.14e-3 + 4.06e-3             # U1 + U5
k = 1 + 110 / 100
kmin, kmax = 1 + 110 * (1 - TOL) / (100 * (1 + TOL)), 1 + 110 * (1 + TOL) / (100 * (1 - TOL))
pos, neg = 1.2 * k, 1.22 * k
span = pos + neg - 2 * i_avdd * R_FILT
span_min = (1.182 + 1.202) * kmin - 2 * i_avdd * R_FILT * 1.1
span_max = (1.218 + 1.238) * kmax
show("+2V5 at the regulator", pos, "V")
show("-2V5 at the regulator", -neg, "V")
show("AVDD - AVSS, typical at the ADC", span, "V")
show("AVDD - AVSS, minimum", span_min, "V", "needs >= 4.75 V (SBAS499C sec. 7.3)", span_min >= 4.75)
show("AVDD - AVSS, maximum", span_max, "V", "needs <= 5.25 V", span_max <= 5.25)
show("+3V0 headroom at 3.3 V battery", 3.3 - 3.0, "V", "TPS7A20 needs VOUT + 0.3 V", 3.3 - 3.0 >= 0.3 - 1e-9)
show("-2V5 regulator headroom at 3.3 V battery", 3.3 - 25 * 11.6e-3 - neg, "V", "25 ohm charge pump (Fig. 5-4)",
     3.3 - 25 * 11.6e-3 - neg > 0.2)

print("\nStart-up: how far AVSS rises above ground while -2V5 lags +2V5 (limit +0.2 V, SBAS499C sec. 7.1)")


def avss_peak(lag, c8, diode=True, hold=600e-6):
    """RC model: +2V5 rises in 5 us; R6, R7, C7, C8 + C75; 6.8 uF +20 % from AVDD to AVSS (C38-C44, C58-C64); both ADCs."""
    dt, vp, vn, peak = 2e-7, 0.0, 0.0, 0.0
    cd, cp = 1.2 * 6.8e-6, 10e-6
    for t in np.arange(0, hold, dt):
        i_adc = i_avdd * min(1, vp / 2.5)
        i_p = (2.52 * min(1, t / 5e-6) - vp) / R_FILT - i_adc
        raw = -2.56 * (1 - np.exp(-(t - lag) / 15e-6)) if t > lag else vn      # OUT- is not driven before the lag
        i_n = (raw - vn) / R_FILT + i_adc
        if diode and vn > 0:                               # D5 and D8, BAT60A maximum: 0.15 V at 10 mA, 0.23 V at 100 mA
            i_n -= 2 * 10e-3 * 10 ** ((vn - 0.15) / 0.08)
        dvp, dvn = np.linalg.solve([[cp + cd, -cd], [-cd, c8 + cd]], [i_p, i_n]) * dt
        vp, vn = vp + dvp, vn + dvn
        peak = max(peak, vn)
    return peak


for lag in (20e-6, 40e-6):
    show(f"C8 10 uF without D5, lag {lag * 1e6:.0f} us", avss_peak(lag, 10e-6, False), "V", "the first design")
for lag, text in ((20e-6, "lag 20 us"), (40e-6, "lag 40 us"), (1, "-2V5 never starts")):
    v = avss_peak(lag, 2 * 47e-6 * 0.8 * 0.85)  # tolerance, then X5R over temperature
    show(f"C8 + C75 94 uF -32 % with D5, D8, {text}", v, "V", "", v < 0.2)

print("\nInput range and resolution (SBAS499C eq. 8 and eq. 4 p.23)")
fs_v = 4.5 / GAIN
lsb = 2 * 4.5 / GAIN / 2**24
cm = span_min / 2 - 0.2 - GAIN * 0.3 / 2
show("full scale at gain 12, plus and minus", fs_v * 1e3, "mV", "electrode offset allowed for: 300 mV", fs_v > 0.3)
show("full scale at gain 24, plus and minus", 4.5 / 24 * 1e3, "mV", "why gain 24 is not the default")
show("LSB", lsb * 1e9, "nV")
show("common-mode range left with 300 mV offset, plus and minus", cm, "V", "held near 0 V by the bias loop", cm > 0.3)
show("offset from 300 pA input bias current", 300e-12 * R_E * 1e6, "uV")

print("\nNoise, 0.5-40 Hz, input referred")
band = F_HI - F_LO
en = np.sqrt(4 * K * T * R_E)
n_r = en * np.sqrt(2 * band)                    # signal and reference resistor
n_adc = 0.16e-6 * np.sqrt(band / 65)            # Table 1 p.16: 0.16 uVrms in 65 Hz at gain 12, taken as white
n_tot = np.hypot(n_r, n_adc)
show("one series resistor", en * 1e9, "nV/rtHz")
show("signal + reference resistors", n_r * 1e6, "uVrms")
show("ADS1299 at gain 12", n_adc * 1e6, "uVrms")
show("total", n_tot * 1e6, "uVrms", "own target < 0.5; electrode noise is extra", n_tot < 0.5e-6)

print("\nInput filter")
fc = 1 / (2 * np.pi * 2 * R_E * C_DIFF)
att = 20 * np.log10(np.hypot(1, F_MOD / fc))
droop = -20 * np.log10(np.hypot(1, F_HI / fc))
f_ref = 1 / (2 * np.pi * (R_E + 8 * R_E) * C_DIFF)     # same signal on all eight channels: REF carries 8 currents
droop8 = -20 * np.log10(np.hypot(1, F_HI / f_ref))
xtalk = 20 * np.log10(2 * np.pi * F_HI * C_DIFF * R_E)
cm2dm = 20 * np.log10(2 * np.pi * 60 * R_E * 7 * 20e-12)  # REF pin load 8 x 20 pF against 20 pF on a channel
show("corner, one channel driven", fc, "Hz")
show("corner, all channels driven alike", f_ref, "Hz")
show("attenuation at the 1.024 MHz modulator clock", att, "dB", "first alias band", att > 40)
show("droop at 40 Hz, worst case", droop8, "dB", "", droop8 > -0.1)
show("coupling between channels through R19 at 40 Hz", xtalk, "dB", "", xtalk < -35)
show("60 Hz common mode turned into signal, before bias drive", cm2dm, "dB", "", cm2dm < -35)

fx = 1 / (2 * np.pi * 2 * R_X * C_DIFF)
show("EOG and EMG inputs: corner", fx, "Hz", "facial EMG to 450 Hz", fx > 450)
show("EOG and EMG inputs: attenuation at the modulator clock", 20 * np.log10(np.hypot(1, F_MOD / fx)), "dB")
show("EOG and EMG inputs: noise of the two resistors, 0.5-450 Hz", np.sqrt(4 * K * T * 2 * R_X * 449.5) * 1e6, "uVrms")

print("\nBias loop (gain set by 330k per input, eq. 11; 16 inputs; amplifier GBW 100 kHz p.9)")
f = np.logspace(0, 6, 60001)
s = 2j * np.pi * f
z_in, z_fb = 330e3 / 16, 1 / (1 / R_FB + s * C_FB)
amp = 2 * np.pi * 100e3 / s
h = (z_fb / z_in) / (1 + (1 + z_fb / z_in) / amp)
show("gain at 60 Hz", abs(np.interp(60, f, abs(h))), "")
for c_body in (50e-12, 200e-12, 500e-12):
    body = 1 / (1 + s * R_BIAS * c_body)
    sense = 0.5 / (1 + s * R_E * 20e-12) + 0.5 / (1 + s * R_E * 180e-12)
    loop = h * body * sense
    i = np.argmax(abs(loop) < 1)
    pm = 180 + np.degrees(np.unwrap(np.angle(loop)))[i]
    show(f"phase margin, body to board {c_body * 1e12:.0f} pF", pm, "deg", f"crossover {f[i]:.0f} Hz", pm > 45)

print("\nD.c. fault current through one electrode, resistors at -1 %, body resistance taken as 0")
r, rb, bat, cp = R_E * (1 - TOL), R_BIAS * (1 - TOL), 4.2, 4.2
v_adc, v_all = span_max, bat + cp
rx = R_X * (1 - TOL)
others = par(r / 8, rx / 8)                         # the other eight EEG and reference lines, and eight EOG and EMG lines
one_vs_rest = r + par(others, rb)                  # the bias line can also carry return current
all_in = par(r / 9, rx / 8)
single = {
    "ADC input stuck at a rail, BIAS at the other": v_adc / (r + rb),
    "two inputs at opposite rails": v_adc / (2 * r),
    "ADCs failed: one input against all other lines": v_adc / one_vs_rest,
    "ADCs failed: all 17 inputs against BIAS": v_adc / (all_in + rb),
    "as above with R20 or R21 shorted": v_adc / (all_in + rb / 2),
    "one series resistor shorted, that input at a rail": v_adc / par(others, rb),
    "+BATT touches the chip side of one resistor": (bat + span_max / 2) / one_vs_rest,
    "U2 shorted (rails +4.2/-4.2 V) and both ADCs failed with it": v_all / one_vs_rest,
}
for name, i_f in single.items():
    if name.startswith("one series"):            # two faults: resistor and ADC. Listed so that nobody assumes it is covered
        show(name, i_f * 1e6, "uA", "two independent faults, NOT covered")
    else:
        show(name, i_f * 1e6, "uA", "limit 50", i_f < LIMIT_SFC)
show("same worst case with 160k in the EOG and EMG lines", v_all / (r + par(r / 16, rb)) * 1e6, "uA", "why R51-R58 are 390k")
show("same worst case with 100k instead of 160k", v_all / (99e3 + par(99e3 / 8, rx / 8, 198e3)) * 1e6, "uA", "why R is 160k")
touch = (bat + span_max / 2) / rb + (bat - span_max / 2 - 0.3) / others     # other inputs clamp at AVDD + 0.3 V
show("+BATT touches electrode-side copper", touch * 1e6, "uA", "single fault, NOT covered by R: prevented only by spacing")
touch3 = (3.045 + span_max / 2) / rb + max(0, 3.045 - span_min / 2 - 0.3) / others
show("+3V0 touches electrode-side copper", touch3 * 1e6, "uA", "so the 2.0 mm rule covers battery-side nets", touch3 < LIMIT_SFC)
show("lead-off source set to 24 uA (+20 %) by mistake", min(28.8e-6, span_max / one_vs_rest) * 1e6, "uA",
     "above the 10 uA normal limit: firmware must block it")
show("lead-off source at 6 nA (+20 %)", 7.2e-3, "uA", "limit 10", 7.2e-9 < LIMIT_NC)
show("normal leakage: 300 pA input + 0.5 nA ESD", 0.8e-3, "uA", "limit 10", 0.8e-9 < LIMIT_NC)

print("\nRadio (Nordic S140 throughput table: 702.8 kbit/s at LE 1M, 50 ms interval, MTU 247)")
rate = (2 * 24 + 12 * 24) * FS
show("payload, 12 channels and two status words", rate / 1e3, "kbit/s")
show("share of the published LE 1M throughput", rate / 702.8e3 * 100, "%", "", rate < 0.25 * 702.8e3)
show("SPI time per sample at 2 MHz", 336 / 2e6 * 1e6, "us", "of 4000 us", 336 / 2e6 < 0.1 / FS)

print("\nPower")
budget = {"ADC analogue, both rails (11.2 mA each)": 22.4, "LM27762 quiescent": 0.39, "ADC digital": 1.54,
          "nRF52840 average (estimate, not measured)": 4.0, "LED on": 1.0, "D5, D8 reverse current (25 C maximum at 5 V)": 2.0, "three pull-downs held high": 0.9}
total = sum(budget.values())
for name, ma in budget.items():
    show(name, ma, "mA")
show("total", total, "mA")
show("run time, 500 mAh cell, 80 % usable", 0.8 * 500 / total, "h", "", 0.8 * 500 / total > 8)
i_max = (total - 4 + 16.4 + 3.3) * 1e-3          # radio at +8 dBm and CPU running
show("peak current", i_max * 1e3, "mA", "PTC holds 200 mA", i_max < 0.1)
drop = i_max * (2.6 + 0.085)
show("drop across F1 and Q1 at peak", drop * 1e3, "mV", "", drop < 0.15)
p_u2 = (4.2 - pos) * 11.4e-3 + (4.2 - neg) * 11.4e-3 + 4.2 * 0.39e-3
p_u3 = (4.2 - 3.0) * 27e-3
show("U2 dissipation at 4.2 V", p_u2 * 1e3, "mW", f"rise {p_u2 * 62.2:.1f} K", p_u2 * 62.2 < 10)
show("U3 dissipation at 4.2 V, peak load", p_u3 * 1e3, "mW", f"rise {p_u3 * 187.1:.1f} K", p_u3 * 187.1 < 10)
show("battery sense at 4.2 V", 2.1, "V", "ADC range 0 to 3.0 V", True)

checks = [r for r in rows if r is not None]
print(f"\n{sum(checks)} of {len(checks)} margins pass")
assert all(checks), "a margin failed, see FAIL above"
