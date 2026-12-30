"""Independent recalculation for the eeg_afe8 schematic. Written before reading hardware/calculations.py.
Inputs come from the datasheets (page numbers in schematic_audit.md). Assumed values are marked ASSUMED."""
import numpy as np
pi = np.pi
par = lambda *r: 1 / sum(1 / x for x in r)
R, RB, C = 160e3, 320e3, 220e-12

print("RAILS (LM27762 Vfb 1.182/1.2/1.218, 1.202/1.22/1.238; 110k/100k 1 %; 4.7 ohm, 7.14 mA)")
drop = 4.7 * 7.14e-3
for n, vp, vn, k in (("min", 1.182, 1.202, 1.1 * .99 / 1.01), ("typ", 1.2, 1.22, 1.1), ("max", 1.218, 1.238, 1.1 * 1.01 / .99)):
    p, m = vp * (1 + k), vn * (1 + k)
    print(f"  {n}: +{p:.3f} -{m:.3f} chip supply {p + m - (0 if n == 'max' else 2 * drop):.3f} V (allowed 4.75-5.25)")
print(f"  VREFP headroom under AVDD at min: {1.182*(1+1.1*.99/1.01)+1.202*(1+1.1*.99/1.01)-2*drop-4.5:.2f} V")

print("FAULT CURRENT, worst electrode, body 0 ohm (limit quoted 50 uA d.c. single fault)")
ret9 = par(*[R] * 8, RB)      # eight 160k lines and the bias line in parallel
for n, v, r in (("one input rail, bias other rail, 5.21 V", 5.21, R + RB),
                ("one input against all others, 5.21 V", 5.21, R + ret9),
                ("+BATT 4.2 V on chip side, others at -2.63", 4.2 + 2.63, R + ret9),
                ("rails +4.2/-4.2", 8.4, R + ret9), ("bias line, rails 5.21 V", 5.21, RB + R / 9),
                ("R20 or R21 shorted alone, BIASOUT at rail, body on GND", 2.63, R),
                ("elec resistor shorted and ADC failed", 5.21, par(*[R] * 8, RB))):
    print(f"  {n}: {v / r * 1e6:.1f} uA")
i = (4.2 - (2.52 + .3)) / R * 8 + (4.2 + 2.63) / RB
print(f"  +BATT on electrode side: {i*1e6:.0f} uA (other ADC inputs clamp at AVDD+0.3 V)")

print("NOISE 0.5-40 Hz")
nr = np.sqrt(4 * 1.38e-23 * 300 * 2 * R * 39.5)
na = 0.16e-6 * np.sqrt(39.5 / 65)
print(f"  resistors {nr*1e6:.3f}, ADC about {na*1e6:.3f}, total {np.hypot(nr, na)*1e6:.3f} uVrms = {6.6*np.hypot(nr, na)*1e6:.1f} uVpp")
print(f"  with 100k: {np.hypot(nr*np.sqrt(100/160), na)*1e6:.3f}; reference resistor share common to all channels {nr/np.sqrt(2)*1e6:.3f}")

print("FILTER")
f1, f8 = 1 / (2 * pi * 2 * R * C), 1 / (2 * pi * 9 * R * C)
att = lambda f, fc: 10 * np.log10(1 + (f / fc) ** 2)
print(f"  corner {f1:.0f} Hz alone, {f8:.0f} Hz for a signal common to 8 channels; at 40 Hz {att(40, f1):.4f}/{att(40, f8):.3f} dB; at 1.024 MHz {att(1.024e6, f1):.0f} dB")

print("COMMON MODE TO DIFFERENTIAL, 60 Hz")
for cin in (20e-12, 30e-12):   # 20 pF typical per input; 30 pF ASSUMED with board and package
    w = 2 * pi * 60
    ch, ref = R * cin, R * 8 * cin
    a = abs(1 / (1 + 1j * w * ch) - 1 / (1 + 1j * w * ref))
    b = abs(w * 0.02 * R * cin)
    # balanced: extra C to GND on each channel so that both nodes see 8*cin; 5 % capacitor, 1 % resistors, 20k electrode mismatch
    c = w * (R * 8 * cin * .05 + .02 * R * 8 * cin + 20e3 * 8 * cin)
    print(f"  {cin*1e12:.0f} pF per input: shared reference node {20*np.log10(a):.0f} dB; 1 % resistor mismatch alone {20*np.log10(b):.0f} dB; if balanced {20*np.log10(c):.0f} dB worst")
gain = lambda f: 1e6 * 16 / 330e3 / np.sqrt(1 + (2 * pi * f * 1e6 * 10e-9) ** 2)
for f in (10, 40, 50, 60): print(f"  bias loop gain at {f} Hz: {gain(f):.1f}")

print("BIAS LOOP phase margin (330k per input text eq. 11, 220k figure 73; GBW 100 kHz)")
f = np.logspace(0, 5.5, 200000); s = 2j * pi * f
for rs in (330e3, 220e3):
    for cb in (50e-12, 200e-12, 500e-12, 1e-9, 2e-9):
        cm = .5 / (1 + s * R * 20e-12) + .5 / (1 + s * R * 160e-12)
        L = 1e6 * 16 / rs / (1 + s * 1e6 * 10e-9) / (1 + s * RB * cb) / (1 + 1j * f / 100e3) * cm
        k = np.argmin(abs(abs(L) - 1)); print(f"  {rs/1e3:.0f}k Cbody {cb*1e12:.0f} pF: crossover {f[k]:.0f} Hz, PM {180 + np.degrees(np.unwrap(np.angle(L)))[k]:.0f} deg")

print("LEAD-OFF 6 nA +/-20 %")
print(f"  drop in 160k {6e-9*R*1e3:.2f} mV; ESD clamp 0.5 nA max at 2.5 V; open line still has {6*.8-.5:.1f} nA to pull it to the rail")
print(f"  bias takes the other 7 x 6 nA through {RB/1e3:.0f}k: {42e-9*RB*1e3:.0f} mV; a.c. method: 20k contact adds {6e-9*20e3*1e6:.0f} uV to {6e-9*2*R*1e6:.0f} uV, 1 % R tolerance is {6e-9*3200*1e6:.0f} uV")

print("RANGE gain 12: +/-%.0f mV; common-mode window at 300 mV: +/-%.2f V" % (4500 / 12, 2.5 - .2 - 12 * .3 / 2))

print("CURRENT AND RUN TIME")
ia, mcu = 7.14 * 2 + 0.39, 4.0    # negative rail current is drawn from the cell too; mcu ASSUMED as in the document
for extra in (0, 3, 6):  # charge-pump light-load loss, mA, ASSUMED
    t = ia + 1 + mcu + .3 + extra
    print(f"  pump loss {extra} mA: {t:.1f} mA, {400/t:.1f} h from 500 mAh x 0.8")
print(f"BLE payload: {250*(8*3+3)*8/1e3:.0f} kbit/s")

print("AVSS AT START-UP (abs. max +0.2 V above DGND, ADS1299 p.7)")
def run(delay, cd, c8=10e-6, iq=0.0):
    dt, vp, vn, vnr, pk, t = 1e-7, 0., 0., 0., 0., 0.
    while t < 6e-4:
        src = 2.52 * min(1, t / 5e-6)
        i_p = (src - vp) / 4.7
        i_n = (vnr - vn) / 4.7
        q = iq * min(1, vp / 2.5)
        A = np.array([[10e-6 + cd, -cd], [-cd, c8 + cd]])
        d = np.linalg.solve(A, [i_p - q, i_n + q])
        vp += d[0] * dt; 
        tgt = -2.56 * (1 - np.exp(-(t - delay) / 15e-6)) if t > delay else None
        vnr = tgt if tgt is not None else vnr - (vnr - vn) / 4.7 / 2.2e-6 * dt
        vn += d[1] * dt; pk = max(pk, vn); t += dt
    return pk
for dl in (0, 10e-6, 20e-6, 30e-6, 40e-6):   # figure 5-10 of the LM27762 shows about 20 us; read from a plot at 200 us per division
    print(f"  OUT- {dl*1e6:.0f} us after OUT+: AVSS peak +{run(dl, 3.4e-6):.2f} V; with C8 = 22 uF +{run(dl, 3.4e-6, 22e-6):.2f} V; 47 uF +{run(dl, 3.4e-6, 47e-6):.2f} V")
