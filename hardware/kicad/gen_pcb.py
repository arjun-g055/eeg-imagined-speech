"""Generate eeg_afe8.kicad_pcb from the schematic netlist: placement, critical copper, grid-routed links, pours, legend.

PY=/Applications/KiCad10.0.7.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3
$PY gen_pcb.py            rebuild the board
$PY gen_pcb.py --force    also overwrite a board that was changed outside this script

Research prototype. Not a medical device. Not evaluated for safety on people.
Coordinates are millimetres from the top-left board corner. Parts right of J2 are shifted by SX.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pcbnew

HERE = Path(__file__).resolve().parent
APP = Path("/Applications/KiCad10.0.7.app/Contents")
os.environ.setdefault("KICAD10_FOOTPRINT_DIR", str(APP / "SharedSupport/footprints"))
sys.path.insert(0, str(HERE.parents[1] / "tools/kicad-pcb-placement/scripts"))
import autoroute_pcb  # noqa: E402
import pcblib  # noqa: E402
import routelib  # noqa: E402

NAME, REV = "eeg_afe8", "B"
CLI = "/usr/local/bin/kicad-cli"
PCB, PRO, DRU = (HERE / f"{NAME}.kicad_{e}" for e in ("pcb", "pro", "dru"))
STAMP, TMP = HERE / f"{NAME}_pcb.sha256", HERE / "tmp_pcb"
F, B, IN1, IN2 = pcbnew.F_Cu, pcbnew.B_Cu, pcbnew.In1_Cu, pcbnew.In2_Cu
W, H, SX = 62.0, 76.0, 1.5
UX, UY = 27.5 + SX, 15.0  # ADC centre
UY2 = 60.0  # second ADC (EOG, EMG): same x, same arrangement as U1
EY = UY2 + 3.6  # its clamps and resistors, level with pins 9-16
PX, PY = 38.5 + SX, 36.0  # LM27762 centre
MX = 52.25 + SX  # radio module centre

ELEC = ["/Electrode inputs/ELEC_*", "/Electrode inputs/BIAS_MID", "/EOG and EMG front end/ELEC_*"]
BATT = ["/Power/VBAT_IN", "/Power/VBAT_F", "/Power/VBAT_P", "/Power/Q1_G", "+BATT", "/Power/CFLY_A", "/Power/CFLY_B",
        "/Power/VNEG_CP"]  # hardware_design.md section 8, rule 1
AFE = "/ADS1299 analogue front end/"
PLANES = ["GND", "+2V5", "-2V5", "+3V0"]

# electrode zone: J2 to the electrode side of R11-R21, on every layer
EZONE = [(0.3, 6.0), (15.3, 6.0), (15.3, 7.0), (18.0, 7.0), (18.0, 8.6), (15.3, 8.6), (15.3, 23.9), (0.3, 23.9)]
EZONE2 = [(0.3, EY - 9.0), (15.3, EY - 9.0), (15.3, EY + 6.6), (0.3, EY + 6.6)]
ANT = [(MX + 4.0, 0), (W, 0), (W, 24.0), (MX + 4.0, 24.0)]  # Raytac 2.3: 3.8 mm strip, wider than the module


# ---------------------------------------------------------------- placement
def placement():
    t = {"J2": (3.2, UY, 270), "U1": (UX, UY, 0), "U4": (MX, UY, 270), "U2": (PX, PY, 0)}
    r, c = 13.5 + SX, 16.7 + SX
    for ref, y in zip(("D1", "D2", "D3"), (-4.0, 1.0, 6.0)):
        t[ref] = (9.1 + SX, UY + y, 0)
    t["R21"], t["R20"] = (r, UY - 7.2, 180), (c, UY - 7.2, 180)
    for i in range(8):
        t[f"R{18 - i}"] = (r, UY - 5.6 + 1.6 * i, 0)
        t[f"C{28 - i}"] = (c, UY - 5.6 + 1.6 * i, 0)
    t["R19"] = (r, UY + 7.2, 0)
    # capacitor rows at the ADC. Near pads face the pins; far pads share the -2V5 strip.
    top, bot = UY - 9.53, UY + 9.18
    for ref, x in {"R10": -6.2, "C12": -4.6, "C40": -2.6, "C41": -1.0, "C34": 0.6, "C33": 2.2, "C39": 3.8, "C38": 5.4,
                   "C47": 7.0}.items():
        t[ref] = (UX + x, top, 90)
    for ref, x in {"C44": -6.1, "C42": -4.5, "C43": -2.9, "C37": -1.3, "C35": 2.4, "C32": 4.2}.items():
        t[ref] = (UX + x, bot, 270)
    t["C36"], t["C31"] = (UX + 0.5, UY + 9.4, 270), (UX + 3.3, UY + 13.2, 270)
    t["C46"], t["C45"] = (UX + 7.6, UY - 4.9, 90), (UX + 9.2, UY - 4.9, 90)
    t["C8"], t["D5"] = (24.4 + SX, 29.5, 0), (24.4 + SX, 31.7, 0)
    # EOG and EMG front end
    for ref in [f"C{n}" for n in range(31, 48)]:
        x, y, rot = t[ref]
        t[f"C{int(ref[1:]) + 20}"] = (x, y + UY2 - UY, rot)
    t |= {"U5": (UX, UY2, 0), "J4": (3.2, EY - 1.25, 270), "D6": (9.1 + SX, EY - 4.0, 0), "D7": (9.1 + SX, EY + 1.0, 0),
          "C75": (28.1, UY2 + 13.6, 180), "D8": (23.6, UY2 + 14.3, 0), "R44": (35.9 + SX, UY2 - 1.25, 0), "R45": (39.0 + SX, 24.3, 0)}
    for i in range(8):
        t[f"R{51 + i}"] = (r, EY - 7.2 + 1.6 * i, 0)
    for i in range(4):
        t[f"C{71 + i}"] = (c, EY - 6.4 + 3.2 * i, 90)
    for i in range(6):
        t[f"R{38 + i}"] = (39.0 + SX, UY2 - 5.6 + 1.6 * i, 0)
    # digital pull resistors between the ADC and the module, in the ADC's pin order
    for i, ref in enumerate("R22 R27 R26 R25 R24 R36 R35 R30 R23 R29 R28 R37".split()):
        t[ref] = (39.0 + SX, 5.1 + 1.6 * i, 0)
    t["R33"] = (35.9 + SX, UY - 1.25, 0)
    x = 42.4 + SX
    t.update({"R31": (x, 12.3, 180), "R32": (x, 16.1, 180), "C49": (x, 17.7, 180), "C48": (x - 0.2, 19.8, 180),
              "C11": (49.3 + SX, 8.4, 0)})
    # LM27762, arranged as data sheet figure 7-5
    for ref, (dx, dy, rot) in {"C2": (-3.05, 0, 270), "C3": (3.05, 0, 270), "C4": (-2.9, 2.65, 0), "C5": (2.6, -2.6, 0),
                               "C6": (0.65, 2.65, 180), "R3": (-2.4, -2.6, 180), "R2": (-2.4, -4.2, 0),
                               "R4": (4.3, 2.3, 0), "R5": (4.3, 3.9, 180), "C1": (-4.9, -0.1, 270)}.items():
        t[ref] = (PX + dx, PY + dy, rot)
    for ref, (x, y, rot) in {
        "R7": (30.3, 33.5, 180), "R6": (30.3, 35.5, 180), "C7": (26.9, 35.5, 180), "S1": (57.7, 54.0, 90),
        "Q1": (39.0, 44.1, 0), "F1": (43.5, 44.0, 180), "R1": (39.6, 40.7, 0), "J1": (53.5, 46.0, 90),
        "U3": (49.5, 33.0, 0), "C9": (45.7, 32.05, 180), "C10": (53.5, 32.05, 0), "R8": (45.7, 34.0, 0),
        "R9": (45.7, 35.7, 180), "J3": (47.5, 26.6, 0), "R34": (55.0, 26.0, 0), "D4": (55.0, 28.2, 180),
        "TP1": (21.7, 39.4, 0), "TP2": (41.3, 29.9, 0), "TP3": (46.2, 41.5, 0), "TP4": (35.2, 41.2, 0),
        "TP5": (22.9, 35.5, 0), "TP6": (27.3, 32.0, 0), "TP7": (57.0, 32.0, 0), "TP8": (57.0, 36.5, 0),
        "TP9": (18.3, 29.0, 0), "TP10": (18.3, 4.6, 0), "TP11": (18.3, 25.4, 0)}.items():
        t[ref] = (x + SX, y, rot)
    return t


# ---------------------------------------------------------------- project settings and rules
def write_settings():
    """Only net classes and board rules are touched in the .kicad_pro; the rest belongs to gen_schematic.py."""
    pro = json.loads(PRO.read_text())
    ns = pro["net_settings"]
    base = next(c for c in ns["classes"] if c["name"] == "Default")
    extra = {"Electrode": dict(clearance=0.15, track_width=0.2), "Battery": dict(clearance=0.2, track_width=0.5),
             "Supply": dict(clearance=0.15, track_width=0.3)}
    ns["classes"] = [base] + [{**base, "name": n, "priority": i, **v} for i, (n, v) in enumerate(extra.items())]
    ns["netclass_patterns"] = ([{"netclass": "Electrode", "pattern": p} for p in ELEC]
                               + [{"netclass": "Battery", "pattern": p} for p in BATT + ["/Power/V*_RAW"]]
                               + [{"netclass": "Supply", "pattern": p} for p in PLANES])
    pro.setdefault("board", {}).setdefault("design_settings", {})["rules"] = {
        "min_clearance": 0.15, "min_track_width": 0.15, "min_via_diameter": 0.5, "min_through_hole_diameter": 0.3,
        "min_via_annular_width": 0.1, "min_copper_edge_clearance": 0.4, "min_hole_to_hole": 0.25,
        "min_hole_clearance": 0.25, "min_text_height": 0.8, "min_text_thickness": 0.12}
    PRO.write_text(json.dumps(pro, indent=2) + "\n")

    def any_of(side, nets):
        return "(" + " || ".join(f"{side}.NetName == '{n}'" for n in nets) + ")"
    allowed = ELEC + ["GND", "unconnected-*"]
    not_allowed = " && ".join(f"A.NetName != '{n}'" for n in allowed)
    DRU.write_text(f"""(version 1)
# hardware_design.md section 8, rule 1. An engineering choice, not a figure from a safety standard.
(rule "electrode_to_battery_2mm"
  (constraint clearance (min 2.0mm))
  (condition "{any_of('A', ELEC)} && {any_of('B', BATT)}"))
# Clearance is judged layer by layer. These two rules also stop overlap between layers.
(rule "electrode_zone_nets"
  (constraint disallow track via pad zone)
  (condition "A.intersectsArea('ELECTRODE_ZONE') && {not_allowed}"))
(rule "electrode_guard_2mm"
  (constraint disallow track via pad zone)
  (condition "(A.intersectsArea('ELECTRODE_GUARD') || A.intersectsArea('ELECTRODE_ZONE')) && {any_of('A', BATT)}"))
""")


# ---------------------------------------------------------------- copper
class Copper(routelib.Router):
    def P(self, ref, n):
        p = next(p for p in self.fps[ref].Pads() if p.GetNumber() == str(n))
        return round(pcbnew.ToMM(p.GetPosition().x) - self.ox, 4), round(pcbnew.ToMM(p.GetPosition().y) - self.oy, 4)

    def net(self, ref, n):
        return next(p for p in self.fps[ref].Pads() if p.GetNumber() == str(n)).GetNetname()

    def wire(self, a, pts, b=None, w=0.2, layer=F):
        """Track from pad a=(ref, pin) through pts to pad b. Both pads must be on one net."""
        net = self.net(*a)
        path = [self.P(*a)] + list(pts)
        if b:
            assert self.net(*b) == net, (a, b, net, self.net(*b))
            path.append(self.P(*b))
        self.track(net, path, w, layer)

    def obstacles(self):
        obs = [(p, p.GetNetname(), True) for f in self.board.GetFootprints() for p in f.Pads()]
        return obs + [(t, t.GetNetname(), False) for t in self.board.GetTracks()]

    def free(self, x, y, r, net, layers=(F, B), clr=0.16, obs=None):
        """True if a disc of radius r at (x, y) keeps clr to other nets and stays off every pad."""
        if not (0.45 + r <= x <= W - 0.45 - r and 0.45 + r <= y <= H - 0.45 - r) or (x > MX + 3.9 - r and y < 24.2 + r):
            return False
        if MX + 2.7 - r < x and UY - 2.4 - r < y < UY - 0.6 + r:  # Raytac's own top-side keep-out
            return False
        pt = self.pt(x, y)
        for item, n, is_pad in obs or self.obstacles():
            own = n == net and n != ""
            if not is_pad and item.GetClass() == "PCB_VIA" and (item.GetPosition() - pt).EuclideanNorm() < pcbnew.FromMM(0.57):
                return False  # hole to hole
            if own and not is_pad:
                continue
            need = pcbnew.FromMM(r + (0.02 if own else clr))
            hole = is_pad and item.GetDrillSizeX() > 0
            for la in layers:
                if (item.IsOnLayer(la) or hole) and item.GetEffectiveShape(la if item.IsOnLayer(la) else F).Collide(pt, need):
                    return False
            if hole and (item.GetPosition() - pt).EuclideanNorm() < item.GetDrillSizeX() / 2 + pcbnew.FromMM(0.15 + 0.27):
                return False
        return True

    def drop(self, ref, n, dia=0.5, w=0.3, count=1):
        """Via beside a pad down to its plane, as near as the neighbours allow. Returns vias placed."""
        import math
        net, (x0, y0), obs = self.net(ref, n), self.P(ref, n), self.obstacles()
        done = 0
        for d in [0.5 + 0.1 * i for i in range(16)]:
            for a in range(0, 360, 15):
                x, y = round(x0 + d * math.cos(math.radians(a)), 3), round(y0 + d * math.sin(math.radians(a)), 3)
                if not self.free(x, y, dia / 2, net, obs=obs):
                    continue
                others = [o for o in obs if o[1] != net]
                steps = [i / 12 for i in range(13)]
                if all(self.free(x0 + (x - x0) * s, y0 + (y - y0) * s, w / 2, net, (F,), obs=others) for s in steps):
                    self.track(net, [(x0, y0), (x, y)], w)
                    self.via(net, (x, y), dia, 0.3)
                    obs = self.obstacles()
                    done += 1
                    if done == count:
                        return done
        print(f"  no room for {count - done} via(s) at {ref}.{n} {net}")
        return done


def electrode_copper(c):
    """J2 -> clamp pads -> R11-R21, one layer, every line passing its clamp on the way."""
    def y(v):
        return y0 + v
    dx = 9.1 + SX
    for d, like, j, y0, o, (l1, l2, l3, l4), rows in (
            ("D1", "D1", "J2", UY, -4.0, (1, 2, 3, 4), (("R21", 2), ("R18", 1), ("R17", 1), ("R16", 1))),
            ("D2", "D2", "J2", UY, 1.0, (5, 6, 7, 8), (("R15", 1), ("R14", 1), ("R13", 1), ("R12", 1))),
            ("D3", "D3", "J2", UY, 6.0, (9, 10, None, None), (("R11", 1), ("R19", 1), None, None)),
            ("D6", "D1", "J4", EY, -4.0, (1, 2, 3, 4), [(f"R{n}", 1) for n in range(51, 55)]),
            ("D7", "D2", "J4", EY, 1.0, (5, 6, 7, 8), [(f"R{n}", 1) for n in range(55, 59)])):
        # line 1: pad 1, then over the top of the clamp
        r = rows[0]
        ly, ty = c.P(j, l1)[1], c.P(*r)[1]
        c.wire((j, l1), [(dx - 1.8, ly), (dx - 0.84, y(o - 0.65))], w=0.2)
        up = {"D1": y(o - 1.35), "D2": y(o - 1.8), "D3": y(o - 1.4)}[like]
        up = round(up, 4)
        run = round(abs(ty - up), 4)
        if like == "D1":
            c.wire((d, 1), [(dx - 0.84, up), (dx - 0.84 + run, ty)], r)
        else:
            c.wire((d, 1), [(dx - 0.84, up + 0.3), (dx - 0.54, up), (dx + 1.6, up), (dx + 1.6 + run, ty)], r)
        # line 2: pad 2, then through the gap between the pad columns
        r = rows[1]
        ly, ty = c.P(j, l2)[1], c.P(*r)[1]
        c.wire((j, l2), [(dx - 2.1, ly), (dx - 2.1 + abs(ly - y(o)), y(o))], (d, 2))
        if like == "D3":
            c.wire((d, 2), [(dx - 0.3, y(o)), (dx, y(o + 0.3)), (dx, y(o + 0.9)), (dx + 0.3, ty)], r)
        else:
            out = y(o - 1.6) if like == "D1" else y(o - 1.35)
            c.wire((d, 2), [(dx - 0.3, y(o)), (dx, y(o - 0.3)), (dx, out + 0.3), (dx + 0.3, out), (dx + 1.45, out),
                            (dx + 1.45 + abs(ty - out), ty)], r)
        c.wire((d, 3), [(dx - 2.1, y(o + 0.6))], w=0.35)
        c.via("GND", (dx - 2.1, y(o + 0.6)), 0.6, 0.3)
        if l3 is None:
            continue
        # line 3: under pad 3, up the gap to pad 5; line 4: pad 4 from below
        r = rows[2]
        ly, ty = c.P(j, l3)[1], c.P(*r)[1]
        c.wire((j, l3), [(dx - 3.1, ly), (dx - 2.725, y(o + 1.25)), (dx - 0.4, y(o + 1.25)), (dx, y(o + 0.85)),
                            (dx, y(o + 0.3)), (dx + 0.3, y(o))], (d, 5))
        c.wire((d, 5), [(dx + 1.6, y(o)), (dx + 1.6 + abs(ty - y(o)), ty)], r)
        r = rows[3]
        ly, ty = c.P(j, l4)[1], c.P(*r)[1]
        c.wire((j, l4), [(dx + 0.84, ly)], (d, 4))
        c.track(c.net(*r), [(dx + 0.84, ly), (dx + 0.84 + abs(ty - ly), ty), c.P(*r)], 0.2)
    c.wire(("R21", 1), [], ("R20", 2))
    for j in ("J2", "J4"):
        c.drop(j, "MP", 0.6, 0.5)


def input_copper(c):
    """R11-R19 -> 220 pF -> ADC pins 1-17, one layer, no vias. REF_IN joins the odd pins under the package."""
    xe, bus = UX - 6.75, UX - 4.45
    ref = c.net("U1", 1)

    def fan(net, x0, y0, yp):
        c.track(net, [(x0, y0), (xe - abs(yp - y0), y0), (xe, yp), (UX - 5.66, yp)], 0.15)
    for i in range(8):
        r, cap, sig = f"R{18 - i}", f"C{28 - i}", str(2 + 2 * i)
        c.wire((r, 2), [], (cap, 1))
        cx, cy = c.P(cap, 1)
        c.wire((cap, 1), [(cx, cy + 0.4), (cx + 0.4, cy + 0.8)], w=0.15)
        assert c.net(cap, 1) == c.net("U1", sig) and c.net(cap, 2) == ref
        fan(c.net("U1", sig), cx + 0.4, cy + 0.8, UY - 3.25 + i)
        fan(ref, *c.P(cap, 2), UY - 3.75 + i)
        c.track(ref, [(UX - 5.66, UY - 3.75 + i), (bus, UY - 3.75 + i)], 0.2)
    rx, ry = c.P("R19", 2)
    yb = UY + 4.4
    c.track(ref, [(rx, ry), (xe - (ry - yb), ry), (xe, yb), (bus, yb)], 0.2)
    c.track(ref, [(bus, UY - 3.75), (bus, yb), (UX - 3.75, yb + 0.7), c.P("U1", 17)], 0.2)


def aux_input_copper(c):
    """R51-R58 -> 220 pF across each pair -> U5 pins 9-16, one layer, no vias. Unused inputs, pins 1-8, go to AVDD."""
    xe = UX - 6.75
    for i in range(8):
        r, cap, n = f"R{51 + i}", f"C{71 + i // 2}", 2 - i % 2
        c.wire((r, 2), [], (cap, n))
        (x0, y0), yp = c.P(cap, n), UY2 + 0.25 + 0.5 * i
        assert c.net(cap, n) == c.net("U5", 9 + i)
        c.track(c.net(cap, n), [(x0, y0), (xe - abs(yp - y0), y0), (xe, yp), (UX - 5.66, yp)], 0.15)
    bar = UX - 6.7
    for n in range(1, 9):
        c.wire(("U5", n), [(bar, UY2 - 4.25 + 0.5 * n)])
    c.track("+2V5", [(bar, UY2 - 3.75), (bar, UY2 - 0.25)], 0.25)
    for dy in (-3.4, -2.4):
        c.track("+2V5", [(bar, UY2 + dy), (UX - 7.4, UY2 + dy)], 0.25)
        c.via("+2V5", (UX - 7.4, UY2 + dy), 0.5, 0.3)


def negative_link(c):
    """-2V5 from the pour at C8 to U5, on the bottom layer. In1 stays one unbroken ground plane."""
    x, spots = UX - 3.4, []
    for px, py in ((UX - 6.2 + 0.2 * i, UY + 14.0 + 0.2 * k) for k in range(18) for i in range(30)):
        if c.free(px, py, 0.3, "-2V5", clr=0.2) and all((px - a) ** 2 + (py - b) ** 2 > 0.8 for a, b in spots):
            c.via("-2V5", (px, py), 0.6, 0.3)
            spots.append((px, py))
            if len(spots) == 2:
                break
    assert len(spots) == 2
    c.track("-2V5", [spots[0], spots[1]], 0.6, B)
    px, py = spots[1]
    c.track("-2V5", [(px, py), (24.7, py + abs(px - 24.7)), (24.7, UY2 - 10.0), (x, UY2 - 10.0 + x - 24.7), (x, UY2 + 2.0),
                     (24.2, UY2 + 2.0 + x - 24.2), (24.2, UY2 + 12.6)], 0.6, B)
    for p in ((x, UY2 - 2.0), (x, UY2 + 2.0), (24.2, UY2 + 12.6)):
        c.via("-2V5", p, 0.6, 0.3)


def adc_copper(c, u="U1", uy=UY, k=0):
    """Supply, reference and bias capacitors: pin to capacitor on the top layer without a via."""
    def go(pin, pts, end=None, w=0.2, s=1):
        """pts are (x, depth) from the ADC centre; s=-1 is the top pin row."""
        c.wire((u, pin), [(UX + x, uy + s * d) for x, d in pts], end, w)
    def cap(n):
        return f"C{n + k}"
    far_b, far_t = 9.96, 10.31
    go(19, [(-2.75, 6.45), (-3.15, 6.85), (-5.7, 6.85), (-6.1, 7.25)], (cap(44), 1))
    go(20, [(-2.25, 6.45), (-3.15, 7.35), (-4.95, 7.35), (-5.3, 7.7), (-5.3, far_b)])
    go(21, [], (u, 22), 0.3)
    go(21, [(-1.75, 6.55), (-2.8, 7.6)], (cap(43), 1))
    c.wire((cap(43), 1), [], (cap(42), 1), 0.4)
    c.via("+2V5", (UX - 3.7, c.P(cap(43), 1)[1]), 0.5, 0.3)
    go(23, [(-0.75, 6.45), (-2.1, 7.8), (-2.1, far_b)])
    go(24, [(-0.25, 6.55), (-1.2, 7.5)], (cap(37), 1))
    c.wire((cap(37), 1), [(UX + 0.5, c.P(cap(37), 1)[1])], w=0.4)
    go(25, [(0.25, 6.55), (1.56, 7.86), (1.56, far_b)])
    go(26, [(0.75, 6.45), (2.3, 8.0)], (cap(35), 1))
    go(28, [(1.75, 6.45), (3.3, 8.0)], (cap(31), 1))
    go(30, [(2.75, 6.5), (4.1, 7.85)], (cap(32), 1))
    go(32, [(3.75, 6.45), (5.0, 7.7), (5.0, far_b)])
    # top row
    t = -1
    go(59, [(-1.25, 6.45), (-2.45, 7.65)], (cap(40), 1), s=t)
    go(58, [], (u, 57), 0.3)
    go(58, [(-0.75, 6.55), (-1.8, 7.6), (-1.8, far_t)], s=t)
    go(56, [(0.25, 6.5), (-0.9, 7.65)], (cap(41), 1), s=t)
    go(55, [(0.75, 6.6), (0.6, 6.75)], (cap(34), 1), s=t)
    c.wire((cap(34), 1), [], (cap(33), 1), 0.4)
    go(54, [(1.25, 6.45), (2.6, 7.8), (3.3, 7.8)], (cap(39), 1), s=t)
    c.wire((cap(39), 1), [], (cap(38), 1), 0.4)
    c.via("+2V5", (UX + 4.6, c.P(cap(39), 1)[1]), 0.5, 0.3)
    go(53, [(1.75, 6.45), (2.75, 7.45), (5.8, 7.45), (6.2, 7.85), (6.2, far_t)], s=t)
    go(50, [(3.25, 6.45), (3.9, 7.1), (6.3, 7.1), (7.0, 7.8)], (cap(47), 1), s=t)
    go(49, [(3.75, 6.45), (4.05, 6.75), (7.6, 6.75)], (cap(46), 2), s=t)
    c.track("GND", [(UX + 7.4, uy - 6.75), (UX + 7.8, uy - 7.15), (UX + 7.8, uy - far_t), c.P(cap(47), 2)], 0.2)
    c.wire((cap(46), 2), [], (cap(45), 2), 0.4)
    go(48, [(7.6, -3.75)], (cap(46), 1), 0.25)
    c.wire((cap(46), 1), [], (cap(45), 1), 0.4)
    # bias amplifier: unused on U5
    if u == "U1":
        bias_copper(c, go, far_t)
    # AVDD pin 56, supplied through the plane beside its capacitor
    for pin, x, s, net in ((56, 0.25, -1, "+2V5"), (60, -1.75, -1, "GND" if u == "U1" else "-2V5"), (31, 3.25, 1, "GND"), (51, 2.75, -1, "GND"),
                           (19, -2.75, 1, "+2V5")):
        c.wire((u, pin), [(UX + x, uy + s * 4.25)])
        if net != "-2V5":  # the top-layer pour under the chip takes it
            c.via(net, (UX + x, uy + s * 4.25), 0.5, 0.3)
    c.track("GND", [(UX + 2.75, uy - 4.25), (UX + 3.75, uy - 4.25), c.P(u, 49)], 0.2)  # C47 return, pins 49 and 51


def bias_copper(c, go, far_t):
    go(63, [], ("U1", 62), 0.2)
    go(63, [(-3.25, 6.45), (-3.55, 6.75), (-6.7, 6.75), (-7.0, 7.05), (-7.0, far_t)], ("R10", 2), s=-1)
    c.wire(("R10", 2), [], ("C12", 2))
    go(61, [(-2.25, 6.45), (-3.1, 7.3), (-4.2, 7.3), (-4.6, 7.7)], ("C12", 1), s=-1)
    c.wire(("C12", 1), [], ("R10", 1))
    c.wire(("R20", 1), [(UX - 7.0, UY - 7.2)])
    c.wire(("TP10", 1), [(UX - 7.6, 4.6), (UX - 7.0, 5.2)])


def pump_copper(c):
    """LM27762: every charge-pump current stays on the top layer next to the chip (data sheet 7.4)."""
    def p(x, y):
        return PX + x, PY + y
    c.wire(("U2", 10), [p(2.3, -0.25)], ("C3", 1), 0.25)
    c.wire(("U2", 9), [p(2.3, 0.25)], ("C3", 2), 0.25)
    c.wire(("U2", 11), [p(1.6, -0.75), p(1.8, -0.95)], ("C5", 1), 0.25)
    c.wire(("U2", 3), [p(-2.3, -0.25)], ("C2", 1), 0.25)
    c.wire(("C2", 1), [], ("C1", 1), 0.6)
    c.wire(("U2", 4), [p(-2.3, 0.25)], ("C2", 2), 0.25)
    c.wire(("U2", 4), [p(0, 0.25)], w=0.25)
    c.wire(("U2", 1), [p(0, -1.2)], w=0.25)
    c.wire(("U2", 5), [p(-1.5, 0.75), p(-1.95, 1.2)], ("C4", 2), 0.25)
    c.wire(("U2", 6), [p(-0.95, 1.9)], ("C6", 2), 0.25)
    c.wire(("U2", 7), [p(1.0, 1.7), p(2.9, 1.7)], ("R4", 1), 0.2)
    c.wire(("R4", 1), [], ("R5", 2), 0.2)
    c.wire(("U2", 2), [p(-1.6, -0.75), p(-1.6, -1.5)], ("R3", 1), 0.2)
    c.wire(("R3", 1), [], ("R2", 2), 0.2)
    c.wire(("U2", 8), [p(1.6, 0.75), p(2.05, 1.0)], w=0.2)
    c.via("+BATT", p(2.05, 1.0), 0.5, 0.3)
    c.wire(("U2", 12), [p(0.95, -1.9), p(0.7, -2.15)], w=0.2)
    c.via("+BATT", p(0.7, -2.15), 0.5, 0.3)
    for y in (-0.9, 0, 0.9):
        c.via("GND", p(0, y), 0.5, 0.3)
    c.wire(("R7", 2), [(30.0 + SX, 32.0)], ("C31", 2), 0.6)
    c.wire(("R6", 2), [], ("C7", 1), 0.6)


def zones(c):
    def around(pts):
        return [(UX + x, UY + y) for x, y in pts]
    c.zone("GND", IN1, "GND_PLANE", clearance=0.2, solid=False)
    c.zone("GND", IN2, "GND_IN2", [(0, 0), (57.6, 0), (57.6, 3.0), (21.0, 3.0), (21.0, H - 2.8), (35.0, H - 2.8), (35.0, H - 4.8), (W, H - 4.8),
                                  (W, H), (0, H)], clearance=0.2)
    c.zone("GND", IN2, "GND_IN2_PUMP", [(35.0, 34.8), (57.3, 34.8), (57.3, 49.3), (35.0, 49.3)], clearance=0.2)
    c.zone("+2V5", IN2, "P2V5", [(21.2, 3.2), (34.8, 3.2), (34.8, H - 3), (21.2, H - 3)], priority=2)
    c.zone("+3V0", IN2, "P3V0", [(35.2, 3.2), (57.6, 3.2), (57.6, 24.3), (60.6, 24.3), (60.6, H - 5), (35.2, H - 5), (35.2, 49.5),
                                 (57.5, 49.5), (57.5, 34.6), (35.2, 34.6)], priority=2)
    c.zone("GND", F, "GND_TOP", clearance=0.2)
    c.zone("GND", B, "GND_BOTTOM", clearance=0.2)
    c.zone("-2V5", F, "N2V5_ADC", around([(-3.95, -5.1), (3.95, -5.1), (3.95, 5.1), (-3.95, 5.1)]), 3, 0.2, True)
    c.zone("-2V5", F, "N2V5_TOP", around([(-3.1, -10.9), (6.4, -10.9), (6.4, -9.8), (-3.1, -9.8)]), 3, 0.2, True)
    c.zone("-2V5", F, "N2V5_FEED", around([(-6.6, 9.45), (5.4, 9.45), (5.4, 16.9), (3.2, 17.9), (3.2, 18.9), (1.6, 18.9),
                                           (1.0, 18.4), (-1.6, 18.4), (-2.2, 17.8), (-6.6, 17.8)]), 3, 0.2, True)


def zones2(c):
    def around(pts):
        return [(UX + x, UY2 + y) for x, y in pts]
    c.zone("-2V5", F, "N2V5_ADC2", around([(-3.95, -5.1), (3.95, -5.1), (3.95, 5.1), (-3.95, 5.1)]), 3, 0.2, True)
    c.zone("-2V5", F, "N2V5_TOP2", around([(-3.1, -10.9), (6.4, -10.9), (6.4, -9.8), (-3.1, -9.8)]), 3, 0.2, True)
    c.zone("-2V5", F, "N2V5_FEED2", around([(-6.6, 9.45), (5.4, 9.45), (5.4, 15.4), (-6.6, 15.4)]), 3, 0.2, True)


def rule_area(c, name, pts, layers, tracks=False, vias=False, pour=False):
    z = pcbnew.ZONE(c.board)
    z.SetIsRuleArea(True)
    z.SetZoneName(name)
    z.SetLayerSet(layers)
    z.SetDoNotAllowTracks(tracks)
    z.SetDoNotAllowVias(vias)
    z.SetDoNotAllowPads(tracks)
    z.SetDoNotAllowZoneFills(pour)
    z.SetDoNotAllowFootprints(False)
    z.Outline().NewOutline()
    for x, y in pts:
        z.Outline().Append(c.pt(x, y))
    c.board.Add(z)


def rule_areas(c):
    cu = pcbnew.LSET.AllCuMask(4)
    rule_area(c, "ELECTRODE_ZONE", EZONE, cu)
    # a 2 mm ring round the zone. It must not touch the zone, or DRC counts the ring itself as a foreign item in it.
    rule_area(c, "ELECTRODE_GUARD", [(0.1, 4.0), (20.0, 4.0), (20.0, 10.6), (17.3, 10.6), (17.3, 25.9), (0.1, 25.9), (0.1, 24.0),
                                     (15.4, 24.0), (15.4, 8.7), (18.1, 8.7), (18.1, 6.9), (15.4, 6.9), (15.4, 5.9), (0.1, 5.9)], cu)
    rule_area(c, "ELECTRODE_ZONE", EZONE2, cu)
    rule_area(c, "ELECTRODE_GUARD", [(0.1, EY - 11.0), (17.3, EY - 11.0), (17.3, EY + 8.6), (0.1, EY + 8.6), (0.1, EY + 6.7),
                                     (15.4, EY + 6.7), (15.4, EY - 9.1), (0.1, EY - 9.1)], cu)
    rule_area(c, "ANTENNA_NO_COPPER", ANT, cu, True, True, True)
    top = pcbnew.LSET()
    top.AddLayer(F)
    # no ground pour between the 160k inputs: less surface leakage and stray capacitance
    rule_area(c, "INPUTS_NO_POUR", [(16.4, 8.8), (24.9, 8.8), (24.9, 21.5), (16.4, 21.5)], top, pour=True)
    rule_area(c, "INPUTS2_NO_POUR", [(16.4, UY2 - 4.6), (24.9, UY2 - 4.6), (24.9, UY2 + 6.5), (21.5, UY2 + 6.5), (21.5, UY2 + 8.6),
                                     (16.4, UY2 + 8.6)], top, pour=True)


def legend(b):
    t = b.text
    names = ["BIAS", "CP6", "FC6", "Cz", "Fz", "CP5", "T7", "FC5", "F7", "REF"]
    for i, n in enumerate(names):
        t(n, 6.15, UY - 5.625 + 1.25 * i, 0.8, 0.15, justify="left")
    t("ELECTRODES", 4.6, 24.6, 0.8, 0.15)
    for i, n in enumerate(("M2-", "M2+", "M1-", "M1+", "V-", "V+", "H-", "H+")):
        t(n, 6.15, EY - 5.625 + 1.25 * i, 0.8, 0.15, justify="left")
        t(("EMG2-", "EMG2+", "EMG1-", "EMG1+", "VEOG-", "VEOG+", "HEOG-", "HEOG+")[i], 6.4, EY - 5.625 + 1.25 * i, 0.8, 0.15,
          layer="B.SilkS", justify="right")
    t("EOG + EMG", 4.6, EY + 7.3, 0.8, 0.15)
    t("J4: ARTIFACT MONITORING ONLY", 50.5, 66.0, 0.8, 0.15)
    t("NOT A DECODER INPUT", 50.5, 67.5, 0.8, 0.15)
    for i, s in enumerate(("Research prototype.", "Not a medical device.", "Not evaluated for", "safety on people.")):
        t(s, 1.4, 30.6 + 1.6 * i, 1.0, 0.15, justify="left")
    for i, s in enumerate(("BATTERY ONLY -", "remove battery", "to charge")):
        t(s, 6.0, 41.4 + 1.6 * i, 1.0, 0.15, justify="left")
    t(f"{NAME}  rev {REV}", 12.5, 1.6, 1.2, 0.18)
    t("+", 52.4, 46.0, 1.2, 0.2)
    t("-", 52.4, 44.0, 1.2, 0.2)
    t("J1 BATT 1S", 57.2, 40.6, 0.8, 0.15)
    t("SWD: BENCH ONLY -", 51.6, 21.4, 0.8, 0.15)
    t("NOT WHILE WORN", 51.6, 22.5, 0.8, 0.15)
    t("K", 59.0, 28.2, 0.8, 0.15)
    t("+", 29.9, 26.6, 1.0, 0.15)
    t("S1 POWER", 54.0, 54.0, 0.8, 0.15, angle=90)
    for ref, (x, y, rot) in LABELS.items():
        t(b.fps[ref].GetValue(), x, y, 0.8, 0.15, angle=rot)
    for ref, fp in b.fps.items():
        at = REFS.get(ref)
        fp.Reference().SetVisible(at is not None)
        if at:
            fp.Reference().SetTextSize(pcbnew.VECTOR2I(pcbnew.FromMM(0.8), pcbnew.FromMM(0.8)))
            fp.Reference().SetTextThickness(pcbnew.FromMM(0.15))
            fp.Reference().SetPosition(b.pt(*at[:2]))
            fp.Reference().SetTextAngleDegrees(at[2] if len(at) > 2 else 0)
            fp.Reference().SetKeepUpright(True)
    for i, s in enumerate(("Research prototype.", "Not a medical device.", "Not evaluated for safety on people.",
                           "BATTERY ONLY - remove battery to charge", "SWD: BENCH ONLY - NOT WHILE WORN",
                           f"{NAME}  rev {REV}")):
        t(s, 31.0, 27.5 + 1.9 * i, 1.2, 0.18, layer="B.SilkS")
    for i, n in enumerate(names):
        t(n, 6.4, UY - 5.625 + 1.25 * i, 0.8, 0.15, layer="B.SilkS", justify="right")


# test-point names: x, y, angle
LABELS = {"TP1": (22.8, 41.0, 0), "TP2": (42.2, 28.35, 0), "TP3": (43.4, 41.87, 0), "TP4": (35.25, 43.2, 90), "TP5": (24.4, 37.1, 0),
          "TP6": (28.8, 33.6, 0), "TP7": (58.3, 33.6, 0), "TP8": (58.5, 38.1, 0), "TP9": (19.8, 30.6, 0),
          "TP10": (19.2, 3.2, 0), "TP11": (19.8, 27.0, 0)}
# designators with room beside the part; the others are on F.Fab and in the assembly drawing
REFS = {"J2": (3.2, 5.5), "D1": (10.6, 8.7), "D2": (10.6, 13.7), "D3": (10.6, 18.7), "R21": (15.0, 6.3), "R20": (18.2, 6.3),
        "R19": (15.0, 23.7), "U1": (22.8, 8.2), "U4": (54.0, 8.3), "C11": (50.8, 6.9), "R22": (43.7, 5.1), "R27": (43.7, 6.7),
        "R26": (43.7, 8.3), "R25": (43.7, 9.9), "R31": (44.6, 11.0), "R33": (37.4, 15.2), "R30": (37.7, 16.3),
        "R23": (37.7, 17.9), "R29": (37.7, 19.5), "R28": (37.7, 21.1), "R37": (37.7, 22.7), "C48": (43.7, 21.4),
        "J3": (53.1, 23.6), "C32": (34.7, 24.2, 90), "C31": (34.7, 28.2, 90), "C8": (22.6, 29.5), "D5": (23.3, 31.7),
        "C7": (28.4, 37.1), "R6": (31.8, 36.9), "R7": (31.8, 32.1), "C1": (33.65, 35.9, 90), "R2": (35.2, 31.8), "R3": (35.2, 33.4),
        "U2": (40.1, 32.4), "C5": (42.9, 32.1), "C4": (34.9, 38.65), "R4": (47.2, 38.3), "R5": (47.2, 39.9), "R1": (38.6, 40.7),
        "Q1": (37.6, 44.4), "F1": (45.0, 46.1), "C9": (47.2, 30.9), "R8": (45.0, 34.0), "R9": (49.75, 35.7), "U3": (54.6, 34.0),
        "C10": (55.0, 30.5), "R34": (56.5, 24.7), "D4": (54.0, 28.2)}
REFS |= {f"C{28 - i}": (21.0, UY - 5.6 + 1.6 * i) for i in range(8)}
REFS |= {r: (placement()[r][0], 2.65, 90) for r in ("R10", "C12", "C40", "C41", "C34", "C33", "C39", "C38", "C47")}
REFS |= {r: (placement()[r][0], 26.95, 90) for r in ("C44", "C42", "C43", "C37")}
REFS |= {r: (placement()[r][0], UY2 - 11.92, 90) for r in ("C60", "C61", "C54", "C53", "C59", "C58", "C67")}
REFS |= {r: (placement()[r][0], UY2 + 11.95, 90) for r in ("C64", "C62")}
REFS |= {f"R{n}": (43.7, placement()[f"R{n}"][1]) for n in (38, 39, 40, 41, 42, 43, 45)}
REFS |= {"J4": (3.2, EY - 9.2), "D6": (10.6, EY - 6.3), "D7": (10.6, EY - 1.3), "U5": (22.8, UY2 - 6.8), "R44": (37.4, UY2 + 0.2),
         "C52": (34.7, UY2 + 9.2, 90), "C51": (34.7, UY2 + 13.2, 90)}


def autoroute(c):
    """Digital, control and power links on the outer layers, by the grid router in autoroute_pcb.py."""
    items = []
    for it, net, is_pad in c.obstacles():
        layers = tuple(i for i, la in enumerate((F, B)) if it.IsOnLayer(la))
        shp = it.GetEffectiveShape(F if 0 in layers else B) if layers else None
        if is_pad:
            hole = pcbnew.ToMM(it.GetDrillSizeX()) / 2
            bb = it.GetBoundingBox()
            g = [pcbnew.ToMM(v) for v in (bb.GetLeft(), bb.GetTop(), bb.GetRight(), bb.GetBottom())]
            if it.GetAttribute() == pcbnew.PAD_ATTRIB_NPTH:
                layers, extra = (0, 1), dict(clr=0.27)
            elif not net and not it.GetNumber():
                continue  # paste aperture on the exposed pad
            else:
                extra = dict(clr=0.27) if hole else {}
            if not layers:
                continue
            g = (g[0] - c.ox, g[1] - c.oy, g[2] - c.ox, g[3] - c.oy)
            kind = "rect"
            if it.GetShape() == pcbnew.PAD_SHAPE_CIRCLE:
                kind, g = "seg", ((g[0] + g[2]) / 2, (g[1] + g[3]) / 2, (g[0] + g[2]) / 2, (g[1] + g[3]) / 2, g[2] - g[0])
            items.append(dict(net=net, layers=layers, kind=kind, pad=True, it=it, shp=shp, g=g, **extra))
        else:
            q = [it.GetStart(), it.GetEnd()] if it.GetClass() != "PCB_VIA" else [it.GetPosition()] * 2
            w = it.GetWidth(F) if it.GetClass() == "PCB_VIA" else it.GetWidth()
            items.append(dict(net=net, layers=layers, kind="seg", it=it, shp=shp, via=it.GetClass() == "PCB_VIA",
                              g=(*(pcbnew.ToMM(v) - o for p in q for v, o in ((p.x, c.ox), (p.y, c.oy))), pcbnew.ToMM(w))))
    by_net = {}
    for i, it in enumerate(items):
        it["comp"] = i
        by_net.setdefault(it["net"], []).append(it)
    todo = []
    for net, its in by_net.items():  # which pieces does the scripted copper already join?
        if not net or net.startswith("unconnected-") or net in PLANES:
            continue
        changed = True
        while changed:
            changed = False
            for a in its:
                for o in its:
                    if a["comp"] < o["comp"] and set(a["layers"]) & set(o["layers"]) and a["shp"].Collide(o["shp"], 0):
                        o["comp"], changed = a["comp"], True
                    elif a["comp"] > o["comp"] and set(a["layers"]) & set(o["layers"]) and a["shp"].Collide(o["shp"], 0):
                        a["comp"], changed = o["comp"], True
        if len({i["comp"] for i in its}) > 1:
            xs, ys = [i["g"][0] for i in its], [i["g"][1] for i in its]
            todo.append((max(xs) - min(xs) + max(ys) - min(ys), net))
    analog = ("VREFP", "CLKSEL", "VREFP_B", "CLKSEL_B")

    def blocked(net):
        out = [((MX + 3.85, 0, W, 24.2), (0, 1)), ((MX + 2.7, UY - 2.4, MX + 4, UY - 0.6), (0,)), ((0, 0, 17.4, 26.0), (0, 1)),
               ((UX - 8, UY + 9, UX + 5.6, 33.5), (0,)),
               ((0, EY - 11.2, 17.4, EY + 8.8), (0, 1)), ((UX - 8, UY2 + 9, UX + 5.6, UY2 + 15.7), (0,))]  # the -2V5 pours stay whole
        if not net.endswith(analog):  # digital and power tracks stay out from under the inputs and the ADC
            out.append(((17.4, 0, UX + 3.6, UY + 10.8), (0, 1)))
            out.append(((17.4, UY2 - 11.2, UX + 3.6, UY2 + 10.8), (0, 1)))
        return out

    def width(net):
        return 0.5 if net in BATT and "CP" not in net and "Q1_G" not in net else 0.4 if "_RAW" in net or "VNEG" in net else 0.2
    def power(net):
        return net in BATT or "_RAW" in net
    for i in items:
        if power(i["net"]):
            i["clr"] = max(i.get("clr", 0), 0.2)
    grid = autoroute_pcb.Grid(W, H, items, width, blocked, lambda net: 0.2 if power(net) else 0.15)
    routed, left = grid.run([n for _, n in sorted(todo)])
    for net, its in routed.items():
        done = []
        for i in its:
            x0, y0, x1, y1, w = i["g"]
            if i.get("via"):
                near = next((v for v in done if (v[0] - x0) ** 2 + (v[1] - y0) ** 2 < 0.57 ** 2), None)
                if near:  # two paths of one net changed layer at almost the same place: share one hole
                    for la in (F, B):
                        c.track(net, [near, (x0, y0)], 0.2, la)
                    continue
                done.append((x0, y0))
                c.via(net, (x0, y0), 0.5, 0.3)
            else:
                c.track(net, [(x0, y0), (x1, y1)], w, (F, B)[i["layers"][0]])
    print(f"grid router: {len(routed)} nets joined, {len(left)} left open", *left)


def stitch(c):
    """Ground vias on a grid wherever all layers are free, after routing."""
    n, obs = 0, c.obstacles()
    y = 1.2
    while y < H:
        x = 1.2
        while x < W:
            if c.free(x, y, 0.3, "GND", clr=0.25, obs=obs) and not any(
                    lo_x - 0.6 < x < hi_x + 0.6 and lo_y - 0.6 < y < hi_y + 0.6 for lo_x, lo_y, hi_x, hi_y in NO_STITCH):
                c.via("GND", (x, y), 0.6, 0.3)
                n += 1
            x += 2.95
        y += 2.98
    print("stitching vias:", n)


NO_STITCH = [(16.4, 8.8, 24.9, 21.5), (21.4, 3.4, 36, 5.6), (22, 24, 36, 34), (UX - 5, UY - 5, UX + 5, UY + 5),
             (16.4, UY2 - 4.6, 24.9, UY2 + 8.6), (21.4, UY2 - 11.6, 36, UY2 - 9.4), (22, UY2 + 9, 36, UY2 + 16), (UX - 5, UY2 - 5, UX + 5, UY2 + 5)]


def stamp_ok():
    return not PCB.exists() or (STAMP.exists() and STAMP.read_text() == hashlib.sha256(PCB.read_bytes()).hexdigest())


def main():
    if not stamp_ok() and "--force" not in sys.argv:
        raise SystemExit(f"{PCB.name} was changed outside this script. Port the change here, or use --force.")
    TMP.mkdir(exist_ok=True)
    write_settings()
    keep_pro = PRO.read_bytes()
    blank = pcbnew.CreateEmptyBoard()
    blank.SetCopperLayerCount(4)
    pcbnew.SaveBoard(str(PCB), blank, True)
    b = pcblib.Board(str(HERE), NAME, size=(W, H), cli=CLI)
    fp_dir = os.environ["KICAD10_FOOTPRINT_DIR"]
    b._lib_dirs = lambda: {d[:-7]: f"{fp_dir}/{d}" for d in os.listdir(fp_dir) if d.endswith(".pretty")}
    b.board.SetLayerType(IN1, pcbnew.LT_POWER)
    b.board.SetLayerType(IN2, pcbnew.LT_POWER)
    b.outline(radius=2.0)
    b.sync_footprints()
    for ref, v in placement().items():
        b.place(ref, *v)
    assert set(b._placed) == set(b.fps), set(b.fps) ^ set(b._placed)
    for x, y in ((3, 3), (54, 3), (3, 44), (3, H - 3), (W - 3, H - 3)):
        b.hole(x, y, 2.2)
    b.link_schematic()
    b.fps["U4"].SetField("LCSC", "")  # the symbol has this field, empty; pcblib skips it
    b._field(b.fps["U4"], "LCSC").SetVisible(False)
    legend(b)
    pcbnew.SaveBoard(str(PCB), b.board, True)

    c = Copper(str(HERE), NAME, size=(W, H), cli=CLI)
    electrode_copper(c)
    input_copper(c)
    adc_copper(c)
    aux_input_copper(c)
    adc_copper(c, "U5", UY2, 20)
    pump_copper(c)
    negative_link(c)
    rule_areas(c)
    zones(c)
    zones2(c)
    # every other plane pad gets its own via
    scripted = {("U2", str(n)) for n in (1, 4, 13)} | {("U1", str(n)) for n in (19, 21, 22, 31, 49, 50, 51, 54, 56, 59, 60)}
    scripted |= {(r, "1") for r in ("C34", "C33", "C41", "C43", "C42", "C39", "C38")} | {("C46", "1"), ("U1", "48")}
    scripted |= {("U5" if r == "U1" else f"C{int(r[1:]) + 20}", n) for r, n in scripted if r != "U2"} | {("U5", str(n)) for n in range(1, 9)}
    big = {"C1", "C2", "C4", "C5", "C6", "C7", "C8", "C10", "D5", "C75", "D8"}
    for f in sorted(c.board.GetFootprints(), key=lambda f: f.GetReference()):
        for n in sorted({p.GetNumber() for p in f.Pads()}):
            if n and (f.GetReference(), n) not in scripted and c.net(f.GetReference(), n) in ("GND", "+2V5", "+3V0"):
                if f.GetReference() in ("D1", "D2", "D3", "D6", "D7") or (f.GetReference(), n) in (("J2", "MP"), ("J4", "MP"), ("J1", "2")):
                    continue
                c.drop(f.GetReference(), n, count=2 if f.GetReference() in big else 1)
    autoroute(c)
    stitch(c)
    pcbnew.SaveBoard(str(PCB), c.board, True)
    b.set_stackup("JLC04161H-7628")  # https://jlcpcb.com/impedance
    PRO.write_bytes(keep_pro)
    subprocess.run([CLI, "pcb", "drc", "--refill-zones", "--save-board", "--severity-all", "--schematic-parity", "--format",
                    "json", "-o", str(TMP / "drc.json"), str(PCB)], check=True, capture_output=True)
    PRO.write_bytes(keep_pro)
    STAMP.write_text(hashlib.sha256(PCB.read_bytes()).hexdigest())
    d = json.loads((TMP / "drc.json").read_text())
    print({k: len(d[k]) for k in ("violations", "unconnected_items", "schematic_parity")})


if __name__ == "__main__":
    main()
