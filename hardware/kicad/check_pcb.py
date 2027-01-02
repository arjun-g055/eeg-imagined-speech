"""Measure eeg_afe8.kicad_pcb and compare its pad nets with the schematic netlist. Read only.

Run with KiCad's Python: check_pcb.py            full check, exit 1 on any fault
                         check_pcb.py --rule-test break the 2 mm rule on a temporary copy and require DRC to report it
Research prototype. Not a medical device. Not evaluated for safety on people.
"""
import json
import math
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pcbnew

from gen_pcb import ANT, BATT, CLI, F, HERE, IN1, NAME, PCB, PLANES, UY, UY2

mm, OX, OY = pcbnew.ToMM, 100.0, 50.0
b = pcbnew.LoadBoard(str(PCB))
LAYERS = list(b.GetEnabledLayers().CuStack())
pads = {(f.GetReference(), p.GetNumber()): p for f in b.GetFootprints() for p in f.Pads()}
faults = []


def bare(net):
    return net.rsplit("/", 1)[-1]


def nets_match():
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([CLI, "sch", "export", "netlist", "--format", "kicadxml", "-o", f"{tmp}/n.xml",
                        str(HERE / f"{NAME}.kicad_sch")], check=True, capture_output=True)
        root = ET.parse(f"{tmp}/n.xml").getroot()
    want = {(n.get("ref"), n.get("pin")): net.get("name").replace("/IO", "{slash}IO") if net.get("name").startswith("unc")
            else net.get("name") for net in root.iter("net") for n in net.iter("node")}
    n = 0
    for f in b.GetFootprints():
        for p in f.Pads():
            key = (f.GetReference(), p.GetNumber())
            if not p.GetNumber() and not p.GetNetname():
                continue  # mounting and locating holes, paste apertures
            got, exp = p.GetNetname(), want.get(key, "(not in schematic)")
            n += 1
            if got != exp and not (got.startswith("unconnected-") and exp.startswith("unconnected-")):
                faults.append(f"pad {key}: board {got}, schematic {exp}")
    missing = want.keys() - pads.keys()
    faults.extend(f"no pad for {k}" for k in missing)
    print(f"pad nets: {n} pads compared with {len(want)} schematic pins, {len(faults)} differences")


def copper(match):
    out = [(p, f"{r}.{n}") for (r, n), p in pads.items() if n and match(p.GetNetname())]
    out += [(t, f"{'via' if t.GetClass() == 'PCB_VIA' else 'track'} {bare(t.GetNetname())}") for t in b.GetTracks()
            if match(t.GetNetname())]
    return out


def gap(s1, s2):
    """Edge-to-edge distance in mm by bisection on KiCad's own collision test."""
    lo, hi = 0.0, 80.0
    while hi - lo > 0.002:
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if s1.Collide(s2, pcbnew.FromMM(mid)) else (mid, hi)
    return hi


def shape(item):
    return item.GetEffectiveShape(next(la for la in LAYERS if item.IsOnLayer(la)))


def electrode_gap():
    elec = copper(lambda n: "/ELEC_" in n or n.endswith("BIAS_MID"))
    batt = copper(lambda n: n in BATT)
    assert elec and batt
    best = min(((gap(shape(e), shape(x)), en, xn) for e, en in elec for x, xn in batt), key=lambda v: v[0])
    print(f"electrode-side to battery-side copper, any layer seen from above: {best[0]:.2f} mm ({best[1]} to {best[2]})")
    if best[0] < 2.0:
        faults.append("electrode to battery spacing below 2 mm")
    zone = pcbnew.SHAPE_POLY_SET()
    found = [z for z in b.Zones() if z.GetZoneName() == "ELECTRODE_ZONE"]
    assert len(found) == 2
    for z in found:
        zone.Append(z.Outline())
    inside = set()
    for t, _ in copper(lambda n: True):
        if zone.Collide(t.GetPosition(), 0) or (t.Type() != pcbnew.PCB_PAD_T and zone.Collide(shape(t), 0)):
            inside.add(t.GetNetname())
    for z in b.Zones():
        if not z.GetIsRuleArea():
            for la in z.GetLayerSet().Seq():
                p = pcbnew.SHAPE_POLY_SET(z.GetFilledPolysList(la))
                p.BooleanIntersection(zone)
                if p.Area() > 0:
                    inside.add(z.GetNetname())
    names = sorted({"ELEC_*" if "ELEC_" in n else "no net" if n.startswith("unc") or not n else bare(n) for n in inside})
    print("nets in the electrode zone, all layers:", ", ".join(names))
    if set(names) - {"ELEC_*", "BIAS_MID", "GND", "no net"}:
        faults.append("foreign net in the electrode zone")


def length(net):
    return sum(mm(t.GetLength()) for t in b.GetTracks() if t.GetNetname().endswith("/" + net) and t.GetClass() != "PCB_VIA")


def vias(net):
    return sum(t.GetClass() == "PCB_VIA" and t.GetNetname().endswith("/" + net) for t in b.GetTracks())


def electrode_traces():
    for el in "F7 FC5 T7 CP5 Fz Cz FC6 CP6".split():
        i = "F7 FC5 T7 CP5 Fz Cz FC6 CP6".split().index(el) + 1
        print(f"  {el}: J2 to resistor {length('ELEC_' + el):.1f} mm, resistor to ADC {length(f'IN{i}_{el}'):.1f} mm,"
              f" vias {vias('ELEC_' + el) + vias(f'IN{i}_{el}')}")
    print(f"  REF: J2 to resistor {length('ELEC_REF'):.1f} mm, REF_IN tree total {length('REF_IN'):.1f} mm, vias {vias('REF_IN')}")
    for i, el in enumerate("EMG2_N EMG2_P EMG1_N EMG1_P VEOG_N VEOG_P HEOG_N HEOG_P".split()):
        n = f"IN{4 - i // 2}{el[-1]}_{el[:4]}"
        assert pads["J4", str(i + 1)].GetNetname().endswith("ELEC_" + el) and pads["U5", str(9 + i)].GetNetname().endswith("/" + n)
        print(f"  {el}: J4 to resistor {length('ELEC_' + el):.1f} mm, resistor to U5 {length(n):.1f} mm, vias {vias('ELEC_' + el) + vias(n)}")
    print(f"  BIAS: J2 to R21 {length('ELEC_BIAS'):.1f} mm, BIAS_MID {length('BIAS_MID'):.1f} mm,"
          f" BIASOUT total {length('BIASOUT'):.1f} mm")


def top_joined(a, z):
    """True when two pads are joined by top-layer copper alone."""
    net = a.GetNetname()
    items = [x for x, _ in copper(lambda n: n == net) if x.IsOnLayer(F) and x.GetClass() != "PCB_VIA"]
    shapes = [x.GetEffectiveShape(F) for x in items]
    for q in b.Zones():
        if q.GetNetname() == net and q.IsOnLayer(F) and not q.GetIsRuleArea():
            poly = q.GetFilledPolysList(F)
            shapes += [poly.UnitSet(i) for i in range(poly.OutlineCount())]
    seen, todo = set(), [a.GetEffectiveShape(F)]
    goal = z.GetEffectiveShape(F)
    while todo:
        s = todo.pop()
        if s.Collide(goal, 0):
            return True
        for i, t in enumerate(shapes):
            if i not in seen and t.Collide(s, 0):
                seen.add(i)
                todo.append(t)
    return False


# capacitor: supply pin(s), return pin of the ADC (hardware_design.md section 8, rule 4)
CAPS = {"C38": (54, 53), "C39": (54, 53), "C40": (59, 58), "C41": (56, 57), "C42": (21, 23), "C43": (22, 23), "C44": (19, 20),
        "C45": (48, 49), "C46": (48, 49), "C47": (50, 51), "C31": (28, None), "C32": (30, None), "C33": (55, None),
        "C34": (55, None), "C35": (26, None), "C36": (24, 25), "C37": (24, 25)}


def decoupling():
    print("ADC capacitors, pad edge to pin edge (supply pin / return pin); copper path on the top layer without a via:")
    for u, ref, hot, ret in [("U1", r, *v) for r, v in CAPS.items()] + [("U5", f"C{int(r[1:]) + 20}", *v) for r, v in CAPS.items()]:
        p, q = pads[ref, "1"], pads[u, str(hot)]
        same = top_joined(p, q)
        txt = f"  {ref}: {gap(shape(p), shape(q)):.1f} mm {'yes' if same else 'NO'}"
        if not same:
            faults.append(f"{ref} has no top-layer path to {u}.{hot}")
        r = pads[u, str(ret)] if ret else min(
            (v for (x, n), v in pads.items() if x == u and v.GetNetname() == "-2V5"), key=lambda v: gap(shape(v), shape(pads[ref, "2"])))
        ok = top_joined(pads[ref, "2"], r)
        txt += f" / {gap(shape(pads[ref, '2']), shape(r)):.1f} mm {'yes' if ok else 'NO'} ({u}.{hot}/{r.GetNumber()})"
        if not ok:
            faults.append(f"{ref} return has no top-layer path to {u}.{r.GetNumber()}")
        print(txt)


def pump():
    def xy(r, n):
        q = pads[r, str(n)].GetPosition()
        return mm(q.x), mm(q.y)
    loops = {"flying capacitor C3": [("U2", 10), ("C3", 1), ("C3", 2), ("U2", 9)],
             "input C2": [("U2", 3), ("C2", 1), ("C2", 2), ("U2", 4)],
             "negative pump output C4": [("U2", 5), ("C4", 2), ("C4", 1), ("U2", 4)],
             "negative regulator C6": [("U2", 6), ("C6", 2), ("C6", 1), ("U2", 13)],
             "positive regulator C5": [("U2", 11), ("C5", 1), ("C5", 2), ("U2", 13)]}
    print("LM27762 loops through pad centres:")
    for name, pts in loops.items():
        q = [xy(*p) for p in pts]
        per = sum(math.dist(q[i], q[i - 1]) for i in range(len(q)))
        area = abs(sum(q[i - 1][0] * q[i][1] - q[i][0] * q[i - 1][1] for i in range(len(q)))) / 2
        print(f"  {name}: perimeter {per:.1f} mm, area {area:.1f} mm2")
    ux, uy = xy("U2", 13)
    ins = [p for (r, n), p in pads.items() if r == "U1" and int(n) <= 17]
    print(f"  U2 centre to nearest ADC input pin: {min(math.dist((ux, uy), (mm(p.GetPosition().x), mm(p.GetPosition().y))) for p in ins):.1f} mm")


def planes():
    z = next(z for z in b.Zones() if z.GetZoneName() == "GND_PLANE")
    poly = pcbnew.SHAPE_POLY_SET(z.GetFilledPolysList(IN1))
    poly.Unfracture()
    tracks = sum(t.GetClass() != "PCB_VIA" and t.GetLayer() == IN1 for t in b.GetTracks())
    region = (0.5, 0.5, 37.0, UY2 + 15)
    sizes = []
    for o in range(poly.OutlineCount()):
        for h in range(poly.HoleCount(o)):
            bb = poly.Hole(o, h).BBox()
            x, y = mm(bb.GetCenter().x) - OX, mm(bb.GetCenter().y) - OY
            if region[0] < x < region[2] and region[1] < y < region[3]:
                sizes.append(mm(max(bb.GetWidth(), bb.GetHeight())))
    print(f"In1 ground plane: {poly.OutlineCount()} piece(s), {tracks} tracks; under the analogue part {len(sizes)} openings"
          f" (antipads and screw holes), widest first, mm:",
          *(f"{v:.2f}" for v in sorted(sizes, reverse=True)[:4]))
    if poly.OutlineCount() != 1 or tracks:
        faults.append("In1 is not one unbroken plane")
    for q in b.Zones():
        if not q.GetIsRuleArea():
            la = q.GetLayerSet().Seq()[0]
            f = q.GetFilledPolysList(la)
            areas = sorted((f.UnitSet(i).Area() / 1e12 for i in range(f.OutlineCount())), reverse=True)
            print(f"  pour {q.GetZoneName()} {b.GetLayerName(la)}: {len(areas)} piece(s), mm2:", *(f"{a:.1f}" for a in areas))


def antenna():
    strip = pcbnew.SHAPE_POLY_SET()
    strip.NewOutline()
    for x, y in ANT:
        strip.Append(pcbnew.FromMM(OX + x), pcbnew.FromMM(OY + y))
    n = sum(strip.Collide(shape(i), 0) for i, _ in copper(lambda n: True))
    area = 0.0
    for z in b.Zones():
        if not z.GetIsRuleArea():
            for la in z.GetLayerSet().Seq():
                p = pcbnew.SHAPE_POLY_SET(z.GetFilledPolysList(la))
                p.BooleanIntersection(strip)
                area += p.Area()
    print(f"antenna strip {ANT[1][0] - ANT[0][0]:.2f} x {ANT[2][1]:.0f} mm: {n} pads/tracks/vias, {area / 1e12:.3f} mm2 of pour, all layers")
    if n or area:
        faults.append("copper in the antenna strip")


def rule_test():
    """One +BATT track 1.5 mm from an electrode track, then +BATT and +3V0 tracks on the bottom layer inside the zone."""
    want = {"electrode_to_battery_2mm": "+BATT", "electrode_zone_nets": "Track [+3V0] on B.Cu", "electrode_guard_2mm": "Track [+BATT] on B.Cu"}
    second = {"electrode_zone_nets": "Track [+2V5] on B.Cu", "electrode_guard_2mm": "Track [+BATT] on F.Cu"}    # the same at J4
    with tempfile.TemporaryDirectory() as tmp:
        for e in ("kicad_pro", "kicad_dru"):
            (Path(tmp) / f"t.{e}").write_bytes((HERE / f"{NAME}.{e}").read_bytes())
        for net, layer, pts in (("+BATT", F, ((8.0, UY - 5.625 - 1.8), (9.0, UY - 5.625 - 1.8))),
                                ("+BATT", pcbnew.B_Cu, ((8.0, 19.0), (9.0, 19.0))), ("+3V0", pcbnew.B_Cu, ((8.0, 14.0), (9.0, 14.0))),
                                ("+2V5", pcbnew.B_Cu, ((8.0, UY2 + 7.5), (9.0, UY2 + 7.5))), ("+BATT", F, ((16.2, 53.0), (17.0, 53.0)))):
            t = pcbnew.PCB_TRACK(b)
            t.SetStart(pcbnew.VECTOR2I(*(pcbnew.FromMM(v + o) for v, o in zip(pts[0], (OX, OY)))))
            t.SetEnd(pcbnew.VECTOR2I(*(pcbnew.FromMM(v + o) for v, o in zip(pts[1], (OX, OY)))))
            t.SetWidth(pcbnew.FromMM(0.3))
            t.SetLayer(layer)
            t.SetNet(b.FindNet(net))
            b.Add(t)
        pcbnew.SaveBoard(f"{tmp}/t.kicad_pcb", b, True)
        subprocess.run([CLI, "pcb", "drc", "--severity-all", "--format", "json", "-o", f"{tmp}/d.json", f"{tmp}/t.kicad_pcb"],
                       check=True, capture_output=True)
        text = [v["description"] + " " + " / ".join(i["description"] for i in v["items"]) for v in json.loads(Path(f"{tmp}/d.json").read_text())["violations"]]
    for w, item in sorted([*want.items(), *second.items()]):
        hits = [t for t in text if w in t and item in t]
        print(f"  {w}: {len(hits)} report(s)", "e.g. " + hits[0] if hits else "")
        if not hits:
            faults.append(f"rule {w} did not fire")


if __name__ == "__main__":
    if "--rule-test" in sys.argv:
        rule_test()
    else:
        assert PLANES
        for step in (nets_match, electrode_gap, electrode_traces, decoupling, pump, planes, antenna):
            step()
    print("faults:", len(faults), *faults, sep="\n  " if faults else " ")
    sys.exit(bool(faults))
