"""Agent F: board against netlist, and electrode-to-battery copper distance. Run with KiCad's python.
usage: check_board.py board.kicad_pcb netlist.xml"""
import sys, itertools, collections, xml.etree.ElementTree as ET, pcbnew
b = pcbnew.LoadBoard(sys.argv[1]); x = ET.parse(sys.argv[2]).getroot()
want = {(n.get('ref'), n.get('pin')): net.get('name') for net in x.iter('net') for n in net.iter('node')}
fpw = {c.get('ref'): c.findtext('footprint') for c in x.iter('comp')}
got = collections.defaultdict(set); fpg = {}
for f in b.GetFootprints():
    fpg[f.GetReference()] = f.GetFPIDAsString()
    for p in f.Pads():
        if p.GetNumber(): got[f.GetReference(), p.GetNumber()].add(p.GetNetname())
bad = [(k, want.get(k), got.get(k)) for k in set(want) | set(got) if got.get(k) != {want.get(k)} and not (k not in want and got[k] == {''})]
print(len(want), 'netlist pins,', len(got), 'pads,', len(bad), 'differences', bad[:8])
print('extra/missing refs', set(fpw) ^ set(fpg), 'footprint name differs', [(r, fpw[r], fpg[r]) for r in fpw if r in fpg and fpw[r] != fpg[r]])
BAT = {'/Power/VBAT_IN', '/Power/VBAT_F', '/Power/VBAT_P', '/Power/Q1_G', '+BATT', '/Power/CFLY_A', '/Power/CFLY_B', '/Power/VNEG_CP'}
isE = lambda n: n.startswith('/Electrode inputs/ELEC_') or n == '/Electrode inputs/BIAS_MID'
nets = {str(n) for n in b.GetNetsByName()}
print('battery nets absent from board:', BAT - nets, '; electrode nets', sum(map(isE, nets)))
cu = [l for l in b.GetEnabledLayers().CuStack()]
def polys(sel):
    out = {}
    for l in cu:
        s = pcbnew.SHAPE_POLY_SET()
        items = list(b.GetTracks()) + [p for f in b.GetFootprints() for p in f.Pads()]
        for i in items:
            if sel(i.GetNetname()) and i.IsOnLayer(l): i.TransformShapeToPolygon(s, l, 0, 1000, pcbnew.ERROR_INSIDE)
        for z in b.Zones():
            if not z.GetIsRuleArea() and sel(z.GetNetname()) and z.IsOnLayer(l): s.Append(z.GetFilledPolysList(l))
        s.Simplify(); out[l] = s
    return out
def edges(s):
    e = []
    for o in range(s.OutlineCount()):
        for c in [s.Outline(o)] + [s.Hole(o, h) for h in range(s.HoleCount(o))]:
            n = c.PointCount(); e += [(c.CPoint(k), c.CPoint((k + 1) % n)) for k in range(n)]
    return e
def mind(a, c):
    best = (1e12, None)
    A = [(pcbnew.SEG(*s)) for s in edges(a)]; C = [(pcbnew.SEG(*s)) for s in edges(c)]
    for p, q in itertools.product(A, C):
        d = p.Distance(q)
        if d < best[0]: best = (d, (p.A.x / 1e6, p.A.y / 1e6, q.A.x / 1e6, q.A.y / 1e6))
    return best
E = polys(isE); name = {l: b.GetLayerName(l) for l in cu}
for n in sorted(BAT):
    B = polys(lambda m, n=n: m == n)
    same = min(((mind(E[l], B[l]), name[l]) for l in cu if E[l].OutlineCount() and B[l].OutlineCount()), default=None)
    any_ = min((mind(E[l], B[m]), name[l], name[m]) for l in cu for m in cu if E[l].OutlineCount() and B[m].OutlineCount())
    print(n, 'same layer mm', same and (round(same[0][0] / 1e6, 3), same[1]), '| any layer, plan view mm', round(any_[0][0] / 1e6, 3), any_[1:], any_[0][1])
