"""Agent F: layout facts. KiCad's python. usage: check_layout.py board.kicad_pcb"""
import sys, collections, pcbnew
b = pcbnew.LoadBoard(sys.argv[1]); M = 1e6
F = {f.GetReference(): f for f in b.GetFootprints()}
xy = lambda p: (round(p.x / M, 2), round(p.y / M, 2))
tr = [t for t in b.GetTracks() if t.Type() != pcbnew.PCB_VIA_T]; via = [t for t in b.GetTracks() if t.Type() == pcbnew.PCB_VIA_T]
pads = [p for f in b.GetFootprints() for p in f.Pads()]
print(len(tr), 'tracks', len(via), 'vias', collections.Counter((v.GetWidth(pcbnew.F_Cu) / M, v.GetDrillValue() / M) for v in via))
w = collections.defaultdict(collections.Counter)
for t in tr: w[t.GetNetname()][t.GetWidth() / M] += t.GetLength() / M
print('widths of supply nets'); [print('  ', n, {k: round(v, 1) for k, v in sorted(c.items())}) for n, c in sorted(w.items()) if n.startswith('/Power') or n[0] in '+-G']
print('vias in pads:', [(p.GetParentFootprint().GetReference() + '.' + p.GetNumber(), xy(v.GetPosition())) for v in via for p in pads if p.IsOnLayer(pcbnew.F_Cu) and p.HitTest(v.GetPosition(), int(v.GetWidth(pcbnew.F_Cu) / 2)) and p.GetAttribute() == pcbnew.PAD_ATTRIB_SMD])
sh = lambda i, l: i.GetEffectiveShape(l)
quiet = lambda n: n.startswith(('/Electrode', '/ADS1299 analogue front end/IN', '/ADS1299 analogue front end/REF', '/ADS1299 analogue front end/BIAS', '/ADS1299 analogue front end/V', 'unconnected')) or n in ('GND', '-2V5', '+2V5', '')
sens = [n for n in w if 'REF_IN' in n or '/IN' in n or 'BIASINV' in n or 'BIAS' in n]
print('sensitive nets', sens)
for n in sens:
    a = [t for t in tr if t.GetNetname() == n]; best = (99, None)
    for t in a:
        for o in tr + pads + via:
            if quiet(o.GetNetname()) or o.GetNetname() in sens or not o.IsOnLayer(t.GetLayer()): continue
            d = pcbnew.VECTOR2I(0, 0); c = 0
            s, q = sh(t, t.GetLayer()), sh(o, t.GetLayer())
            lo, hi = 0, int(20 * M)
            while hi - lo > 10000:
                m = (lo + hi) // 2
                if s.Collide(q, m): hi = m
                else: lo = m
            if hi / M < best[0]: best = (round(hi / M, 2), o.GetNetname(), b.GetLayerName(t.GetLayer()))
    print('  ', n, 'len', round(sum(t.GetLength() for t in a) / M, 1), 'layers', {b.GetLayerName(t.GetLayer()) for t in a}, 'nearest noisy net', best)
for r, p in (('U1', 1), ('U2', 1), ('U3', 1), ('U4', 1), ('Q1', 1), ('D1', 1), ('D4', 1), ('D5', 1), ('C31', 1), ('J1', 1), ('J2', 1), ('J2', 10), ('J3', 1), ('J3', 2), ('J3', 9), ('S1', 1)):
    q = F[r].FindPadByNumber(str(p)); print(r, p, xy(q.GetPosition()), q.GetNetname(), 'rot', F[r].GetOrientationDegrees(), F[r].GetLayerName())
def vis(f): return f.Reference().IsVisible() and f.Reference().GetLayer() in (pcbnew.F_SilkS, pcbnew.B_SilkS)
print('no printed reference:', sorted(r for r, f in F.items() if not vis(f)))
print('DNP/excluded:', [(r, f.IsDNP(), f.IsExcludedFromBOM(), f.IsExcludedFromPosFiles()) for r, f in F.items() if f.IsDNP() or f.IsExcludedFromBOM() or f.IsExcludedFromPosFiles()])
for r in ('S1', 'J1', 'J2', 'U4'):
    bb = pcbnew.BOX2I(); [bb.Merge(g.GetBoundingBox()) for g in F[r].GraphicalItems() if g.GetLayer() == pcbnew.F_Fab and g.Type() == pcbnew.PCB_SHAPE_T]
    print(r, 'body', [round(v / M, 2) for v in (bb.GetLeft(), bb.GetTop(), bb.GetRight(), bb.GetBottom())])
print('texts', [(t.GetText()[:60], b.GetLayerName(t.GetLayer())) for t in b.GetDrawings() if t.Type() in (pcbnew.PCB_TEXT_T,)])
ds = b.GetDesignSettings(); print('thickness', ds.GetBoardThickness() / M, 'layers', b.GetCopperLayerCount())
