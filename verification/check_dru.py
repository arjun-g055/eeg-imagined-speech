"""Agent F: does the 2 mm rule fire for every net? Works on a copy. KiCad's python.
usage: check_dru.py copied_board.kicad_pcb (its .kicad_dru and .kicad_pro beside it)"""
import sys, json, subprocess, shutil, os, pcbnew
src = sys.argv[1]; d = os.path.dirname(src); mm = pcbnew.FromMM
BAT = ['/Power/VBAT_IN', '/Power/VBAT_F', '/Power/VBAT_P', '/Power/Q1_G', '+BATT', '/Power/CFLY_A', '/Power/CFLY_B', '/Power/VNEG_CP']
b0 = pcbnew.LoadBoard(src)
EL = sorted(str(n) for n in b0.GetNetsByName() if str(n).startswith('/Electrode inputs/ELEC_') or str(n) == '/Electrode inputs/BIAS_MID')
def case(pairs, empty=False):
    """pairs: (net, layer, x, y) 1 mm tracks added to a fresh copy"""
    b = pcbnew.LoadBoard(src)
    if empty:  # existing copper would short the test tracks and hide the clearance report
        for i in list(b.GetTracks()) + [z for z in b.Zones() if not z.GetIsRuleArea()]: b.Delete(i)
        for f in b.GetFootprints(): f.SetPosition(pcbnew.VECTOR2I(mm(400), mm(400)))
    for net, lay, x, y in pairs:
        t = pcbnew.PCB_TRACK(b); t.SetNet(b.FindNet(net)); t.SetLayer(lay); t.SetWidth(mm(.2))
        t.SetStart(pcbnew.VECTOR2I(mm(x), mm(y))); t.SetEnd(pcbnew.VECTOR2I(mm(x + 1), mm(y))); b.Add(t)
    f = f'{d}/t.kicad_pcb'; pcbnew.SaveBoard(f, b)
    for e in ('dru', 'pro'): shutil.copy(src.replace('.kicad_pcb', '.kicad_' + e), f'{d}/t.kicad_{e}')
    subprocess.run(['kicad-cli', 'pcb', 'drc', '--severity-all', '--all-track-errors', '--format', 'json', '-o', f'{d}/t.json', f], capture_output=True)
    v = json.load(open(f'{d}/t.json'))['violations']
    return [x['description'] + ' ' + ' / '.join(i['description'] for i in x['items']) for x in v]
bb = b0.GetBoardEdgesBoundingBox(); print('board', [round(v / 1e6, 2) for v in (bb.GetLeft(), bb.GetTop(), bb.GetRight(), bb.GetBottom())])
for z in b0.Zones():
    if z.GetIsRuleArea():
        q = z.GetBoundingBox(); print('area', z.GetZoneName(), [round(v / 1e6, 2) for v in (q.GetLeft(), q.GetTop(), q.GetRight(), q.GetBottom())], [b0.GetLayerName(l) for l in z.GetLayerSet().CuStack()])
for lay in (pcbnew.F_Cu, pcbnew.In2_Cu, pcbnew.B_Cu):
    # every electrode net beside every battery net, 1.7 mm edge to edge, one pair per cell over the whole board
    cells = [(e, n, 101 + 5 * (k % 11), 51 + 5 * (k // 11)) for k, (e, n) in enumerate((e, n) for n in BAT for e in EL)]
    r = case([t for e, n, x, y in cells for t in ((e, lay, x, y), (n, lay, x, y + 1.9))], empty=True)
    r = [s for s in r if 'electrode_to_battery_2mm' in s]
    miss = [(e, n) for e, n, *_ in cells if not any(e + ']' in s and n + ']' in s for s in r)]
    print(b0.GetLayerName(lay), len(cells), 'pairs,', len(miss), 'missed by the clearance rule', miss[:5])
r = case([(EL[0], pcbnew.F_Cu, 135, 80), ('+BATT', pcbnew.B_Cu, 135, 80)])
print('overlap on different layers outside the guard, 2 mm rule reports:', [s for s in r if '2mm' in s])
r = case([(n, pcbnew.B_Cu, 105, 60 + k) for k, n in enumerate(BAT)])
print('battery nets inside the guard on B.Cu, not reported:', [n for n in BAT if not any('guard' in s and n + ']' in s for s in r)])
