import csv, sys
from pathlib import Path
raw = {r['Ref']: r for r in csv.DictReader(open(sys.argv[1]))}; G = Path('hardware/gerbers')
cpl = {r['Designator']: r for r in csv.DictReader(open(G / 'eeg_afe8_cpl.csv'))}
bom = [d for r in csv.DictReader(open(G / 'eeg_afe8_bom_jlcpcb.csv')) for d in r['Designator'].split(',')]
mb = [d for r in csv.DictReader(open('hardware/BOM.csv')) if r.get('Qty', '1') for d in list(r.values())[0].split() if d[:1].isalpha()]
print(len(raw), 'positions', len(cpl), 'cpl', len(bom), 'bom, duplicates', len(bom) - len(set(bom)))
print('cpl^pos', set(cpl) ^ set(raw), 'cpl^bom', set(cpl) ^ set(bom), 'bom.csv^jlc', set(mb) ^ set(bom))
for d in cpl:
    a, r = cpl[d], raw[d]; f = lambda s: float(s.replace('mm', ''))
    if abs(f(a['Mid X']) - f(r['PosX'])) + abs(f(a['Mid Y']) - f(r['PosY'])) > .01: print('moved', d, a, r)
    if (f(a['Rotation']) - f(r['Rot'])) % 360: print('rotation changed', d, r['Rot'], '->', a['Rotation'])
print('rotations', {d: cpl[d]['Rotation'] for d in cpl if d[0] in 'UDQJS' or d == 'C31'})
