"""Agent F: every score in the tables of preliminary_results.md against my recomputation (/tmp/f/res.csv from check_results.py)."""
import re, sys, pandas as pd, numpy as np
sys.path.insert(0, 'verification'); from check_results import subj, f1, bacc
R = pd.read_csv('/tmp/f/res.csv', index_col=0); T = open('documentation/preliminary_results.md').read(); n = bad = 0
def chk(label, cells, run):
    global n, bad
    r = R.loc[run]; m = re.search(r'([\d.]+)(?: \(([\d.]+)-([\d.]+)\))?', cells[0]); n += 1
    e = abs(float(m[1]) - 100 * r['mean']) > .051 or (m[2] and (abs(float(m[2]) - 100 * r.lo) > .26 or abs(float(m[3]) - 100 * r.hi) > .26))
    if len(cells) > 1 and cells[1]: e = e or abs(float(cells[1]) - r.p) > .00055
    if e: bad += 1; print('DIFF', label, cells, run, r.round(4).tolist())
rows = lambda sec: [[c.strip().strip('*') for c in l.strip('|').split('|')] for l in T.split(sec)[1].split('\n#')[0].splitlines() if l.startswith('|') and '---' not in l]
M = {'Band power + logistic regression': 'bandpower_lr', 'EEGNet': 'eegnet', 'EEG-TCNet': 'eegtcnet'}; SP = {'held-out session': 'within', 'held-out person': 'loso'}
for c in rows('## Main result')[1:]: chk('main', [c[2], c[4]], f'{M[c[0]]}__{SP[c[1]]}__inner__action__eeg')
for c in rows('## The pipeline can learn')[1:]:
    for i, s in ((1, 'within'), (3, 'loso')): chk('spoken', c[i:i+2], f'{M[c[0]]}__{s}__pronounced__action__eeg')
W = {'Before the cue': 'inner__precue__eeg', 'Cue on screen': 'inner__cue__eeg', 'Action (primary)': 'inner__action__eeg', 'Late action, 1.5-3.5 s': 'inner__late_action__eeg', 'End of action, 2.5-3.5 s': 'inner__end_action__eeg',
     'Eye channels, band power': 'inner__action__eog', 'Mouth muscle channels': 'inner__action__emg', 'Without flagged trials': 'inner__action__eeg-noflag', 'Shuffled labels': 'inner__action__eeg__shuffled'}
E = {'cue on screen': 'cue', 'action': 'action', 'late action': 'late_action'}; NW = {'action (primary)': 'action__eeg', 'late action': 'late_action__eeg', 'end of action': 'end_action__eeg', 'shuffled labels': 'action__eeg__shuffled'}
for c in rows('## Controls'):
    if len(c) != 5 or c[0].startswith(('Input', 'Network')): continue
    for i, s in ((1, 'within'), (3, 'loso')):
        if c[0].startswith('Eye direction'): run = f"signed_eog_lr__{s}__inner__{E[c[0].split(', ')[1]]}__eog"
        elif c[0].split(',')[0] in M: run = f"{M[c[0].split(',')[0]]}__{s}__inner__{NW[c[0].split(', ')[1]]}"
        else: run = f'bandpower_lr__{s}__{W[c[0]]}'
        chk(c[0], c[i:i+2], run)
for c in rows('### One warning sign')[1:]: chk('precue', [c[2], c[3]], f"{M[c[1]]}__loso__{c[0].split()[0].lower()}__precue__eeg")
for c in rows('### Do the models read')[1:]: chk('transfer', [c[2], c[3]], f'{M[c[0]]}__within__visualized__action__eeg-from-inner'); chk('transfer', [c[1]], f'{M[c[0]]}__within__inner__action__eeg')
for c in rows('## Fewer electrodes')[1:]:
    k = '' if c[0] == '128' else c[0]
    for i, r in enumerate(('within__inner', 'loso__inner', 'within__pronounced', 'loso__pronounced')): chk('ablation', [c[i + 1]], f'bandpower_lr__{r}__action__eeg{k}')
for c in rows('### Participants with the same word order')[1:]:
    for i, k in enumerate(('', '-notwin', '-noother')):
        s = subj(f'{M[c[0]]}__loso__inner__action__eeg{k}')[1].loc[[4, 5, 6, 9]].mean() * 100; n += 1
        if abs(s - float(c[i + 1])) > .051: bad += 1; print('DIFF twin', c, k, s)
print(n, 'cells compared,', bad, 'differ')
d = subj('eegnet__loso__inner__action__eeg')[0]; print(pd.crosstab(d.y_true, d.y_pred, normalize='index').mul(100).round(1).values.tolist())
for m in M.values():
    for s in SP.values():
        d = subj(f'{m}__{s}__inner__action__eeg')[0]; print(m, s, 'F1 mean over fold and seed', round(d.groupby(['subject', 'fold', 'seed'])[['y_true', 'y_pred']].apply(f1).groupby('subject').mean().mean(), 3))
q = R[R.p.notna() & ~R.index.str.startswith('dummy') & R.index.str.contains('__inner__')]; h = q[q.p <= .05]; print(len(q), 'inner tests', len(h), 'p<=.05'); print(h.round(4))
