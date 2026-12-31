"""Agent F: splits.json, predictions and trials.csv agree, for every finished run; commits; checkpoints reproduce predictions."""
import json, subprocess, sys, pandas as pd, numpy as np
from pathlib import Path
T = pd.read_csv('data/derived/model/trials.csv').set_index('trial_id'); Tc = pd.read_csv('data/derived/causal/trials.csv').set_index('trial_id')
assert T.index.is_unique and (T.label == Tc.label.reindex(T.index)).all()
TW = {4: 6, 6: 4, 5: 9, 9: 5}; bad = 0; commits = {}
def fail(*a):
    global bad; bad += 1; print('FAIL', *a)
for e in sorted(Path('experiments').glob('*/config.json')):
    c = json.loads(e.read_text()); r = c['run_id']; S = json.loads((e.parent / 'splits.json').read_text()); p = pd.read_csv(f'results/predictions/{r}.csv')
    for s in c['sessions']: commits.setdefault((s['git_commit'][:7], s['src_uncommitted_changes'], str(s.get('training_code_sha256'))[:6]), []).append((s['started'], r))
    t = T.loc[p.trial_id]
    if not (t.label.values == p.y_true.values).all() or not (t.subject.values == p.subject.values).all() or not (t.session.values == p.session.values).all() or set(t.condition) != {c['condition']}: fail(r, 'labels/subject/session/condition')
    if not (p[['p0', 'p1', 'p2', 'p3']].values.argmax(1) == p.y_pred).all() or abs(p[['p0', 'p1', 'p2', 'p3']].sum(axis=1) - 1).max() > 1e-4: fail(r, 'probabilities')
    if p.duplicated(['trial_id', 'seed']).any() or set(p.seed) != set(c['seeds']): fail(r, 'tested once per seed')
    full = T[T.condition == c['condition']]
    if c.get('exclude_flagged'): full = full[~full.emg_flag_authors.astype(bool)]
    want = full if not c.get('without') else full[full.subject.isin(TW)]
    for s, g in p.groupby('seed'):
        if set(g.trial_id) != set(want.index): fail(r, 'seed', s, 'does not cover the trials')
    for f in S:
        tr, va, te = (set(f[k]) for k in ('train', 'val', 'test')); m = lambda q: full.loc[list(q)]
        if tr & va or tr & te or va & te: fail(r, f['fold'], 'shared trial')
        for sd, g in p[p.fold == f['fold']].groupby('seed'):
            if set(g.trial_id) != te: fail(r, f['fold'], 'predicted trials are not the test list')
        su = lambda q: set(m(q).subject); se = lambda q: set(zip(m(q).subject, m(q).session)); ru = lambda q: set(zip(m(q).subject, m(q).session, m(q).run))
        if c['split'] == 'loso':
            if su(te) & (su(tr) | su(va)) or su(tr) & su(va) or len(su(te)) != 1: fail(r, f['fold'], 'subject shared')
            ts = min(su(te)); others = set(full.subject) - su(te); gone = others - su(tr) - su(va)
            if (c.get('without') == 'twin' and gone != {TW[ts]}) or (c.get('without') == 'other' and (len(gone) != 1 or gone == {TW[ts]})) or (not c.get('without') and gone): fail(r, f['fold'], 'removed', gone)
        else:
            if se(te) & (se(tr) | se(va)) or ru(tr) & ru(va) or su(tr) != su(te): fail(r, f['fold'], 'session/run shared')
    if len(c['fits']) != len(S) * len(c['seeds']): fail(r, 'number of fits')
print(sum(1 for _ in Path('experiments').glob('*/config.json')), 'runs checked,', bad, 'failures')
for k, v in sorted(commits.items(), key=lambda x: min(x[1])):
    v.sort(); inner = [x for x in v if '__inner__' in x[1]]; print(k, len(v), 'sessions', v[0][0], 'to', v[-1][0], '; inner:', len(inner), 'first', inner[0] if inner else '-')
if 'ck' in sys.argv:
    import torch; from src.models.networks import build; from src.preprocessing.loader import load_trials
    torch.set_num_threads(2); X, meta, info = load_trials('model', 'inner', window='action', picks='eeg'); pos = {t: i for i, t in enumerate(meta.trial_id)}
    for m in ('eegnet', 'eegtcnet'):
        for r, f, s in ((f'{m}__loso__inner__action__eeg', 'sub-08', 0), (f'{m}__within__inner__action__eeg', 'sub-03_ses-02', 1)):
            k = torch.load(f'checkpoints/{r}/{f}_seed-{s}.pt', weights_only=True) if False else torch.load(f'checkpoints/{r}/{f}_seed-{s}.pt', weights_only=False)
            p = pd.read_csv(f'results/predictions/{r}.csv'); p = p[(p.fold == f) & (p.seed == s)]
            sp = next(z for z in json.load(open(f'experiments/{r}/splits.json')) if z['fold'] == f); tr = X[[pos[t] for t in sp['train']]]
            net = build(m, 128, X.shape[2]); net.load_state_dict(k['state_dict']); net.eval()
            with torch.no_grad(): q = net(torch.from_numpy((X[[pos[t] for t in p.trial_id]] - k['mean']) / k['std'])).softmax(1).numpy()
            print(r, f, s, 'largest probability difference', abs(q - p[['p0', 'p1', 'p2', 'p3']].values).max(), 'label changes', (q.argmax(1) != p.y_pred).sum(), '/', len(p), '| scaler from train only', np.allclose(k['mean'], tr.mean((0, 2), keepdims=True), atol=1e-3 * abs(k['std']).max()), np.allclose(k['std'], tr.std((0, 2), keepdims=True), rtol=1e-3))
