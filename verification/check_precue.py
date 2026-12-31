"""Agent F: try to explain the pre-cue score for new people (27.1 %) by a real leak. Run: python -m verification.check_precue"""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.models.classical import log_bandpower
from src.preprocessing.loader import load_trials
from verification.check_results import wil, bacc
rng = np.random.default_rng(5); SU = range(1, 11)
ev = pd.read_csv('data/derived/events.csv').sort_values(['subject', 'session', 'onset']).set_index('trial_id')
g = ev.groupby(['subject', 'session', 'run'])
ev['prev'], ev['prevcond'] = g.label.shift(1), g.condition.shift(1); ev['gap'] = (ev.onset - g.onset.shift(1)) / 1024
ev['since_rest'] = (ev.onset - g.rest.shift(1)) / 1024; ev['since_relax'] = (ev.onset - g.relax.shift(1)) / 1024
i = ev[ev.condition == 'inner']
print('smallest gap between trial onsets s', round(i.gap.min(), 2), '(window needs 1.5; epochs overlap only below that); onset after previous relax cue: min', round(i.since_relax.min(), 2), 'after previous rest cue: min', round(i.since_rest.min(), 2), 'median', round(i.since_rest.median(), 2))
print('cue earliest after onset s', round(((ev.cue - ev.onset) / 1024).min(), 3))
p = pd.read_csv('results/predictions/bandpower_lr__loso__inner__precue__eeg.csv').set_index('trial_id').join(ev[['run', 'trial_in_run', 'prev']]); p = p.reset_index()
print('per participant', p.groupby('subject')[['y_true', 'y_pred']].apply(bacc).round(3).tolist(), 'recall per word', [(p.y_pred[p.y_true == c] == c).mean().round(3) for c in range(4)], 'predicted share', p.y_pred.value_counts(normalize=True).sort_index().round(3).tolist())
print('by session', [round(x.groupby('subject')[['y_true', 'y_pred']].apply(bacc).mean(), 3) for _, x in p.groupby('session')], 'by run', [round(x.groupby('subject')[['y_true', 'y_pred']].apply(bacc).mean(), 3) for _, x in p.groupby('run')])
p['half'] = p.groupby(['subject', 'session', 'run']).cumcount() * 2 // p.groupby(['subject', 'session', 'run']).trial_id.transform('size')
print('first/second half of run', [round((x.y_true == x.y_pred).mean(), 3) for _, x in p.groupby('half')])
# order: does the current word depend on the previous one, do the predictions follow the previous word?
q = p.dropna(subset=['prev']); print('P(word repeats)', round((q.y_true == q.prev).mean(), 3), 'prediction = previous word', round((q.y_pred == q.prev).mean(), 3), 'hit rate if word repeats / not', round((q.y_pred == q.y_true)[q.y_true == q.prev].mean(), 3), round((q.y_pred == q.y_true)[q.y_true != q.prev].mean(), 3))
# predictions fixed, true labels permuted within run / rotated within run
o = p.groupby('subject')[['y_true', 'y_pred']].apply(bacc).mean(); blocks = [b.index.values for _, b in p.groupby(['subject', 'session', 'run'])]; Y, H, S = p.y_true.values, p.y_pred.values, p.subject.values
def score(y): return np.mean([np.mean([(H[(S == s) & (y == c)] == c).mean() for c in range(4)]) for s in SU])
for name, f in (('permuted within run', lambda b: rng.permutation(b)), ('rotated within run', lambda b: np.roll(b, rng.integers(1, len(b))))):
    n = []
    for _ in range(1000):
        y = Y.copy()
        for b in blocks: y[b] = Y[f(b)]
        n.append(score(y))
    print('labels', name, 'null mean', np.mean(n).round(4), 'sd', np.std(n).round(4), 'p', (1 + np.sum(np.array(n) >= o - 1e-9)) / 1001)
# features
D = {}
for c in ('inner', 'visualized', 'pronounced'):
    X, m, info = load_trials('causal', c, window='precue'); m = m.join(ev[['prev']], on='trial_id'); D[c] = (log_bandpower(X, info['sfreq']), m, X, info['sfreq'])
mk = lambda: make_pipeline(StandardScaler(), RidgeClassifier(alpha=3e4))
def loso(F, m, y, Ft=None, mt=None, yt=None, model=mk, norm=None):
    Ft, mt, yt = (F, m, y) if Ft is None else (Ft, mt, yt); out = []
    for s in SU:
        a, b = (m.subject != s).values & ~np.isnan(y), (mt.subject == s).values & ~np.isnan(yt)
        h = model().fit(F[a], y[a]).predict(Ft[b]); out.append(bacc(pd.DataFrame({'y_true': yt[b], 'y_pred': h})))
    return np.array(out)
def say(t, v): print(f'{t}: {100 * v.mean():.1f} % p {wil(v):.3f}')
lr = lambda c: lambda: make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=500))
F, m, X, sf = D['inner']; y = m.label.values.astype(float)
for c in (1e-4, 1e-3, 1e-2): say(f'inner pre-cue, logistic C={c}', loso(F, m, y, model=lr(c)))
for a in (1e3, 3e4, 1e6): say(f'inner pre-cue, ridge {a:g}', loso(F, m, y, model=lambda a=a: make_pipeline(StandardScaler(), RidgeClassifier(alpha=a))))
for lo, hi in ((0, 64), (64, 128), (96, 192)): say(f'part of the window {lo/128-1:.2f} to {hi/128-1:.2f} s', loso(log_bandpower(X[..., lo:hi], sf), m, y))
prev = m.prev.values.astype(float); say('previous word decoded from this window', loso(F, m, prev))
Z = F - pd.DataFrame(F).groupby([m.subject.values, m.session.values, m.run.values]).transform('mean').values; say('run mean removed (no drift between runs)', loso(Z, m, y))
k = pd.Series(1, m.index).groupby([m.subject, m.session, m.run]).cumcount().values
R = pd.DataFrame(Z); G = [m.subject.values, m.session.values, m.run.values]; t = k - pd.Series(k).groupby(G).transform('mean').values
sl = (R.mul(t, axis=0)).groupby(G).transform('sum').values / pd.Series(t * t).groupby(G).transform('sum').values[:, None]; say('run mean and linear drift removed', loso(Z - sl * t[:, None], m, y))
for c in ('visualized', 'pronounced'):
    F2, m2 = D[c][:2]; y2 = m2.label.values.astype(float); say(f'{c} alone', loso(F2, m2, y2)); say(f'trained on inner, tested on {c}', loso(F, m, y, F2, m2, y2)); say(f'trained on {c}, tested on inner', loso(F2, m2, y2, F, m, y))
FA, mA = np.concatenate([D[c][0] for c in D]), pd.concat([D[c][1] for c in D], ignore_index=True); say('all three conditions together (5,640 trials)', loso(FA, mA, mA.label.values.astype(float)))
# null for new people with refitting
ob = loso(F, m, y).mean(); n = []
for _ in range(200):
    yy = y.copy()
    for _, b in m.groupby(['subject', 'session', 'run']).groups.items(): b = np.asarray(b); yy[b] = y[rng.permutation(b)]
    n.append(loso(F, m, yy).mean())
print('refitted null (ridge, labels permuted within run): sd', np.std(n).round(4), 'observed', ob.round(4), 'p', (1 + np.sum(np.array(n) >= ob)) / 201)
