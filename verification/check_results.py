"""Agent F: recompute results/ from results/predictions/*.csv only, with own statistics. No import from src/."""
import itertools, re, sys
from pathlib import Path
import numpy as np, pandas as pd
P = Path('results/predictions')
def bacc(d): return np.mean([(d.y_pred[d.y_true == c] == c).mean() for c in np.unique(d.y_true)])
def subj(run):
    d = pd.read_csv(P / f'{run}.csv')
    return d, d.groupby(['subject', 'fold', 'seed'])[['y_true', 'y_pred']].apply(bacc).groupby('subject').mean()
def wil(x):
    """one-sided exact signed-rank, zeros dropped, mid-ranks, full enumeration"""
    x = np.round(np.asarray(x) - .25, 10); x = x[x != 0]; r = pd.Series(abs(x)).rank().values; w = r[x > 0].sum()
    s = np.array(list(itertools.product([0, 1], repeat=len(x)))) @ r
    return (s >= w - 1e-9).mean()
def boot(x, n=20000): 
    x = np.asarray(x); g = np.random.default_rng(99); return np.percentile(x[g.integers(0, len(x), (n, len(x)))].mean(1), [2.5, 97.5])
def f1(d):
    out = []
    for c in range(4):
        tp = ((d.y_true == c) & (d.y_pred == c)).sum(); out.append(2 * tp / max(1, (d.y_true == c).sum() + (d.y_pred == c).sum()))
    return np.mean(out)
if __name__ == '__main__':
    S = pd.read_csv('results/summary.csv').set_index('run_id'); bad = 0; R = {}
    for f in sorted(P.glob('*.csv')):
        run = f.stem; d, s = subj(run); lo, hi = boot(s); p = wil(s) if len(s) == 10 else np.nan
        R[run] = (s.mean(), lo, hi, (s > .25 + 1e-9).sum(), p)
        if run in S.index:
            q = S.loc[run]
            e = [abs(s.mean() - q['mean']) > 5e-4, abs(lo - q.ci_low) > 2.5e-3, abs(hi - q.ci_high) > 2.5e-3, (s > .25 + 1e-9).sum() != q.n_above_chance, abs(p - q.p_above_chance) > 5e-4 if p == p else False]
            if any(e): bad += 1; print('DIFF', run, np.round(R[run], 4), q[['mean', 'ci_low', 'ci_high', 'n_above_chance', 'p_above_chance']].tolist())
        else: print('not in summary', run)
    print(len(R), 'prediction files;', bad, 'differ from summary.csv; summary rows without file', set(S.index) - set(R))
    pr = [f'{m}__{s}__inner__action__eeg' for s in ('within', 'loso') for m in ('bandpower_lr', 'eegnet', 'eegtcnet')]
    order = sorted(pr, key=lambda r: R[r][4]); h = 0
    for i, r in enumerate(order): h = max(h, min(1, (6 - i) * R[r][4])); print(r, 'Holm', round(h, 4))
    for r in pr:
        d, s = subj(r); print(r, [round(100 * v, 1) for v in R[r][:3]], R[r][3], round(R[r][4], 4), 'F1 pooled', round(f1(d), 3), 'F1 per-subject', round(d.groupby('subject')[['y_true', 'y_pred']].apply(f1).mean(), 3),
                          'seed means', [round(100 * v, 1) for v in d.groupby(['seed', 'subject', 'fold'])[['y_true', 'y_pred']].apply(bacc).groupby(['seed', 'subject']).mean().groupby('seed').mean()])
    pd.DataFrame(R, index=['mean', 'lo', 'hi', 'n', 'p']).T.to_csv('/tmp/f/res.csv')
