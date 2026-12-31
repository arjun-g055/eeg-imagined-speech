import sys; sys.path.insert(0,'.')
import numpy as np,pandas as pd,json,warnings; warnings.filterwarnings('ignore')
from itertools import combinations
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.models.classical import log_bandpower
from src.preprocessing.loader import load_trials
from verification.check_results import wil,bacc
c=json.load(open('experiments/bandpower_lr__loso__inner__precue__eeg/config.json')); print('chosen C',[f['C'] for f in sorted(c['fits'],key=lambda f:f['fold'])])
X,m,i=load_trials('causal','inner',window='precue'); F=log_bandpower(X,i['sfreq']); y=m.label.values
def loso(F,C=1e-3,drop=()):
    o=[]
    for s in range(1,11):
        a=(m.subject!=s).values&~m.subject.isin([d for d in drop if d!=s]).values;b=(m.subject==s).values
        h=make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=1000)).fit(F[a],y[a]).predict(F[b]); o.append(bacc(pd.DataFrame({'y_true':y[b],'y_pred':h})))
    return np.array(o)
say=lambda t,v:print(t,round(100*v.mean(),1),'p',round(wil(v),3),np.round(100*v).astype(int))
G=[m.subject.values,m.session.values,m.run.values]
say('C=1e-3',loso(F)); Z=F-pd.DataFrame(F).groupby(G).transform('mean').values; say('run mean removed',loso(Z))
say('participant mean removed',loso(F-pd.DataFrame(F).groupby(m.subject.values).transform('mean').values))
for d in range(1,11): say(f'without {d} in training',loso(F,drop=(d,)))
rng=np.random.default_rng(1); v=[]
for _ in range(10):
    o=[]
    for s in range(1,11):
        a=np.flatnonzero((m.subject!=s).values); a=rng.choice(a,len(a)); b=(m.subject==s).values
        o.append(bacc(pd.DataFrame({'y_true':y[b],'y_pred':make_pipeline(StandardScaler(),LogisticRegression(C=1e-3,max_iter=1000)).fit(F[a],y[a]).predict(F[b])})))
    v.append(np.mean(o))
print('training trials resampled 10 times: mean',np.mean(v).round(4),'range',min(v).round(4),max(v).round(4))
k=['session','run','trial_in_run']; W={s:g.set_index(k).label for s,g in m.groupby('subject')}; R=[]
for a,b in combinations(W,2):
    j=pd.concat([W[a],W[b]],axis=1,join='inner'); j.columns=['a','b']
    for r,g in j.groupby(['session','run']): R.append((a,b,*r,len(g),(g.a==g.b).mean()))
R=pd.DataFrame(R,columns=['a','b','ses','run','n','agree']); tw=R.agree>.6; print('identical-order runs',R[tw].groupby(['a','b']).size().to_dict(),'other pairs: mean',R[~tw].agree.mean().round(3),'max',R[~tw].agree.max(),'z max',((R[~tw].agree-.25)/np.sqrt(.1875/R[~tw].n)).max().round(2))
