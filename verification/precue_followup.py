import pandas as pd, numpy as np
from itertools import combinations
from sklearn.metrics import balanced_accuracy_score as b
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from scipy.stats import wilcoxon
from src.preprocessing.loader import DERIVED, TWINS
def rep(r):
    d=pd.read_csv(f"results/predictions/{r}.csv"); s=d.groupby(["subject","seed"]).apply(lambda g:b(g.y_true,g.y_pred),include_groups=False).groupby("subject").mean()
    print(r,"mean",round(s.mean(),4),"n>.25:",(s>.25).sum(),"p",round(wilcoxon(s-.25,alternative="greater").pvalue,4))
for r in ("bandpower_lr__loso__inner__precue__eeg","bandpower_lr__loso__visualized__precue__eeg","bandpower_lr__loso__pronounced__precue__eeg","eegnet__loso__inner__precue__eeg"): rep(r)
m=pd.read_csv(DERIVED/"model/trials.csv"); m=m[m.condition=="inner"].sort_values(["subject","session","run","trial_in_run"]).copy()
K=["session","run","trial_in_run"]
w={s:g.set_index(K).label for s,g in m.groupby("subject")}
ag={(i,j):(lambda a:(a.iloc[:,0]==a.iloc[:,1]).mean())(pd.concat([w[i],w[j]],axis=1,join="inner")) for i,j in combinations(w,2)}
o=[v for k,v in ag.items() if TWINS.get(k[0])!=k[1]]; print("same word at same position, non-twin pairs: mean",round(np.mean(o),4),"max",round(max(o),3))
m["prev"]=m.groupby(["subject","session","run"]).label.shift(1); m["pos"]=m.trial_in_run
for name,c in {"previous word":["prev"],"position in run":["pos"],"session,run,position":K}.items():
    d=m.dropna(subset=["prev"]) if c==["prev"] else m; sc=[]
    for s in range(1,11):
        tr,te=d[(d.subject!=s)&(d.subject!=TWINS.get(s))],d[d.subject==s]; e=OneHotEncoder(handle_unknown="ignore").fit(tr[c].astype(int).astype(str))
        sc.append(b(te.label,LogisticRegression(max_iter=2000).fit(e.transform(tr[c].astype(int).astype(str)),tr.label).predict(e.transform(te[c].astype(int).astype(str)))))
    print("no EEG,",name,"-> loso",round(np.mean(sc),4),"p",round(wilcoxon(np.array(sc)-.25,alternative="greater").pvalue,3))
s=pd.read_csv("results/summary.csv"); q=s[(s.condition=="inner")&s.p_above_chance.notna()&~s.run_id.str.contains("dummy_most")]; print("inner tests",len(q),"with p<=0.05:",(q.p_above_chance<=.05).sum(),"p<=0.01:",(q.p_above_chance<=.01).sum())
