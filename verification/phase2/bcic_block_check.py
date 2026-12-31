"""Are bcic cues that lie close in slow DC level (a stand-in for time) of the same word more often than chance?"""
import sys; sys.path[:0]=["verification/phase2","."]
import numpy as np, pandas as pd
from bcic_overlap import load
from src.preprocessing.unified import load as uload
rng=np.random.default_rng(0); rows=[]
for s in range(1,16):
    X,y,run=load(s); _,m,_=uload("bcic",s)
    # meta row -> raw epoch index: match by trial_id order check on labels
    assert len(m)==400
    import re
    idx=np.arange(400)
    if not (m.word.str.lower().to_numpy()==np.char.lower(y.astype(str))).all(): print(s,"row order differs"); 
    g=m.cue_group.to_numpy(); dc=X.mean(-1)
    # validity of the proxy: spread inside a cue vs between cues, per channel, robust z
    u=pd.unique(g); G=np.stack([np.median(dc[g==k],0) for k in u]); w=np.array([y[g==k][0] for k in u])
    within=np.median([np.abs(dc[g==k]-np.median(dc[g==k],0)).mean() for k in u]); between=np.median(np.abs(G-np.median(G,0)))
    Z=(G-np.median(G,0))/(np.median(np.abs(G-np.median(G,0)),0)+1e-9); Z=np.clip(Z,-5,5)
    D=((Z[:,None]-Z[None])**2).mean(-1); np.fill_diagonal(D,np.inf); nn=np.argsort(D,1)[:,:3]
    f=lambda w:(w[nn]==w[:,None]).mean(); obs=f(w); null=np.array([f(rng.permutation(w)) for _ in range(2000)])
    rows.append((s,within,between,obs,null.mean(),(np.sum(null>=obs)+1)/2001))
t=pd.DataFrame(rows,columns="subject dc_within_cue dc_between_cues same_word_neighbours chance p".split()); print(t.round(3).to_string(index=False)); print("mean",t.same_word_neighbours.mean().round(3),"chance",t.chance.mean().round(3)); t.to_csv("results/phase2/bcic_block_check.csv",index=False)
