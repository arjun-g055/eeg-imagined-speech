import sys, numpy as np, mne, pandas as pd, pathlib
mne.set_log_level("ERROR"); R=pathlib.Path("data/raw/nm000113")
def load(s):
    X,y,run=[],[],[]
    for r in range(3):
        b=R/f"sub-{s:02d}/eeg/sub-{s:02d}_task-imaginedSpeech_run-{r:02d}"
        raw=mne.io.read_raw_edf(f"{b}_eeg.edf",preload=True); ev=pd.read_csv(f"{b}_events.tsv",sep="\t",encoding="utf-8-sig")
        d=raw.get_data()*1e6; X.append(np.stack([d[:,o:o+795] for o in ev["sample"]])); y+=list(ev.trial_type); run+=[r]*len(ev)
    return np.concatenate(X),np.array(y),np.array(run)
if __name__=="__main__":
  for s in map(int,sys.argv[1:]):
    X,y,run=load(s); n=len(X)
    print("sub",s,X.shape,"uV sd",X.std().round(2),"mean",np.abs(X.mean(-1)).mean().round(3), "ptp med",np.median(np.ptp(X,-1)).round(1))
    # psd to see filtering
    f=np.fft.rfftfreq(795,1/256); P=(abs(np.fft.rfft(X*np.hanning(795)))**2).mean((0,1)); print("  psd dB",{int(q):round(10*np.log10(P[np.argmin(abs(f-q))]),1) for q in (1,3,5,10,20,30,40,50,60,80,100,120)})
    # overlap: tail of i equals head of j at lag L. normalised correlation of first 64 samples of j in i, 6 channels jointly
    ch=[0,10,20,30,40,60]; w=64
    best=np.zeros((n,n)); lag=np.zeros((n,n),int); T=795
    A=X[:,ch]; H=A[:,:,:w]-A[:,:,:w].mean(-1,keepdims=True); H=H/np.sqrt((H**2).sum((1,2),keepdims=True))
    N=2**11; FH=np.conj(np.fft.rfft(H,N)); 
    c1=np.cumsum(np.pad(A,((0,0),(0,0),(1,0))),-1); c2=np.cumsum(np.pad(A**2,((0,0),(0,0),(1,0))),-1)
    e=((c2[...,w:]-c2[...,:-w])-(c1[...,w:]-c1[...,:-w])**2/w).sum(1)   # n, T-w+1
    FA=np.fft.rfft(A,N)
    for i in range(n):
        cc=np.fft.irfft((FA[i][None]*FH).sum(1),N)[:,:T-w+1]/np.sqrt(e[i])[None]
        cc[i]=0; best[i]=cc.max(1); lag[i]=cc.argmax(1)
    v=np.sort(best.ravel())[::-1]; print("  top corr",v[:5].round(4),"q99.9",np.quantile(best,.999).round(3),"n>0.99:",(best>.99).sum())
    I,J=np.where(best>.99); 
    if len(I): print("  lags",np.unique(lag[I,J],return_counts=True)[0][:20],"same label",np.mean(y[I]==y[J]).round(3),"cross-run pairs",np.mean(run[I]!=run[J]).round(3))
