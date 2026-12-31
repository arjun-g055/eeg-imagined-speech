import sys; sys.path.insert(0,'.')
import numpy as np,torch
from pathlib import Path
import demo.train as T, demo.stream as S
from src.preprocessing.loader import load_trials
C=S.Classifier('inner'); print({k:C.info[k] for k in ('subject','held_out_session')})
r=S.Replay(S.Recording(1,1,'inner'),C)
while not r.finished: r.advance()
X,m,_=load_trials('causal','inner',[1]); k=(m.session==1).values; off=np.array([C(x) for x in X[k]]); on=np.array([[h[w] for w in S.WORDS] for h in r.history])
print(len(on),'ids same',[h['trial_id'] for h in r.history]==m.trial_id[k].tolist(),'max diff',abs(on-off).max(),'label changes',(on.argmax(1)!=off.argmax(1)).sum(),'correct',sum(h['correct'] for h in r.history),'confidence range',off.max(1).min().round(4),off.max(1).max().round(4))
d=Path('/tmp/f/demo'); d.mkdir(exist_ok=True); T.CHECKPOINTS=d; i=T.main('inner'); a=torch.load(d/'inner.pt',weights_only=True)['state_dict']; b=torch.load('checkpoints/demo/inner.pt',weights_only=True)['state_dict']
print('retrained without session 1: same weights',max(float((a[q].float()-b[q].float()).abs().max()) for q in a),i['held_out_correct'])
