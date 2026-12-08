"""Synthetic multi-session instrument identity test with bounded C-family offsets.
Known forward model and synthetic noise: an internal recovery check only.
"""
from group_calibration import *
bank=json.loads((OUT/'gesture_bank.json').read_text());ii=[2,5,8,11,14]
for r in bank:
 r['h']=np.array(r['spectra'])[ii];r['amp']=np.array([r['metrics'][i]['rms'] if r['metrics'][i]['valid'] and abs(r['metrics'][i]['cents'])<=35 and abs(r['metrics'][i]['octave_mismatch'])<=3 else -300 for i in ii]);
rng=np.random.default_rng(311);rows=[]
for actual in bank[3:]:
 h=actual['h'];hc=center(h);power=10**(h/10);power/=power.sum(axis=1,keepdims=True)
 for session,(i,j) in enumerate([(4,2),(3,0)]):
  assert min(actual['amp'][i],actual['amp'][j])>-65
  ix=np.where(G==0,i,j);a=rng.uniform(-1,1,8)*BOUNDS*.2;filt=np.einsum('chk,k->ch',D,a);gain=rng.uniform(15,25,2)
  y=hc[ix,None,:]+filt[None,:,:]+rng.normal(0,.35,Y.shape);r=actual['amp'][ix,None]+10*np.log10(np.einsum('ph,ch->pc',power,10**(filt/10)))[ix]+gain+rng.normal(0,.25,R.shape)
  for test in bank:
   fit=group_fit(test['h'],test['amp'],y,r);rows.append(dict(actual=actual['id'],session=session,expected=PRES[[i,j]].tolist(),test=test['id'],**fit))
  winner=min((v for v in rows if v['actual']==actual['id'] and v['session']==session),key=lambda v:v['loss']);print(actual['id'],session,'winner',winner['test'],winner['pressure'],winner['expected'],flush=True)
 for c in bank:
  print('pooled',actual['id'],c['id'],sum(v['loss'] for v in rows if v['actual']==actual['id'] and v['test']==c['id']),flush=True)
save(rows,'family_recovery.json')
