"""Extend inverse observation fit to pressure and partial button travel.
No physical geometry is changed between pressure/key settings.
"""
from group_calibration import *
GESTURES=[(p,d) for p in (200,350,500,650,800) for d in (1.5,2.5,4.)]

def gest_eval(task):
 i,g,fs=task;hs=[];rs=[]
 for p,d in GESTURES:
  r,h,_=simulate(g,'left',38,p,fs,1.05,depth=d*.001);rs.append(r);hs.append(h if h is not None else np.full(24,-55.))
 return dict(id=i,g=g.tolist(),fs=fs,metrics=rs,spectra=np.array(hs).tolist())

def fit_gest(r,y=Y,levels=R,distinct=False):
 h=np.array(r['spectra']);amp=np.array([v['rms'] if v['valid'] else -300 for v in r['metrics']]);hc=center(h);power=10**(h/10);power/=power.sum(axis=1,keepdims=True)
 # Equal weight for early and late passages, no pressure ordering assumption.
 # Fit all pairs' shape response exactly with a linear bounded solve; only
 # the lowest preliminary 18 are refined jointly with the recording level.
 dy=y[TRAIN&G.astype(bool)].mean(axis=0)-y[TRAIN&~G.astype(bool)].mean(axis=0)
 design=np.tile(D.reshape(48,8),(TRAIN.sum(),1))*np.sqrt(TW[:,None,None]*W/2).repeat(2,axis=1).reshape(-1,1)
 design=np.vstack([design,np.diag(np.sqrt(REG))]);pairs=[]
 for i,j in itertools.product(range(len(GESTURES)),repeat=2):
  if min(amp[i],amp[j])<=-65 or (distinct and i==j):continue
  ix=np.where(G==0,i,j);diff=y[TRAIN]-hc[ix[TRAIN],None,:]
  vv=(diff*np.sqrt(TW[:,None,None]*W/2)).ravel();a=lsq_linear(design,np.r_[vv,np.zeros(8)],bounds=(-BOUNDS*.5,BOUNDS*.5)).x
  contrast=float(np.sqrt(np.mean(np.sum((dy-(hc[j]-hc[i]))**2*W,axis=-1))))
  def predict(a):
   filt=np.einsum('chk,k->ch',D,a);sh=hc[ix,None,:]+filt[None,:,:];adj=10*np.log10(np.maximum(np.einsum('ph,ch->pc',power,10**(filt/10)),1e-30));lv=amp[ix,None]+adj[ix];gain=np.sum((levels[TRAIN]-lv[TRAIN])*TW[:,None],axis=0);return sh,lv+gain,gain,filt
  sh,lv,gain,filt=predict(a)
  preliminary=float(np.sum((y[TRAIN]-sh[TRAIN])**2*TW[:,None,None]*W/2)+np.sum((levels[TRAIN]-lv[TRAIN])**2*TW[:,None]/2)+np.sum(REG*a*a)+.5*contrast**2)
  pairs.append((preliminary,i,j,a,contrast))
 best=None
 for _,i,j,a,contrast in sorted(pairs,key=lambda v:v[0])[:18]:
  ix=np.where(G==0,i,j)
  def predict(a):
   filt=np.einsum('chk,k->ch',D,a);sh=hc[ix,None,:]+filt[None,:,:];adj=10*np.log10(np.maximum(np.einsum('ph,ch->pc',power,10**(filt/10)),1e-30));lv=amp[ix,None]+adj[ix];gain=np.sum((levels[TRAIN]-lv[TRAIN])*TW[:,None],axis=0);return sh,lv+gain,gain,filt
  def residual(a):
   sh,lv,_,_=predict(a);return np.r_[((y[TRAIN]-sh[TRAIN])*np.sqrt(TW[:,None,None]*W/2)).ravel(),((levels[TRAIN]-lv[TRAIN])*np.sqrt(TW[:,None]/2)).ravel(),a*np.sqrt(REG)]
  a=least_squares(residual,a,bounds=(-BOUNDS*.5,BOUNDS*.5),max_nfev=30).x;val=float(np.sum(residual(a)**2)+.5*contrast**2)
  if best is None or val<best['loss']:
   sh,lv,gain,filt=predict(a);err=np.sqrt(np.sum((y-sh)**2*W,axis=-1));lr=levels-lv
   best=dict(loss=val,train=float(np.sqrt(np.mean(err[TRAIN]**2))),hold_left=float(np.sqrt(np.mean(err[~TRAIN,0]**2))),hold_right=float(np.sqrt(np.mean(err[~TRAIN,1]**2))),contrast_error=contrast,level_train=float(np.sqrt(np.mean(lr[TRAIN]**2))),level_hold=float(np.sqrt(np.mean(lr[~TRAIN]**2))),gestures=[GESTURES[i],GESTURES[j]],indices=[i,j],response_span=float(np.ptp(filt,axis=1).max()),coef=a.tolist(),gain=gain.tolist())
 return best

if __name__=='__main__':
 import time
 start=time.time();prep('left',38);simulate(founders[0],'left',38,800,96000,.4)
 # Explicit family offsets: two bounded individual variations of preferred C.
 d1=np.zeros(10);d1[[1,2,4,7]]=[.08,.06,-.07,-.09];d2=-d1
 genomes=founders+[individual(founders[2],d1),individual(founders[2],d2)]
 rows=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for r in pool.map(gest_eval,[(i,g,96000) for i,g in enumerate(genomes)]):
   r['fit']=fit_gest(r);rows.append(r);save(rows,'gesture_bank.json');print(r['id'],r['fit'],round(time.time()-start,1),flush=True)
  best=min(rows,key=lambda r:r['fit']['loss']);ids=sorted(set([1,2,best['id']]))
  full=[]
  for r in pool.map(gest_eval,[(i,genomes[i],192000) for i in ids]):
   r['fit']=fit_gest(r);full.append(r);save(full,'gesture_full.json');print('full',r['id'],r['fit'],flush=True)
 # Verify synthetic instrument/session inference for bounded individual deviations.
 synth=[];rng=np.random.default_rng(42)
 for actual in rows[3:]:
  h=np.array(actual['spectra']);amp=np.array([m['rms'] if m['valid'] else -300 for m in actual['metrics']]);hc=center(h);pw=10**(h/10);pw/=pw.sum(axis=1,keepdims=True)
  for session,(i,j) in enumerate([(14,10),(11,7)]):
   if min(amp[i],amp[j])<=-65:continue
   ix=np.where(G==0,i,j);a=rng.uniform(-1,1,8)*BOUNDS*.20;filt=np.einsum('chk,k->ch',D,a);gain=rng.uniform(15,25,2)
   sy=hc[ix,None,:]+filt[None,:,:]+rng.normal(0,.35,Y.shape);sl=amp[ix,None]+10*np.log10(np.einsum('ph,ch->pc',pw,10**(filt/10)))[ix]+gain+rng.normal(0,.25,R.shape)
   for test in rows:
    fit=fit_gest(test,sy,sl);synth.append(dict(actual=actual['id'],session=session,expected=[GESTURES[i],GESTURES[j]],test=test['id'],**fit))
   save(synth,'gesture_synthetic.json')
   print('recovery',actual['id'],session, min([r for r in synth if r['actual']==actual['id'] and r['session']==session],key=lambda r:r['loss'])['test'],flush=True)
