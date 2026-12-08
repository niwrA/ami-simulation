"""Two-passage pressure inference with a session-shared response, exact discrete search.
Calibrate on nonoverlapping training windows; predict other windows with no refit.
"""
from recording_calibration import *
from scipy.optimize import least_squares
import itertools
G=(times>=4).astype(int); TW=np.where(G[TRAIN]==0,1/(2*np.sum(G[TRAIN]==0)),1/(2*np.sum(G[TRAIN]==1)))
# family genome + bounded individual deviations in normalized physical coordinates
# (only used in synthetic test; no second real instrument identity is available).
def individual(family,delta):
 return LO+np.clip((np.asarray(family)-LO)/(HI-LO)+np.clip(delta,-.12,.12),0,1)*(HI-LO)

def group_fit(h,amp,y=Y,r=R,response=True,level_weight=1.,bound_scale=.5,distinct=False):
 hc=center(h); power=10**(h/10);power/=power.sum(axis=1,keepdims=True)
 best=None
 for i,j in itertools.product(range(len(PRES)),repeat=2):
  if min(amp[i],amp[j])<=-65 or (distinct and i==j):continue
  ix=np.where(G==0,i,j); delta_y=y[TRAIN&G.astype(bool)].mean(axis=0)-y[TRAIN&~G.astype(bool)].mean(axis=0); delta_h=hc[j]-hc[i];contrast=float(np.sqrt(np.mean(np.sum((delta_y-delta_h)**2*W,axis=-1))))
  def predict(a):
   filt=np.einsum('chk,k->ch',D,a)
   sh=hc[ix,None,:]+filt[None,:,:]
   adjust=10*np.log10(np.maximum(np.einsum('ph,ch->pc',power,10**(filt/10)),1e-30))
   level=amp[ix,None]+adjust[ix]
   gain=np.sum((r[TRAIN]-level[TRAIN])*TW[:,None],axis=0)
   return sh,level+gain,gain,filt
  def residual(a):
   sh,lev,_,_=predict(a)
   return np.r_[((y[TRAIN]-sh[TRAIN])*np.sqrt(TW[:,None,None]*W/2)).ravel(),((r[TRAIN]-lev[TRAIN])*np.sqrt(TW[:,None]*level_weight/2)).ravel(),a*np.sqrt(REG)]
  a=least_squares(residual,np.zeros(8),bounds=(-BOUNDS*bound_scale,BOUNDS*bound_scale),max_nfev=30).x if response else np.zeros(8)
  val=float(np.sum(residual(a)**2)+.5*contrast**2)
  if best is None or val<best['loss']:
   sh,lev,gain,filt=predict(a);err=np.sqrt(np.sum((y-sh)**2*W,axis=-1)); levelerr=r-lev
   best=dict(loss=val,train=float(np.sqrt(np.mean(err[TRAIN]**2))),hold_left=float(np.sqrt(np.mean(err[~TRAIN,0]**2))),hold_right=float(np.sqrt(np.mean(err[~TRAIN,1]**2))),contrast_error=contrast,level_train=float(np.sqrt(np.mean(levelerr[TRAIN]**2))),level_hold=float(np.sqrt(np.mean(levelerr[~TRAIN]**2))),pressure=[int(PRES[i]),int(PRES[j])],response_span=float(np.ptp(filt,axis=1).max()),coef=a.tolist(),gain=gain.tolist())
 return best

def fit_row(r,weight=1.,scale=.5,distinct=False):
 h=np.array(r['spectra']);amp=np.array([v['rms'] if v['valid'] else -300 for v in r['metrics']]);return group_fit(h,amp,level_weight=weight,bound_scale=scale,distinct=distinct)
if __name__=='__main__':
 rows=json.loads((OUT/'population_v111.json').read_text());full=[json.loads((OUT/f'full_{i}.json').read_text()) for i in range(3)]
 result=[]
 for r in rows+full:
  a=fit_row(r); result.append(dict(id=r['id'],fs=r['fs'],g=r['g'],**a));print(r['id'],r['fs'],round(a['loss']**.5,2),a['pressure'],round(a['contrast_error'],2),round(a['hold_right'],2),flush=True)
 save(result,'group_results.json')
 sens=[]
 for r in full:
  for weight,scale in itertools.product([.15,1.,4.],[.25,.5,1.]):
   a=fit_row(r,weight,scale);sens.append(dict(id=r['id'],level_weight=weight,bound_scale=scale,**a))
 save(sens,'sensitivity.json')
 # Simulated recovery of two individual instruments, one family genome, two observation sessions.
 # No claim of real identification: use exact known bank rows with distinct gestures.
 synth=[]; rng=np.random.default_rng(42)
 for actual in full[1:]:
  h=np.array(actual['spectra']);amp=np.array([m['rms'] for m in actual['metrics']]);hc=center(h);power=10**(h/10);power/=power.sum(axis=1,keepdims=True)
  for session in range(2):
   idx=np.where(G==0,4,2) if session==0 else np.where(G==0,3,1)
   a=rng.uniform(-1,1,8)*BOUNDS*.25;filt=np.einsum('chk,k->ch',D,a);gain=rng.uniform(15,25,2)
   sy=hc[idx,None,:]+filt[None,:,:]+rng.normal(0,.35,Y.shape);sr=amp[idx,None]+10*np.log10(np.einsum('ph,ch->pc',power,10**(filt/10)))[idx]+gain+rng.normal(0,.25,R.shape)
   for test in full:
    sh=np.array(test['spectra']);sa=np.array([v['rms'] if v['valid'] else -300 for v in test['metrics']]);fit=group_fit(sh,sa,sy,sr);synth.append(dict(actual=actual['id'],session=session,expected=PRES[idx[[0,-1]]].tolist(),test=test['id'],**fit))
 save(synth,'synthetic_recovery.json')
 print('synthetic winners',[(i,s,min((r for r in synth if r['actual']==i and r['session']==s),key=lambda r:r['loss'])['test']) for i in [1,2] for s in [0,1]])
