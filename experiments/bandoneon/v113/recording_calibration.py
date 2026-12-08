"""Profile a smooth recording response shared across windows and infer latent pressure.
Usage: python recording_calibration.py V69_DIR D2_comparison.csv
"""
from evolve import *
from scipy.optimize import lsq_linear
from scipy.io.wavfile import read
PRES=np.array([200,350,500,650,800]); W=np.ones(24);W[:4]=1.5; W/=W.sum()
J=json.loads((OUT/'selected.json').read_text());founders=[np.array(c['g']) for c in J['selected'][:3]]
def center(x):return x-np.average(x,axis=-1,weights=W)[...,None]
f=440*2**((38-69)/12)*np.arange(1,25);x=np.log2(f/440);b=np.exp(-.5*((x[:,None]-np.linspace(x.min(),x.max(),4))/1.25)**2);b=center(b.T).T
D=np.stack([np.c_[b,b],np.c_[b,-b]])
BOUNDS=np.array([12.]*4+[4.]*4); REG=np.array([.055]*4+[.18]*4)
times=np.array([2.75,3.,3.25,7.5,7.75,8.,8.25,8.5,8.75,9.,9.25,9.5]);TRAIN=np.isin(times,[2.75,3.,7.5,7.75,8.,8.25]);Y=[];R=[]
for t in times:
 d=raw[raw.start_s==t].sort_values('channel');assert len(d)==2
 Y.append(center(np.maximum(d[cols].values,-55)));R.append(d.rms_dBFS.values)
Y=np.array(Y);R=np.array(R)
M=np.tile(D.reshape(48,8),(TRAIN.sum(),1))*np.tile(np.sqrt(W/2),2*TRAIN.sum())[:,None]
M=np.vstack([M,np.diag(np.sqrt(REG*TRAIN.sum()))])

def profile(h,amp,pressure=PRES,response=True,y=Y,r=R):
 h=center(h);n=len(y);valid=amp>-65
 if not valid.any():return None
 best=None
 for seed in np.flatnonzero(valid):
  ix=np.full(n,seed);a=np.zeros(8)
  for iteration in range(12):
   gain=np.mean(r[TRAIN]-amp[ix[TRAIN],None],axis=0)
   if response:
    v=((y[TRAIN]-h[ix[TRAIN],None,:])*np.sqrt(W/2)).ravel()
    a=lsq_linear(M,np.r_[v,np.zeros(8)],bounds=(-BOUNDS,BOUNDS),lsmr_tol='auto').x
   filt=np.einsum('chk,k->ch',D,a)
   err=np.sum((y[:,None,:,:]-h[None,:,None,:]-filt[None,None,:,:])**2*W,axis=(2,3))/2
   lev=np.mean((r[:,None,:]-amp[None,:,None]-gain[None,None,:])**2,axis=2)
   cost=err+.15*lev;cost[:,~valid]=1e6;new=cost.argmin(axis=1)
   if np.array_equal(ix,new):break
   ix=new
  loss=float(np.mean(cost[np.arange(n),ix][TRAIN])+np.sum(REG*a*a))
  if best is None or loss<best['loss']:
   # Held-out times: choose pressure from left channel; right channel scored without refitting.
   lc=np.sum((y[:,None,0,:]-h[None,:,:]-filt[None,None,0,:])**2*W,axis=-1)+.15*(r[:,None,0]-amp[None,:]-gain[0])**2
   lc[:,~valid]=1e6;ix[~TRAIN]=lc.argmin(axis=1)[~TRAIN]
   resid=y-h[ix,None,:]-filt[None,:,:];e=np.sqrt(np.sum(resid**2*W,axis=-1));early=times<4;late=~early
   delta=(y[late].mean(axis=0)-y[early].mean(axis=0))-(h[ix[late]].mean(axis=0)-h[ix[early]].mean(axis=0))
   best=dict(loss=loss,train=float(np.sqrt(np.mean(e[TRAIN]**2))),hold_left=float(np.sqrt(np.mean(e[~TRAIN,0]**2))),hold_right=float(np.sqrt(np.mean(e[~TRAIN,1]**2))),delta_error=float(np.sqrt(np.mean(np.sum(delta**2*W,axis=-1)))),assignment=pressure[ix].tolist(),coef=a.tolist(),gain=gain.tolist(),response_span=float(np.ptp(filt,axis=1).max()),errors=e.tolist())
 return best

def evaluate(task):
 i,g,fs=task;hs=[];rs=[]
 for p in PRES:
  r,h,_=simulate(g,'left',38,p,fs,1.05);rs.append(r);hs.append(h if h is not None else np.full(24,-55.))
 h=np.array(hs);amp=np.array([r['rms'] if r['valid'] else -300 for r in rs]);flat=profile(h,amp,response=False);obs=profile(h,amp)
 penalty=sum(max(0,abs(r.get('cents',0))-30)*.10+max(0,abs(r.get('octave_mismatch',0))-2)*.3 for r in rs if r['rms']>-65)+2*sum(not r['valid'] for r in rs)+max(0,-55-amp[-1])
 return dict(id=i,g=g.tolist(),fs=fs,flat=flat,obs=obs,penalty=float(penalty),score=float(np.sqrt(obs['loss'])+penalty) if obs else 1e4,metrics=rs,spectra=h.tolist())

def save(rows,name):
 (OUT/name).write_text(json.dumps(rows,indent=2,default=lambda v:v.item() if hasattr(v,'item') else str(v)))

def archived():
 sr,a=read(OUT.parent/'v110/D2_ABC.wav');rows=[]
 for i,g in enumerate(founders):
  hs=[];amp=[]
  for j in range(3):
   start=round((j*5.3+i*1.6)*sr);s=a[start+round(.95*sr):start+round(1.19*sr)].astype(float);hz=np.fft.rfftfreq(65536,1/sr);z=abs(np.fft.rfft((s-s.mean())*np.hanning(len(s)),65536));ff=440*2**((38-69)/12)*2**(np.arange(-65,65.1,.25)/1200);ks=np.arange(1,13);f=ff[np.argmax(np.sum([np.interp(ff*k,hz,z)**2 for k in ks],axis=0))];h=np.array([z[abs(hz-k*f)<max(4,.003*k*f)].max() for k in range(1,25)]);hs.append(norm(20*np.log10(np.maximum(h,1e-30))));amp.append(20*np.log10(max(s.std(),1e-15)))
  h=np.array(hs);amp=np.array(amp);p=np.array([200,500,800]);rows.append(dict(id=i,flat=profile(h,amp,p,False),obs=profile(h,amp,p),spectra=h.tolist(),amp=amp.tolist()))
 save(rows,'archived_founders.json')
 return rows

if __name__=='__main__':
 import time
 start=time.time();arch=archived();print('archived',[(r['id'],r['flat']['hold_right'],r['obs']['hold_right']) for r in arch],flush=True)
 rng=np.random.default_rng(111);prep('left',38);simulate(founders[0],'left',38,800,96000,.4)
 z=np.array([(g-LO)/(HI-LO) for g in founders]);pop=np.vstack([z,np.clip(z[2]+rng.normal(0,.12,(3,10)),0,1),np.clip(z[1]+rng.normal(0,.12,(2,10)),0,1)])
 rows=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for iteration in range(2):
   if iteration:
    trials=[]
    for i in range(len(pop)):
     a,b,c=rng.choice([j for j in range(len(pop)) if j!=i],3,replace=False);v=np.clip(pop[a]+.55*(pop[b]-pop[c]),0,1);mask=rng.random(10)<.75;mask[rng.integers(10)]=True;trials.append(np.where(mask,v,pop[i]))
    trial=np.array(trials)
   else:trial=pop.copy()
   rr=[]
   for r in pool.map(evaluate,[(iteration*len(pop)+i,LO+v*(HI-LO),96000) for i,v in enumerate(trial)]):
    rows.append(r);rr.append(r);save(rows,'population_v111.json');print(r['id'],round(r['score'],3),round(r['obs']['train'],3) if r['obs'] else None,round(r['obs']['hold_right'],3) if r['obs'] else None,round(time.time()-start,1),flush=True)
   if not iteration:scores=rr
   else:
    for i,r in enumerate(rr):
     if r['score']<scores[i]['score']:pop[i]=trial[i];scores[i]=r
  best=min(rows,key=lambda r:r['score']);print('best',best['id'],flush=True)
  candidates={c['id']:c for c in rows[:3]+[best]}
  for r in pool.map(evaluate,[(c['id'],np.array(c['g']),192000) for c in candidates.values()]):
   print('full',r['id'],r['score'],flush=True);save(r,f'full_{r["id"]}.json')
