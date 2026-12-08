"""Continuous prescribed-reservoir pressure pilot; no v112 source assumed."""
import sys
REQUESTED_FS=int(sys.argv[3]) if len(sys.argv)>3 else 96000
SOFT="--soft" in sys.argv[4:]
from recording_calibration import *
from scipy.optimize import lsq_linear
from concurrent.futures import ProcessPoolExecutor
from scipy.io.wavfile import write
from pathlib import Path
# 0.9 s initial plateau, ramp to target at 1.3 s, hold until 2.35 s.
CASES=[('constant350',350,350),('constant500',500,500),('constant800',800,800),('800to350',800,350),('800to500',800,500),('650to350',650,350)]
WIN=[(.65,.90),(1.3,1.55),(1.55,1.80),(2.0,2.25)]

def trial(task):
 i,name,first,last,fs,hand,n=task;g=founders[i];pp,P,m,f=prep(hand,n)
 t=np.arange(round(2.55*fs))/fs
 ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1))
 p=first*ramp(.005,.04)+(last-first)*ramp(.95,.35)
 u=ga.area_fraction(.004*ramp(.08,.008)*(1-ramp(2.35,.012)),ga.Keyboard())
 plate,root,tip,end,setting,path,edge,Q,cham,port=g
 mom,x,q,dp,power=run_geometry(p,u,fs,pp[1],pp[2],pp[3],P,m,f,pp[9]*setting,pp[13],pp[15]*root,pp[8]*tip,pp[16]*end,pp[19],pp[6]*port,pp[7]*cham,pp[10],pp[11],np.ones(3,dtype=np.int64),5e-6,.5,np.full((2,3),Q),False,plate*.001,path*.001,edge)
 assert all(np.isfinite(a).all() for a in (mom,x,q,dp,power))
 y=GAIN*resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)+.35*1.2*np.gradient(q)*fs/(4*np.pi),1,fs//SR)
 rows=[];target=440*2**((n-69)/12)
 for start,stop in WIN:
  sl=slice(round(start*fs),round(stop*fs));a=y[round(start*SR):round(stop*SR)];f0=pitch(x[0,0,sl],fs,f[0,0]);f1=pitch(x[1,0,sl],fs,f[1,0]);cents=1200*np.log2(f0/target)
  hz=np.fft.rfftfreq(65536,1/SR);z=abs(np.fft.rfft((a-a.mean())*np.hanning(len(a)),65536));h=np.array([np.max(z[abs(hz-k*f0)<max(4,.003*k*f0)],initial=1e-30) for k in range(1,25)])
  amp=20*np.log10(max(a.std(),1e-15));peak=float(np.max(np.abs(x[:,:,sl])/pp[1][:,None,None]));gate=bool(abs(cents)<=35 and abs(f1-2*f0)<=3 and amp>-65 and peak<.2)
  rows.append(dict(start=start,stop=stop,pressure=float(p[sl].mean()),rms=amp,cents=cents,octave_mismatch=f1-2*f0,peak_over_length=peak,dp_mean=float(dp[sl].mean()),high_pct=100*np.sum(h[7:]**2)/max(np.sum(h*h),1e-30),gate=gate,h=center(np.maximum(20*np.log10(np.maximum(h,1e-30)/max(h[0],1e-30)),-55)).tolist()))
 tag=f'{i}_{name}_{fs}_{n}';out=OUT/'renders';out.mkdir(exist_ok=True);write(out/f'{tag}.wav',SR,y.astype('float32'))
 row=dict(founder='ABC'[i],case=name,fs=fs,midi=n,peak=float(abs(y).max()),windows=rows);(out/f'{tag}.json').write_text(json.dumps(row,indent=2));return row

def score(row):
 a,b=row['windows'][0],row['windows'][-1]; h=np.array([a['h'],b['h']]); amp=np.array([a['rms'],b['rms']]);ix=(times>=4).astype(int);diff=h[1]-h[0];
 # fixed shared session response, fit only training times. No pressure refit on holdout.
 weights=np.where(ix[TRAIN]==0,1/(2*np.sum(ix[TRAIN]==0)),1/(2*np.sum(ix[TRAIN]==1)))
 matrix=(np.tile(D[None,:,:,:],(TRAIN.sum(),1,1,1))*np.sqrt(weights[:,None,None,None]*W[None,None,:,None]/2)).reshape(-1,8)
 rhs=((Y[TRAIN]-h[ix[TRAIN],None,:])*np.sqrt(weights[:,None,None]*W[None,None,:]/2)).ravel()
 coef=lsq_linear(np.vstack([matrix,np.diag(np.sqrt(REG))]),np.r_[rhs,np.zeros(8)],bounds=(-BOUNDS*.5,BOUNDS*.5)).x
 filt=np.einsum('chk,k->ch',D,coef);pred=h[ix,None,:]+filt[None,:,:];err=np.sqrt(np.sum((Y-pred)**2*W,axis=-1))
 # approximate level response from harmonic peak-power weights (as in v111).
 power=10**(h/10);power/=power.sum(axis=1,keepdims=True);lev=amp[ix,None]+10*np.log10(np.einsum('ph,ch->pc',power,10**(filt/10)))[ix];gain=np.sum((R[TRAIN]-lev[TRAIN])*weights[:,None],axis=0);lev+=gain
 obs=Y[TRAIN&(ix==1)].mean(axis=0)-Y[TRAIN&(ix==0)].mean(axis=0);dc=float(np.sqrt(np.mean(np.sum((obs-diff)**2*W,axis=-1))));observed=R[TRAIN&(ix==1)].mean(axis=0)-R[TRAIN&(ix==0)].mean(axis=0);predicted=lev[ix==1].mean(axis=0)-lev[ix==0].mean(axis=0)
 return dict(founder=row['founder'],case=row['case'],fs=row['fs'],gate=bool(a['gate'] and b['gate']),early_cents=a['cents'],late_cents=b['cents'],early_rms=a['rms'],late_rms=b['rms'],delta_rms=b['rms']-a['rms'],contrast_error=dc,level_change_error=float(np.sqrt(np.mean((observed-predicted)**2))),holdout_shape=float(np.sqrt(np.mean(err[~TRAIN]**2))),train_shape=float(np.sqrt(np.mean(err[TRAIN]**2))),response_span=float(np.ptp(filt,axis=1).max()))

if __name__=='__main__':
 import time
 fs=REQUESTED_FS
 tasks=[(i,name,a,b,fs,'left',38) for i in range(3) for name,a,b in CASES]
 if fs==192000:tasks=[(i,name,a,b,fs,'left',38) for i in [1,2] for name,a,b in CASES if name in ['constant350','constant500','800to350','800to500']]
 if SOFT:
  if fs!=192000:raise ValueError('soft trial requires 192000 Hz')
  tasks=[(i,name,a,b,fs,'left',38) for i in [1,2] for name,a,b in [('constant200',200,200),('800to200',800,200)]]
 prep('left',38);simulate(founders[2],'left',38,500,96000,.4)
 with ProcessPoolExecutor(max_workers=4) as pool:
  for r in pool.map(trial,tasks):print(r['founder'],r['case'],[(round(w['rms'],1),round(w['cents'],1),w['gate']) for w in r['windows']],flush=True)
 rows=[json.loads(p.read_text()) for p in (OUT/'renders').glob('*.json')];pd.DataFrame([score(r) for r in rows]).sort_values(['fs','founder','case']).to_csv(OUT/'history_scores.csv',index=False)
 pd.DataFrame([{**{k:r[k] for k in ['founder','case','fs','midi']},**{k:v for k,v in w.items() if k!='h'}} for r in rows for w in r['windows']]).to_csv(OUT/'history_windows.csv',index=False)
