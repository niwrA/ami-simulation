import os,sys
from types import SimpleNamespace
from pathlib import Path
import numpy as np,pandas as pd
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(os.environ['BANDONEON_LEGACY']);sys.path[:0]=[str(ROOT/'v61'),str(ROOT/'v58'),str(ROOT)]
import benchmark as b
from mechanism import Keyboard,area_fraction
FS=b.FS;SR=b.SR;D=Path(os.environ.get('V66_OUT',str(Path(__file__).parent))); D.mkdir(parents=True,exist_ok=True); A=b.A

def params(h,n,variant='current'):
 p=list(A.args(h,n)[0]);k,v0,_=A.a.calibration();p[10]=np.array([k,k]);p[11]=np.array([2*v0,v0]);p[12]=A.a.thresholded_drag
 if variant=='historical_gap':p[8]=100e-6;p[15]=35e-6;p[16]=150e-6
 return p

def simulate(n,t,p,u,variant='current',h='right'):
 pp=params(h,n,variant);mom,x,qo,dp,flows=A.r.solve_with_strategy(p,u,FS,*pp)
 y=resample_poly(np.gradient(mom.sum(axis=0))*FS/(4*np.pi*343)+.35*1.2*np.gradient(qo)*FS/(4*np.pi),1,4)
 return y,x,dp,pp

def stats(x,dp,pp):
 f,L,W,H,P,M=pp[:6];row={}
 for r in range(2):
  q=x[r];row[f'amp{r}_pct_L']=100*np.ptp(q)/(2*L[r]);row[f'peak{r}_pct_L']=100*np.max(abs(q))/L[r];row[f'hz{r}']=A.r.g.c.peak(q,f*(r+1),FS) if np.std(q)>1e-8 else np.nan
 row['beat_Hz']=abs(row['hz1']-2*row['hz0']);row['dp_rms_Pa']=np.std(dp);return row

def fixed(task):
 n,pressure,variant=task;t=b.tvec(.85);u=area_fraction(.004*np.clip((t-.05)/.005,0,1),Keyboard());y,x,dp,pp=simulate(n,t,np.full_like(t,float(pressure)),u,variant);sl=slice(int(.45*FS),int(.8*FS));row=dict(midi=n,pressure=pressure,variant=variant,**stats(x[:,sl],dp[sl],pp));row['rms']=b.rms(y[int(.45*SR):int(.8*SR)]);return row,y

def phrase(task):
 row,variant=task;n=int(row.midi);on=row.start;off=row.end;cmd=on-row.advance_ms/1000;N=round(8.82*SR);lo=max(0,round((cmd-.08)*SR));hi=min(N,round((off+.35)*SR));t=lo/SR+np.arange((hi-lo)*4)/FS
 depth=.004*(.5-.5*np.cos(np.pi*np.clip((t-cmd)/(row.opening_ms/1000),0,1)))*(.5+.5*np.cos(np.pi*np.clip((t-(off-.012))/(row.release_ms/1000),0,1)))
 curve=pd.read_csv(Path(os.environ.get('V64_INPUT','/mnt/data/v64'))/'pressure.csv');p=np.interp(t,curve.t,curve.p) if row.variant=='reference_shaped' else np.interp(t,[0,.17,N/SR],[0,480,480]);y,x,dp,pp=simulate(n,t,p,area_fraction(depth,Keyboard()),variant)
 rows=[]
 for start in np.arange(on+.08,off-.16,.12):
  sl=(t>=start)&(t<start+.15);rows.append(dict(gesture=row.variant,geometry=variant,midi=n,t=start,pressure=np.mean(p[sl]),**stats(x[:,sl],dp[sl],pp)))
 dry=np.zeros(N);dry[lo:hi]=y
 return rows,dry

if __name__=='__main__':
 rows=[]
 for h,n in [('left',36),('left',60),('right',60),('right',72),('right',75),('right',79),('right',84),('right',90),('right',95)]:
  p=params(h,n);f,L,W,H,P,M=p[:6]
  for r in range(2):rows.append(dict(hand=h,midi=n,reed=r,frequency=f*(r+1),length_mm=L[r]*1000,width_mm=W[r]*1000,min_thick_mm=H[r].min()*1000,max_thick_mm=H[r].max()*1000,root_gap_um=p[15]*1e6,tip_side_gap_um=p[8]*1e6,end_gap_um=p[16]*1e6,rest_um=p[9][r]*1e6))
 pd.DataFrame(rows).to_csv(D/'geometry.csv',index=False)
 fixed((75,480,'current'))
 with ProcessPoolExecutor(max_workers=4) as pool:
  rows=[];clips={v:[] for v in ['current','historical_gap']}
  for row,y in pool.map(fixed,[(n,p,v) for n in [74,75,79] for p in [480,600,800] for v in clips]):
   rows.append(row);clips[row['variant']].append(np.r_[y,np.zeros(SR//5)]);pd.DataFrame(rows).to_csv(D/'fixed.csv',index=False);print(row,flush=True)
  for v,c in clips.items():write(D/f'{v}_stress.wav',SR,(b.GAIN*np.concatenate(c)).astype('float32'))
  gs=pd.read_csv(Path(os.environ.get('V64_INPUT','/mnt/data/v64'))/'gestures.csv');allrows=[]
  for g,v in [('timing_only','current'),('reference_shaped','current'),('reference_shaped','historical_gap')]:
   dry=0
   for rr,d in pool.map(phrase,[(SimpleNamespace(**row),v) for row in gs[gs.variant==g].to_dict("records")]):allrows+=rr;dry+=d
   write(D/f'{g}_{v}_dry.wav',SR,(b.GAIN*dry).astype('float32'))
   pd.DataFrame(allrows).to_csv(D/'phrase.csv',index=False);print('phrase',g,v,flush=True)
