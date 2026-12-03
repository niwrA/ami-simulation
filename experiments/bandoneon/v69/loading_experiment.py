import os,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.signal import resample_poly,welch
from scipy.io.wavfile import write,read
from concurrent.futures import ProcessPoolExecutor
from loading import parameters,run,ga
OUT=Path(os.environ['V69_OUT']); SR=48000; GAIN=ga.b.GAIN
# center is signed normalized distance from centerline; 0.5 is half-width centroid, 1 is edge.
CASES={'C_reference':(.5,100.,False,5e-6),'edge_load':(1.,100.,False,5e-6),'edge_tip':(1.,100.,True,5e-6),'edge_tip_Q300':(1.,300.,True,5e-6),'edge_tip_Q30':(1.,30.,True,5e-6),'edge_tip_symmetric':(1.,100.,True,0.)}
def sim(hand,n,p,u,fs,variant):
 pp,P,m,f=parameters(hand,n); center,Q,tip,asym=CASES[variant]; mq=np.broadcast_to(np.array([100.,Q,Q]),(2,3)).copy()
 mom,x,qo,dp,power=run(p,u,fs,pp[1],pp[2],pp[3],P,m,f,pp[9],pp[13],pp[15],pp[8],pp[16],pp[19],pp[6],pp[7],pp[10],pp[11],np.ones(3,dtype=np.int64),asym,center,mq,tip)
 y=resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)+.35*1.2*np.gradient(qo)*fs/(4*np.pi),1,fs//SR)
 assert np.isfinite(y).all() and np.isfinite(x).all()
 return y,x,dp,power,f

def sweep(task):
 hand,n,variant,fs=task;t=np.arange(round(6.4*fs))/fs;p=np.interp(t,[0,.15,2.65,3.55,6.05,6.4],[0,0,800,800,0,0]);u=np.clip((t-.05)/.005,0,1)*np.clip((6.3-t)/.005,0,1)
 y,x,dp,power,f=sim(hand,n,p,u,fs,variant); rows=[]
 for direction in ['up','down']:
  for pressure in [200,400,600,800]:
   center=.15+pressure/320 if direction=='up' else 6.05-pressure/320
   if pressure==800:center=2.9 if direction=='up' else 3.3
   sl=slice(round((center-.12)*fs),round((center+.12)*fs));sy=slice(round((center-.12)*SR),round((center+.12)*SR));a=y[sy];hz,ps=welch(a,SR,nperseg=8192);tot=max(ps.sum(),1e-30)
   row=dict(hand=hand,midi=n,variant=variant,fs=fs,direction=direction,pressure=pressure,rms=np.std(a),high_pct=100*ps[hz>=3000].sum()/tot,centroid=(hz*ps).sum()/tot)
   for r in range(2):
    for i,k in enumerate(['B1','B2','T1']):
     row[f'{k}_{r}_um']=x[r,i,sl].std()*1e6;row[f'{k}_{r}_power_mW']=power[r,i,sl].mean()*1000
     if i:
      h,s=welch(x[r,i,sl],fs,nperseg=16384);row[f'{k}_{r}_near_mode_pct']=100*s[abs(h-f[r,i])<.05*f[r,i]].sum()/max(s.sum(),1e-40)
   rows.append(row)
 write(OUT/f'{hand}_{n}_{variant}_{fs}.wav',SR,(GAIN*y).astype('float32'));print(task,'done',flush=True)
 return rows

def phrase(task):
 row,variant=task;fs=192000;N=round(8.82*SR);n=int(row['midi']);on=row['start'];off=row['end'];cmd=on-row['advance_ms']/1000;lo=max(0,round((cmd-.08)*SR));hi=min(N,round((off+.35)*SR));t=lo/SR+np.arange((hi-lo)*4)/fs
 depth=.004*(.5-.5*np.cos(np.pi*np.clip((t-cmd)/(row['opening_ms']/1000),0,1)))*(.5+.5*np.cos(np.pi*np.clip((t-(off-.012))/(row['release_ms']/1000),0,1)))
 curve=pd.read_csv(Path(os.environ['V64_INPUT'])/'pressure.csv');p=np.interp(t,curve.t,curve.p);y,*_=sim('right',n,p,ga.area_fraction(depth,ga.Keyboard()),fs,variant);a=np.zeros(N);a[lo:hi]=y;return a
if __name__=='__main__':
 OUT.mkdir(exist_ok=True,parents=True)
 sim('right',74,np.full(2000,500.),np.ones(2000),192000,'C_reference')
 tasks=[(h,n,v,192000) for h,n in [('left',60),('right',67),('right',74)] for v in CASES]+[('right',74,v,384000) for v in ['C_reference','edge_tip','edge_tip_Q300']]
 rows=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for r in pool.map(sweep,tasks):
   rows+=r;pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False)
  gs=pd.read_csv(Path(os.environ['V64_INPUT'])/'gestures.csv');gs=gs[gs.variant=='reference_shaped'].to_dict('records')
  for variant in ['C_reference','edge_tip','edge_tip_Q300']:
   a=sum(pool.map(phrase,[(row,variant) for row in gs]));write(OUT/f'phrase_{variant}.wav',SR,(GAIN*a).astype('float32'));print('phrase',variant,flush=True)
 for variant in CASES:
  a=np.concatenate([np.r_[read(OUT/f'{h}_{n}_{variant}_192000.wav')[1],np.zeros(SR//2)] for h,n in [('left',60),('right',67),('right',74)]]);write(OUT/f'all_{variant}.wav',SR,a.astype('float32'))
