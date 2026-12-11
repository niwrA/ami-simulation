"""Independent 550 Pa sustained-note calibration; no score fitting."""
import json,csv
from pathlib import Path
import numpy as np
from render import setup,NOTES,run_block,pitch,area_fraction,args
HERE=Path(__file__).parent
fs=96000

def one(g,n,cd0,cd1,pressure):
 t=np.arange(round(.9*fs))/fs;ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1));p=pressure*ramp(.005,.04);u=area_fraction(.004*ramp(.08,.008))[None,:]
 s=(*args([g]),.02,.005,1.,.04,np.zeros(1,dtype=np.int64),np.full(1,.75),np.ones(1),np.ones(1,dtype=np.int64),np.zeros(1,dtype=np.int64),np.full(1,350.),np.full(1,80.),np.full(1,3.),np.full(1,.15),np.array([cd0]),np.array([cd1]),np.ones(1),np.zeros(1))
 z,_=run_block(p,u,fs,*s,None);x=z[1][0,:,0,round(.6*fs):round(.85*fs)];target=440*2**((n-69)/12);sd=x.std(axis=1);c=1200*np.log2(np.array([pitch(x[r],fs,g[5][r,0]) for r in range(2)])/(target*np.array([1,2])));return c,sd

def main():
 gs,_=setup('C_mild');res={};rows=[]
 for j,(h,n) in enumerate(NOTES):
  if h!='left':continue
  g=gs[j]; c,sd=one(g,n,.65,.85,550);assert np.isfinite(c).all() and min(sd)>1e-6
  delta=np.clip(-c,-25,25);scale=2**(delta/1200);res[f'{h}_{n}']=dict(measured_cents=c.tolist(),correction_cents=delta.tolist(),scale=scale.tolist())
  print(h,n,c,delta,flush=True)
  for p in (350,650):
   c0,s0=one(g,n,.65,.85,p);g[5][:,0]*=scale;c1,s1=one(g,n,.65,.85,p);g[5][:,0]/=scale
   rows.append(dict(midi=n,pressure=p,before0=c0[0],before1=c0[1],after0=c1[0],after1=c1[1],before_um0=s0[0]*1e6,before_um1=s0[1]*1e6,after_um0=s1[0]*1e6,after_um1=s1[1]*1e6))
  (HERE/'bass_calibration.json').write_text(json.dumps(res,indent=2))
  with (HERE/'calibration_holdout.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
