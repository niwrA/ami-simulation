"""Finite disturbance tests and mode-frequency diagnostics. No imposed periodic motion."""
import inspect,os
from pathlib import Path
import numpy as np,pandas as pd
from scipy.signal import welch
from loading import run,parameters,ga,njit
from loading_experiment import CASES,sim
src=inspect.getsource(run.py_func).replace('def run(', 'def kicked(').replace('tip_exact):','tip_exact,kick_mode,kick_amp,kick_index):').replace('total=flow-np.sum(area*v)','if i==kick_index: v[0,kick_mode]+=kick_amp*2*np.pi*f[0,kick_mode]\n        total=flow-np.sum(area*v)')
exec(src)
OUT=Path(os.environ['V69_OUT']);fs=384000
if __name__=='__main__':
 rows=[]; freqrows=[]
 for h,n in [('left',60),('right',67),('right',74)]:
  t=np.arange(round(2.2*fs))/fs;u=np.clip((t-.05)/.005,0,1);p=np.full_like(t,800.)
  for variant in ['C_reference','edge_tip_Q300']:
   _,x,_,_,f=sim(h,n,p,u,fs,variant)
   z=x[:,:,round(1.3*fs):round(2.1*fs)];w=np.hanning(z.shape[-1]); hz=np.fft.rfftfreq(z.shape[-1],1/fs);sp=np.abs(np.fft.rfft((z-z.mean(axis=-1,keepdims=True))*w))**2; base=hz[np.argmax(sp[0,0])];
   for r in range(2):
    for i,k in enumerate(['B1','B2','T1']):
     peak=hz[np.argmax(sp[r,i])];near=round(peak/base);freqrows.append(dict(hand=h,midi=n,variant=variant,reed=r,mode=k,dry_mode_Hz=f[r,i],base_Hz=base,dominant_Hz=peak,nearest_harmonic=near,offset_Hz=peak-near*base,rms_um=z[r,i].std()*1e6))
  print('frequency',h,n,flush=True)
 pd.DataFrame(freqrows).to_csv(OUT/'mode_peaks.csv',index=False)
 pp,P,m,f=parameters('right',74);t=np.arange(round(.96*fs))/fs;u=np.clip((t-.05)/.005,0,1);ix=round(.8*fs)
 for variant in ['C_reference','edge_tip_Q300']:
  center,Q,tip,asym=CASES[variant];mq=np.broadcast_to(np.array([100.,Q,Q]),(2,3)).copy()
  for pressure in [0,400,600,800]:
   p=np.full_like(t,float(pressure));args=(p,u,fs,pp[1],pp[2],pp[3],P,m,f,pp[9],pp[13],pp[15],pp[8],pp[16],pp[19],pp[6],pp[7],pp[10],pp[11],np.ones(3,dtype=np.int64),asym,center,mq,tip)
   _,base,*_=kicked(*args,1,0.,ix)
   for mode in [1,2]:
    _,x,*_=kicked(*args,mode,20e-6,ix);d=x[0,mode]-base[0,mode]
    for a,b in [(0,2),(5,10),(15,25),(35,50),(70,100)]:
     zz=d[ix+round(a*fs/1000):ix+round(b*fs/1000)];rows.append(dict(variant=variant,pressure=pressure,mode=['B1','B2','T1'][mode],start_ms=a,end_ms=b,delta_rms_um=np.sqrt(np.mean(zz**2))*1e6))
   print('kick',variant,pressure,flush=True)
 pd.DataFrame(rows).to_csv(OUT/'disturbance.csv',index=False)
