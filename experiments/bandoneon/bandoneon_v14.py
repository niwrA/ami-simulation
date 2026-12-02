"""Prepressurized short taps; v10 solver unchanged. Compare equal gain."""
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from bandoneon_v10 import solve
from bandoneon_v08 import solve as old
import csv, subprocess
root=Path(__file__).parent
fs=96000; sr=48000

def ramp(t,a,d): return .5-.5*np.cos(np.pi*np.clip((t-a)/d,0,1))
def components(p,u,f=369.994):
 d=np.zeros(len(p)); m=d.copy(); xs=[]
 for r in (1,2):
  mom,x,q,dp,qo,W,L=solve(p,u,f*r,fs,16,.00022,True)
  d+=np.gradient(mom)*fs/(4*np.pi*343); m+=1.2*np.gradient(qo)*fs/(4*np.pi); xs.append(x)
 return resample_poly(d,1,2),resample_poly(m,1,2),xs

def main():
 t=np.arange(fs*10)/fs; p=900*np.sin(np.pi*np.clip((t-.3)/8.8,0,1))**2; d=np.zeros(len(t)); m=d.copy()
 for r in (1,2):
  mom,x,q,dp,qo,W,L=old(p,369.994*r,fs,16,.00022,False)
  d+=np.gradient(mom)*fs/(4*np.pi*343); m+=1.2*np.gradient(qo)*fs/(4*np.pi)
 balance=np.linalg.norm(resample_poly(d,1,2))/np.linalg.norm(resample_poly(m,1,2)); print('balance',balance,flush=True)
 t=np.arange(int(fs*.65))/fs; ts=np.arange(len(t)//2)/sr; rows=[]; clips={}
 for pressure in (300,600,900,1200,1800,2400):
  for hold in (.02,.04,.06,.10,.15):
   for valve in (.001,.005,.010):
    p=np.full_like(t,float(pressure)); u=ramp(t,.1,valve)*(1-ramp(t,.1+hold,valve)); d,m,x=components(p,u); y=d+balance*m
    assert np.isfinite(y).all()
    # 5 ms RMS windows; onset relative to 10% of each tap's peak window RMS
    z=np.sqrt(np.mean(y[:len(y)//240*240].reshape(-1,240)**2,axis=1)); start=20; end=round((.1+hold)/.005); peak=z[start:].max(); hit=np.flatnonzero(z[start:]>=.1*peak); onset=5*hit[0] if peak>0 and len(hit) else np.nan
    last=5*(hit[-1]+start-end+1) if peak>0 and len(hit) else np.nan
    rows.append([pressure,hold*1000,valve*1000,peak,onset,max(0,last),np.sqrt(np.mean(y[int(.1*sr):int((.1+hold)*sr)]**2)),max(abs(x[0]))*1000,max(abs(x[1]))*1000]);
    if valve==.005: clips[pressure,hold]=y
  print('done',pressure,flush=True)
 # continuous states across repeated taps; no per-note resetting
 t=np.arange(fs*3)/fs; outs={}
 for pressure in (600,1200,2400):
  u=np.zeros(len(t));
  for a,h in zip((.25,.65,1.05,1.45,1.85,2.25),(.02,.04,.06,.10,.15,.06)):
   u=np.maximum(u,ramp(t,a,.005)*(1-ramp(t,a+h,.005)))
  d,m,x=components(np.full_like(t,float(pressure)),u); outs[f'taps_{pressure}']=d+balance*m
 # same six 60ms taps at 120ms intervals, with continuous residual motion
 for pressure in (600,1200,2400):
  u=np.zeros(len(t))
  for a in .3+np.arange(12)*.12: u=np.maximum(u,ramp(t,a,.005)*(1-ramp(t,a+.06,.005)))
  d,m,x=components(np.full_like(t,float(pressure)),u); outs[f'repeated_{pressure}']=d+balance*m
 gain=.85/max(max(np.max(abs(y)) for y in outs.values()),max(np.max(abs(y)) for y in clips.values()))
 for key,y in outs.items():
  path=root/f'bandoneon_v14_{key}.wav'; write(path,sr,(gain*y).astype(np.float32)); subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(path),'-b:a','192k',str(path.with_suffix('.mp3'))],check=True)
 with open(root/'bandoneon_v14_metrics.csv','w') as f:
  w=csv.writer(f); w.writerow(['pressure_pa','hold_ms','valve_ms','peak_5ms_rms_raw','onset_10pct_ms','release_10pct_ms','during_tap_rms_raw','fundamental_peak_mm','octave_peak_mm']); w.writerows(rows)
 print('gain',gain,flush=True)
if __name__=='__main__': main()
