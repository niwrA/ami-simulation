"""Valve and pressure attack experiment. Reduced order, not CFD.
Valve is a variable inlet resistance; closed valve isolates upstream chamber.
"""
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from numba import njit
import subprocess,csv,inspect
from bandoneon_v08 import solve as old
ROOT=Path(__file__).parent
# Keep v08 equations, modify inlet conductance and closure condition only.
src=inspect.getsource(old.py_func).replace('def solve(p,f,fs,n,h,reciprocal):','def solve(p,opening,f,fs,n,h,reciprocal):').replace('qi=(qi+beta*(p[i]-pu+a*total))/d','''if opening[i] <= 0:
   qi=0.
  else:
   # Linear resistance approximation; valve area fraction controls resistance.
   rv=R/(opening[i]*opening[i])
   qi=(qi+beta*(p[i]-pu+a*total))/(1+dt*rv/I+a*beta)''')
exec(src,globals())

def main():
 fs=96000; sr=48000; t=np.arange(fs*4)/fs
 def ramp(start,duration):
  u=np.clip((t-start)/duration,0,1); return .5-.5*np.cos(np.pi*u)
 cases=[('held_slow',.5, .5,1.5,.025),('held_fast',.5,.5,.08,.025),('prepressure_fast',.2,1.0,.4,.025),('prepressure_slow_valve',.2,1.0,.4,.18),('simultaneous',.5,.5,.08,.025)]
 # Held cases open button before pressure, simultaneous at pressure onset.
 cases[0]=('held_slow',.8,.2,1.5,.025); cases[1]=('held_fast',.8,.2,.08,.025)
 def render(p,b):
  D=np.zeros(len(t)); M=D.copy(); traces=[]
  for ratio in [1,2]:
   mom,x,q,dp,qo,W,L=solve(p,b,369.994*ratio,fs,16,.00022,True)
   D+=np.gradient(mom)*fs/(4*np.pi*343); M+=1.2*np.gradient(qo)*fs/(4*np.pi)
   traces.append((x,dp)); assert np.isfinite(x).all()
  return resample_poly(D,1,2),resample_poly(M,1,2),traces
 # Use fixed radiation ratio calibrated on v08 control pressure trajectory, reciprocal off.
 tt=np.arange(fs*10)/fs; pp=900*np.sin(np.pi*np.clip((tt-.3)/8.8,0,1))**2; D=np.zeros(len(tt)); M=D.copy()
 for ratio in [1,2]:
  mom,x,q,dp,qo,W,L=old(pp,369.994*ratio,fs,16,.00022,False)
  D+=np.gradient(mom)*fs/(4*np.pi*343); M+=1.2*np.gradient(qo)*fs/(4*np.pi)
 balance=np.linalg.norm(resample_poly(D,1,2))/np.linalg.norm(resample_poly(M,1,2)); print('balance',balance,flush=True)
 outputs=[]; rows=[]
 for name,ps,bs,pr,br in cases:
  p=600*ramp(ps,pr); b=ramp(bs,br)*(1-ramp(3.2,.025)); D,M,traces=render(p,b); y=D+balance*M; outputs.append((name,y))
  # Mechanical onset: 20 ms displacement standard deviation exceeds 50 um for 3 consecutive windows.
  for ratio,(x,dp) in zip([1,2],traces):
   z=x[:len(x)//1920*1920].reshape(-1,1920).std(axis=1); hits=np.where((z[:-2]>50e-6)&(z[1:-1]>50e-6)&(z[2:]>50e-6))[0]; onset=hits[0]*.02 if len(hits) else np.nan
   rows.append([name,ratio,ps,bs,pr,br,onset,onset-max(ps,bs),np.max(abs(x))*1000]); print(rows[-1],flush=True)
  assert np.isfinite(y).all()
 gain=.85/max(np.max(abs(y)) for _,y in outputs)
 for name,y in outputs:
  path=ROOT/f'bandoneon_v10_{name}.wav'; write(path,sr,(gain*y).astype(np.float32)); subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(path),'-b:a','192k',str(path.with_suffix('.mp3'))],check=True)
 with open(ROOT/'bandoneon_v10_metrics.csv','w') as f:
  w=csv.writer(f); w.writerow(['case','reed_ratio','pressure_start_s','button_start_s','pressure_ramp_s','valve_ramp_s','onset_s','latency_s','peak_displacement_mm']); w.writerows(rows)
if __name__=='__main__':main()
