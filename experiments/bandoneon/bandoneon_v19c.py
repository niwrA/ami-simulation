"""Resting-elevation sensitivity of the FEM-profiled bass pair; no source-level gain changes."""
from pathlib import Path
import numpy as np
import csv
from numba import njit
from scipy.io.wavfile import write
import inspect
import bandoneon_v19b as b
ROOT=Path(__file__).parent
# The sole solver change is one rest elevation per reed instead of one per pair.
source=inspect.getsource(b.solve.py_func).replace('rest+x[r]','rest[r]+x[r]')
exec(source)
FS=b.FS; SR=b.SR

def main():
 t=np.arange(FS*2)/FS;u=np.zeros(len(t))
 for a,e in [(.15,.23),(.5,1.5)]:
  ramp=lambda z:.5-.5*np.cos(np.pi*np.clip((t-z)/.005,0,1));u=np.maximum(u,ramp(a)*(1-ramp(e)))
 cases=['fixed','half_percent','one_percent','two_percent']; rows=[]; audio={}
 for pitch in [73.416,97.999,146.832,293.665]:
  L,W,H,P,M,tip=b.geometry(pitch,'profile')
  for p in [200,500,800]:
   for name in cases:
    rest=np.full(2,.00025) if name=='fixed' else L*{'half_percent':.005,'one_percent':.01,'two_percent':.02}[name]
    mom,x,qo,dp,flows=solve(np.full_like(t,p),u,FS,pitch,L,W,H,P,M,120e-6,10e-6,100e-6,rest)
    y=b.sound(mom,qo);assert np.isfinite(y).all() and np.isfinite(x).all()
    sl=slice(int(.9*FS),int(1.4*FS));xx=x[:,sl];freq=np.fft.rfftfreq(xx.shape[1],1/FS);xxd=xx-xx.mean(axis=1,keepdims=True)
    spec=abs(np.fft.rfft(xxd*np.hanning(xx.shape[1]),axis=1));peak=freq[np.argmax(spec,axis=1)]
    row=[pitch,p,name,*rest,*b.metrics(y,x,flows,pitch),*np.std(xx,axis=1),*np.mean(xx,axis=1),*peak]
    rows.append(row);audio[pitch,p,name]=y;print(row,flush=True)
 with open(ROOT/'bandoneon_v19c_metrics.csv','w') as f:
  w=csv.writer(f);w.writerow(['hz','pa','case','lower_rest_m','upper_rest_m','sustain_rms','mean_flow_m3_s','ac_flow_m3_s','peak_displacement_m','fraction_below_1khz','tap_rms','octave_band_db','lower_std_m','upper_std_m','lower_mean_m','upper_mean_m','lower_peak_hz','upper_peak_hz']);w.writerows(rows)
 gain=.85/max(np.max(abs(y)) for y in audio.values());print('common gain',gain,flush=True)
 for name in cases:
  y=np.concatenate([audio[f,p,name] for f in [73.416,97.999,146.832,293.665] for p in [200,500,800]])
  write(ROOT/f'bandoneon_v19c_{name}.wav',SR,(gain*y).astype(np.float32))

if __name__=='__main__':main()
