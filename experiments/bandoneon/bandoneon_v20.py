"""Sensitivity test: mechanical damping and bass amplitude modulation. Not calibrated."""
import numpy as np, csv, inspect
from pathlib import Path
from numba import njit
from scipy.signal import hilbert, butter, sosfiltfilt
from scipy.io.wavfile import write
import bandoneon_v19b as b
ROOT=Path(__file__).parent
src=inspect.getsource(b.solve.py_func).replace('gap_tip,rest):','gap_tip,rest,quality):').replace('rest+x[r]','rest[r]+x[r]').replace('c=M*2*np.pi*f/100','c=M*2*np.pi*f/quality')
exec(src)
def main():
 fs=b.FS;sr=b.SR;t=np.arange(fs*2)/fs;u=np.zeros(len(t))
 for a,e in [(.15,.23),(.5,1.5)]:
  ramp=lambda z:.5-.5*np.cos(np.pi*np.clip((t-z)/.005,0,1));u=np.maximum(u,ramp(a)*(1-ramp(e)))
 rows=[];audio={}
 for pitch in [73.416,146.832,293.665]:
  L,W,H,P,M,tip=b.geometry(pitch,'profile')
  for p in [500,800]:
   for quality in [100.,50.,25.,12.5]:
    mom,x,qo,dp,flows=solve(np.full_like(t,p),u,fs,pitch,L,W,H,P,M,120e-6,10e-6,100e-6,L*.01,quality)
    y=b.sound(mom,qo);xx=x[:,int(.9*fs):int(1.4*fs)];env=[]
    for r in range(2):
     f=pitch*2**r; sig=sosfiltfilt(butter(3,[f*.75,f*1.25],fs=fs,btype='bandpass',output='sos'),xx[r]);amp=abs(hilbert(sig))[int(.08*fs):-int(.08*fs)];env.append(np.std(amp)/max(np.mean(amp),1e-20))
    assert np.isfinite(y).all(); rows.append([pitch,p,quality,*b.metrics(y,x,flows,pitch),*np.std(xx,axis=1),*env]);audio[pitch,p,quality]=y
    print(rows[-1],flush=True)
 with open(ROOT/'bandoneon_v20_metrics.csv','w') as f:
  w=csv.writer(f);w.writerow(['hz','pa','Q','rms','mean_flow','ac_flow','peak_m','fraction_below_1khz','tap_rms','octave_db','lower_sd','upper_sd','lower_envelope_cv','upper_envelope_cv']);w.writerows(rows)
 gain=.85/max(np.max(abs(y)) for y in audio.values())
 for quality in [100.,50.,25.,12.5]:write(ROOT/f'bandoneon_v20_Q{quality:g}.wav',sr,(gain*np.concatenate([audio[f,p,quality] for f in [73.416,146.832,293.665] for p in [500,800]])).astype(np.float32))
if __name__=='__main__':main()
