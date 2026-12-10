"""Isolated F4 attack diagnostics, no pitch gate for short events."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from poly_trial import geometry,args,D,area_fraction
from impedance_trial import BASE
from experiment import options
from poly_kernel import run_poly
HERE=Path(__file__).parent
EVENTS=[(.12,.15),(.55,.63),(1.,1.14),(1.6,2.1)]
def run(fs,target,out):
 sr=48000;t=np.arange(round(2.3*fs))/fs;ramp=lambda s,d:.5-.5*np.cos(np.pi*np.clip((t-s)/d,0,1));p=target*ramp(.005,.04)
 depth=np.zeros_like(t)
 for a,b in EVENTS:depth=np.maximum(depth,.004*ramp(a,.008)*(1-ramp(b,.012)))
 g=geometry(json.loads((HERE/'inventory/right_65.json').read_text()),BASE)
 mom,x,q,dp,power,tr,inlet,vt=run_poly(p,area_fraction(depth)[None,:],fs,*args([g]),.02,.005,1.,.04,*options(1,'C_base'))
 assert all(np.isfinite(v).all() for v in (mom,x,q,dp,power,tr,inlet,vt));cb=.02/(1.2*343**2);assert np.max(abs(cb*(tr[0]-np.r_[0.,tr[0,:-1]])*fs-(tr[2]-inlet.sum(axis=0))))<1e-10
 y=D['gain']*resample_poly(np.gradient(mom[0].sum(axis=0))*fs/(4*np.pi*343)+.35*1.2*np.gradient(q[0])*fs/(4*np.pi),1,fs//sr);assert np.max(abs(y))<1
 write(out/f'F4_{target}_{fs}.wav',sr,y.astype('float32'))
 ref=y[round(1.9*sr):round(2.08*sr)].std();rref=x[0,:,0,round(1.9*fs):round(2.08*fs)].std(axis=1)
 rows=[]
 for a,b in EVENTS:
  # Window-centre timing relative to beginning of commanded motion; no release included.
  seg=y[round(a*sr):round(b*sr)];n=round(.01*sr);env=np.sqrt(np.convolve(seg**2,np.ones(n)/n,mode='valid'));idx=np.flatnonzero(env>=.5*ref)
  s=x[0,:,0,round(a*fs):round(b*fs)];w=round(.01*fs);mu=np.array([np.convolve(z,np.ones(w)/w,mode='valid') for z in s]);rms=np.sqrt(np.maximum(0,np.array([np.convolve(z*z,np.ones(w)/w,mode='valid') for z in s])-mu*mu));ridx=[np.flatnonzero(rms[i]>=.5*rref[i]) for i in range(2)]
  rows.append(dict(fs=fs,target_pa=target,duration_ms=round((b-a)*1000),pre_key_audio_rms_dbfs=20*np.log10(max(y[round((a-.04)*sr):round(a*sr)].std(),1e-15)),reference_rms_dbfs=20*np.log10(ref),peak_rel_db=20*np.log10(max(env.max(),1e-15)/ref),half_audio_ms=idx[0]/sr*1000+5 if len(idx) else None,half_lower_ms=ridx[0][0]/fs*1000+5 if len(ridx[0]) else None,half_octave_ms=ridx[1][0]/fs*1000+5 if len(ridx[1]) else None,lower_peak_rel=float(rms[0].max()/rref[0]),octave_peak_rel=float(rms[1].max()/rref[1])))
 return rows
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--fs',type=int,choices=[96000,192000],default=192000);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True);rows=[]
 for p in [350,650]:rows+=run(a.fs,p,a.out)
 with (a.out/'summary.csv').open('w',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print(*rows,sep='\n')
