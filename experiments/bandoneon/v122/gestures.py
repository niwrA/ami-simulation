"""Repeated F4 with a held D2: factorial key opening, inter-note gap and pressure accent.
All runs use the same physical geometries, coupled bellows and dry fixed-gain radiation.
"""
import argparse,csv,json,itertools
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from poly_trial import geometry,args,D,area_fraction
from impedance_trial import BASE
from experiment import options
from poly_kernel import run_poly
HERE=Path(__file__).parent
SR=48000

def moving_sd(z,w):
 c=np.r_[0.,np.cumsum(z,dtype=float)];c2=np.r_[0.,np.cumsum(z*z,dtype=float)]
 return np.sqrt(np.maximum(0,(c2[w:]-c2[:-w])/w-((c[w:]-c[:-w])/w)**2))

def run(fs,gap_ms,open_ms,accent,out):
 t=np.arange(round(1.38*fs))/fs
 ramp=lambda s,d:.5-.5*np.cos(np.pi*np.clip((t-s)/d,0,1))
 p=350*ramp(.005,.04)+accent*ramp(.16,.04)-accent*ramp(.55,.10)
 second=.28+gap_ms/1000;events=[(.20,.28),(second,second+.08),(.82,1.30)]
 depth=np.zeros_like(t)
 for a,b in events:depth=np.maximum(depth,.004*ramp(a,open_ms/1000 if a<.8 else .008)*(1-ramp(b,.012)))
 bass=.004*ramp(.08,.008)*(1-ramp(.66,.012))
 u=area_fraction(np.array([bass,depth]))
 geoms=[geometry(D,D['founders']['C']),geometry(json.loads((HERE/'inventory/right_65.json').read_text()),BASE)]
 mom,x,q,dp,power,tr,inlet,vt=run_poly(p,u,fs,*args(geoms),.02,.005,1.,.04,*options(2,'C_valve'))
 assert all(np.isfinite(v).all() for v in (mom,x,q,dp,power,tr,inlet,vt));cb=.02/(1.2*343**2);assert np.max(abs(cb*(tr[0]-np.r_[0.,tr[0,:-1]])*fs-(tr[2]-inlet.sum(axis=0))))<1e-10;assert abs(tr[3]).max()<1e-12
 assert vt[:,:,0].min()>=0 and vt[:,:,4].min()>-1e-9 and abs(vt[:,:,5]).max()<1e-12
 y=np.array([D['gain']*resample_poly(np.gradient(mom[j].sum(axis=0))*fs/(4*np.pi*343)+.35*1.2*np.gradient(q[j])*fs/(4*np.pi),1,fs//SR) for j in range(2)])
 assert abs(y.sum(axis=0)).max()<1
 tag=f'g{gap_ms}_o{open_ms}_a{accent}'
 write(out/f'{tag}.wav',SR,y.sum(axis=0).astype('float32'))
 ref=x[1,:,0,round(1.08*fs):round(1.27*fs)].std(axis=1);assert min(ref)>1e-6
 rows=[];w=round(.01*fs)
 for i,(a,b) in enumerate(events[:2]):
  sl=slice(round(a*fs),round(b*fs));pre=slice(round((a-.01)*fs),round(a*fs));env=np.array([moving_sd(s,w) for s in x[1,:,0,sl]])
  hits=[np.flatnonzero(e>=.5*r) for e,r in zip(env,ref)];ratio=env.max(axis=1)/ref;res=x[1,:,0,pre].std(axis=1)
  row=dict(fs=fs,gap_ms=gap_ms,open_ms=open_ms,accent_pa=accent,note=i+1,pressure_mean_pa=tr[0,sl].mean(),pressure_sd_pa=tr[0,sl].std(),lower_peak_um=env[0].max()*1e6,octave_peak_um=env[1].max()*1e6,lower_ref_um=ref[0]*1e6,octave_ref_um=ref[1]*1e6,lower_relative=ratio[0],octave_relative=ratio[1],lower_half_ms=hits[0][0]/fs*1000+5 if len(hits[0]) else None,octave_half_ms=hits[1][0]/fs*1000+5 if len(hits[1]) else None,pre_lower_um=res[0]*1e6,pre_octave_um=res[1]*1e6,treble_rms_dbfs=20*np.log10(max(y[1,round(a*SR):round(b*SR)].std(),1e-15)),bass_rms_dbfs=20*np.log10(max(y[0,round(a*SR):round(b*SR)].std(),1e-15)))
  rows.append(row)
 return rows

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fs',type=int,choices=[96000,192000],required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--quick',action='store_true');a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True);rows=[]
 combos=list(itertools.product([25,120],[4,20],[0,300]));combos=[c for c in combos if c[1]==4] if a.quick else combos
 for c in combos:
  rows+=run(a.fs,*c,a.out);print(c,[(round(r['lower_peak_um'],1),round(r['octave_peak_um'],1),r['lower_half_ms'],r['octave_half_ms']) for r in rows[-2:]],flush=True)
  with (a.out/'summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
