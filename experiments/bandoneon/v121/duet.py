"""Shorter 192 kHz confirmation: decrescendo D2, overlapping G4, fixed parameters."""
import argparse,csv
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from poly_trial import geometry,args,D,G,area_fraction,pitch
from impedance_trial import BASE
from experiment import CASES,options
from poly_kernel import run_poly

def run(case,fs,out):
 sr=48000;t=np.arange(round(1.65*fs))/fs;ramp=lambda s,d:.5-.5*np.cos(np.pi*np.clip((t-s)/d,0,1));p=650*ramp(.005,.04)-300*ramp(.65,.25)
 u=np.array([area_fraction(.004*ramp(.08,.008)*(1-ramp(1.48,.012))),area_fraction(.004*ramp(.45,.008)*(1-ramp(1.4,.012)))])
 geoms=[geometry(D,D['founders'][case[0]]),geometry(G,BASE)]
 result=run_poly(p,u,fs,*args(geoms),.02,.005,1.,.04,*options(2,case));mom,x,q,dp,power,tr,inlet,vt=result
 assert all(np.isfinite(v).all() for v in result)
 cb=.02/(1.2*343**2);assert np.max(abs(cb*(tr[0]-np.r_[0.,tr[0,:-1]])*fs-(tr[2]-inlet.sum(axis=0))))<1e-10;assert np.max(abs(tr[3]))<1e-12
 assert vt[:,:,0].min()>=0 and vt[:,:,4].min()>-1e-9 and abs(vt[:,:,5]).max()<1e-12
 y=np.array([D['gain']*resample_poly(np.gradient(mom[j].sum(axis=0))*fs/(4*np.pi*343)+.35*1.2*np.gradient(q[j])*fs/(4*np.pi),1,fs//sr) for j in range(2)]);assert np.max(abs(y.sum(axis=0)))<1
 write(out/f'{case}.wav',sr,y.sum(axis=0).astype('float32'));rows=[]
 for start,stop in [(.22,.42),(.47,.65),(1.1,1.35)]:
  sl=slice(round(start*fs),round(stop*fs));sy=slice(round(start*sr),round(stop*sr))
  for j,n in enumerate([38,67]):
   if j and start<.45:continue
   m0=x[j,0,0,sl];m1=x[j,1,0,sl];sd=m0.std();sd1=m1.std();freq=440*2**((n-69)/12);f0=pitch(m0,fs,geoms[j][5][0,0]) if sd>1e-6 else np.nan;f1=pitch(m1,fs,geoms[j][5][1,0]) if sd1>1e-6 else np.nan;ct=1200*np.log2(f0/freq);rms=20*np.log10(max(y[j,sy].std(),1e-15));peak=float(np.max(abs(x[j,:,:,sl])/geoms[j][0][:,None,None]));gate=bool(abs(ct)<=35 and abs(f1-2*f0)<=3 and rms>-65 and peak<.2)
   hz=np.fft.rfftfreq(65536,1/sr);aa=y[j,sy];z=abs(np.fft.rfft((aa-aa.mean())*np.hanning(len(aa)),65536));hp=np.array([np.max(z[abs(hz-k*f0)<max(4,.003*k*f0)],initial=0) for k in range(1,25)]) if np.isfinite(f0) else np.zeros(24)
   rows.append(dict(case=case,fs=fs,midi=n,start=start,stop=stop,pressure_pa=float(tr[0,sl].mean()),pressure_sd_pa=float(tr[0,sl].std()),rms_dbfs=rms,reed_um=sd*1e6,octave_um=sd1*1e6,cents=ct,octave_error_hz=f1-2*f0,peak_over_length=peak,high_pct=100*np.sum(hp[7:]**2)/max(np.sum(hp**2),1e-30),valve_mean_um=float(vt[j,:,0,sl].mean()*1e6),gate=gate))
 return rows
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--fs',type=int,choices=[96000,192000],default=192000);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--cases',nargs='+',choices=CASES,default=CASES);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True);rows=[]
 for case in a.cases:
  rows+=run(case,a.fs,a.out);print(case,[(round(r['cents'],1),round(r['high_pct'],1),r['gate']) for r in rows[-5:]],flush=True)
  with (a.out/'summary.csv').open('w',newline='') as fp:
   w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
