"""Original short six-note exercise: one common supply, six physical chambers."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from poly_trial import geometry,args,D,area_fraction,pitch
from impedance_trial import BASE,CASES
from legacy_poly_kernel import run_poly
HERE=Path(__file__).parent
EVENTS={('left',38):[(.08,.85),(2.65,3.8)],('left',41):[(.90,1.7)],('left',45):[(1.75,2.55),(2.65,3.8)],('right',67):[(.30,.65),(1.2,1.65),(2.2,2.49),(3.10,3.70)],('right',69):[(.68,.82),(1.78,2.15),(2.70,3.07)],('right',65):[(.95,1.17),(2.16,2.19),(2.53,2.67)]}

def render(name,fs,out):
 sr=48000;vol,tau,comp=CASES[name];t=np.arange(round(4.05*fs))/fs;ramp=lambda s,d:.5-.5*np.cos(np.pi*np.clip((t-s)/d,0,1));p=550*ramp(.005,.04)+100*ramp(.85,.25)-100*ramp(2.5,.3)
 geoms=[];u=[]
 for (h,n),ev in EVENTS.items():
  d=json.loads((HERE/'inventory'/f'{h}_{n}.json').read_text()) if (h,n)!=('left',38) else D
  geoms.append(geometry(d,D['founders']['C'] if (h,n)==('left',38) else BASE));depth=np.zeros_like(t)
  for a,b in ev:depth=np.maximum(depth,.004*ramp(a,.008)*(1-ramp(b,.012)))
  u.append(area_fraction(depth))
 mom,x,q,dp,power,tr,inlet=run_poly(p,np.array(u),fs,*args(geoms),vol*.001,tau*.001,comp,.04)
 assert all(np.isfinite(v).all() for v in (mom,x,q,dp,power,tr,inlet))
 if vol:
  cb=vol*.001/(1.2*343**2);assert np.max(abs(cb*(tr[0]-np.r_[0.,tr[0,:-1]])*fs-(tr[2]-inlet.sum(axis=0))))<1e-10;assert np.max(abs(tr[3]))<1e-12
 y=np.array([D['gain']*resample_poly(np.gradient(mom[j].sum(axis=0))*fs/(4*np.pi*343)+.35*1.2*np.gradient(q[j])*fs/(4*np.pi),1,fs//sr) for j in range(len(geoms))]);assert np.max(abs(y.sum(axis=0)))<1
 write(out/f'{name}.wav',sr,y.sum(axis=0).astype('float32'));rows=[]
 for j,((h,n),ev) in enumerate(EVENTS.items()):
  for a,b in ev:
   # Use settled middle/late note windows, separately flag very short notes.
   start=max(a+.05,b-.23);stop=b-.015
   if stop-start<.08:
    rows.append(dict(case=name,fs=fs,hand=h,midi=n,on=a,off=b,status='short_not_scored'));continue
   sl=slice(round(start*fs),round(stop*fs));sy=slice(round(start*sr),round(stop*sr));m0=x[j,0,0,sl];m1=x[j,1,0,sl];sd=m0.std();sd1=m1.std();freq=440*2**((n-69)/12);f0=pitch(m0,fs,geoms[j][5][0,0]) if sd>1e-6 else np.nan;f1=pitch(m1,fs,geoms[j][5][1,0]) if sd1>1e-6 else np.nan;ct=1200*np.log2(f0/freq);rms=20*np.log10(max(y[j,sy].std(),1e-15));peak=float(np.max(abs(x[j,:,:,sl])/geoms[j][0][:,None,None]));gate=bool(abs(ct)<=35 and abs(f1-2*f0)<=3 and rms>-65 and peak<.2)
   rows.append(dict(case=name,fs=fs,hand=h,midi=n,on=a,off=b,status='scored',start=start,stop=stop,pressure_pa=float(tr[0,sl].mean()),pressure_sd_pa=float(tr[0,sl].std()),rms_dbfs=rms,reed_um=sd*1e6,octave_um=sd1*1e6,cents=ct,octave_error_hz=f1-2*f0,peak_over_length=peak,gate=gate))
 np.savez_compressed(out/f'{name}_trace.npz',time=t[::fs//1000],pressure=tr[0,::fs//1000],command=p[::fs//1000],inlet=inlet[:,::fs//1000]);return rows

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fs',type=int,default=96000);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--cases',nargs='+',choices=CASES,default=['rigid','comp20L']);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True);rows=[]
 for name in a.cases:
  r=render(name,a.fs,a.out);rows+=r;print(name,sum(x.get('gate',False) for x in r),sum(x['status']=='scored' for x in r),flush=True)
  with (a.out/'summary.csv').open('w',newline='') as fp:
   w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
