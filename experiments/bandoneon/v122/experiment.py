"""Mixed per-note aperture and valve closures; fixed v120 phrase, no tuning."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from poly_trial import geometry,args,D,area_fraction,pitch
from impedance_trial import BASE
from phrase import EVENTS
from poly_kernel import run_poly
HERE=Path(__file__).parent
CASES=['C_base','C_parallel','C_valve','B_base','B_parallel','B_valve']

def options(nn,case):
 c=np.zeros(nn,dtype=np.int64);v=c.copy();cl=np.full(nn,350.);hz=np.full(nn,80.)
 if not case.endswith('base'):c[0]=1
 if case.endswith('valve'):
  v[0]=1
  if case[0]=='C':cl[0]=200.
  else:hz[0]=40.
 return c,np.full(nn,.75),np.ones(nn),np.ones(nn,dtype=np.int64),v,cl,hz,np.full(nn,3.),np.full(nn,.15)

def render(case,fs,out,vol=.02):
 sr=48000;t=np.arange(round(4.05*fs))/fs;ramp=lambda s,d:.5-.5*np.cos(np.pi*np.clip((t-s)/d,0,1));p=550*ramp(.005,.04)+100*ramp(.85,.25)-100*ramp(2.5,.3)
 geoms=[];u=[]
 for (h,n),ev in EVENTS.items():
  d=json.loads((HERE/'inventory'/f'{h}_{n}.json').read_text()) if (h,n)!=('left',38) else D
  geoms.append(geometry(d,D['founders'][case[0]] if (h,n)==('left',38) else BASE));depth=np.zeros_like(t)
  for a,b in ev:depth=np.maximum(depth,.004*ramp(a,.008)*(1-ramp(b,.012)))
  u.append(area_fraction(depth))
 mom,x,q,dp,power,tr,inlet,vt=run_poly(p,np.array(u),fs,*args(geoms),vol,.005,1.,.04,*options(len(geoms),case))
 assert all(np.isfinite(v).all() for v in (mom,x,q,dp,power,tr,inlet,vt))
 if vol:
  cb=vol/(1.2*343**2);assert np.max(abs(cb*(tr[0]-np.r_[0.,tr[0,:-1]])*fs-(tr[2]-inlet.sum(axis=0))))<1e-10;assert np.max(abs(tr[3]))<1e-12
 assert vt[:,:,0].min()>=0 and vt[:,:,4].min()>-1e-9 and abs(vt[:,:,5]).max()<1e-12
 y=np.array([D['gain']*resample_poly(np.gradient(mom[j].sum(axis=0))*fs/(4*np.pi*343)+.35*1.2*np.gradient(q[j])*fs/(4*np.pi),1,fs//sr) for j in range(len(geoms))]);assert np.max(abs(y.sum(axis=0)))<1
 write(out/f'{case}.wav',sr,y.sum(axis=0).astype('float32'));rows=[]
 for j,((h,n),ev) in enumerate(EVENTS.items()):
  for a,b in ev:
   start=max(a+.05,b-.23);stop=b-.015
   base=dict(case=case,fs=fs,hand=h,midi=n,on=a,off=b)
   sy0=slice(round(a*sr),round((b+.05)*sr)); sig=y[j,sy0]; rms10=np.sqrt(np.convolve(sig**2,np.ones(480)/480,mode='valid'));idx=np.flatnonzero(rms10>10**(-60/20)); base.update(short_peak_rms_dbfs=20*np.log10(max(rms10.max(),1e-15)),first_threshold_ms=float(idx[0]/sr*1000+5) if len(idx) else None)
   if stop-start<.08:
    rows.append(dict(**base,status='short_not_scored'));continue
   sl=slice(round(start*fs),round(stop*fs));sy=slice(round(start*sr),round(stop*sr));m0=x[j,0,0,sl];m1=x[j,1,0,sl];sd=m0.std();sd1=m1.std();freq=440*2**((n-69)/12);f0=pitch(m0,fs,geoms[j][5][0,0]) if sd>1e-6 else np.nan;f1=pitch(m1,fs,geoms[j][5][1,0]) if sd1>1e-6 else np.nan;ct=1200*np.log2(f0/freq);rms=20*np.log10(max(y[j,sy].std(),1e-15));peak=float(np.max(abs(x[j,:,:,sl])/geoms[j][0][:,None,None]));gate=bool(abs(ct)<=35 and abs(f1-2*f0)<=3 and rms>-65 and peak<.2)
   hz=np.fft.rfftfreq(65536,1/sr);aa=y[j,sy];z=abs(np.fft.rfft((aa-aa.mean())*np.hanning(len(aa)),65536));hp=np.array([np.max(z[abs(hz-k*f0)<max(4,.003*k*f0)],initial=0) for k in range(1,25)]) if np.isfinite(f0) else np.zeros(24)
   rows.append(dict(**base,status='scored',start=start,stop=stop,pressure_pa=float(tr[0,sl].mean()),pressure_sd_pa=float(tr[0,sl].std()),rms_dbfs=rms,reed_um=sd*1e6,octave_um=sd1*1e6,cents=ct,octave_error_hz=f1-2*f0,peak_over_length=peak,high_pct=100*np.sum(hp[7:]**2)/max(np.sum(hp**2),1e-30),valve_mean_um=float(vt[j,:,0,sl].mean()*1e6),gate=gate))
 return rows

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fs',type=int,choices=[96000,192000],default=96000);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--cases',nargs='+',choices=CASES,default=CASES);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True);rows=[]
 for name in a.cases:
  r=render(name,a.fs,a.out);rows+=r;print(name,sum(x.get('gate',False) for x in r),sum(x['status']=='scored' for x in r),[(round(x['cents'],1),round(x['high_pct'],1)) for x in r if x['midi']==38],flush=True)
  with (a.out/'summary.csv').open('w',newline='') as fp:
   w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
