"""Compare mean-flow compensation versus reservoir acoustic impedance, frozen reeds."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from poly_trial import geometry,args,D,G,area_fraction,pitch
from legacy_poly_kernel import run_poly
BASE=[2.5,1,1,1,1,4,2,100,1,1]
CASES={'rigid':(0,5,0),'legacy':(5,5,0),'comp5':(5,5,1),'comp2':(5,2,1),'comp20':(5,20,1),'comp10L':(10,5,1),'comp20L':(20,5,1),'comp2L':(2.5,5,1),'half':(5,5,.5)}
def render(name,fs,out,exercise=False,founder='C',target=650):
 vol,tau,comp=CASES[name];sr=48000;duration=2.2 if not exercise else 3.8;t=np.arange(round(duration*fs))/fs
 ramp=lambda s,d:.5-.5*np.cos(np.pi*np.clip((t-s)/d,0,1))
 p=target*ramp(.005,.04)
 def key(events):
  depth=np.zeros_like(t)
  for start,end in events:depth=np.maximum(depth,.004*ramp(start,.008)*(1-ramp(end,.012)))
  return area_fraction(depth)
 if exercise:
  events=[[(.08,.73),(.9,1.58),(1.72,2.4),(2.55,3.55)],[(.34,.62),(.72,.86),(1.15,1.5),(1.6,1.72),(1.96,2.1),(2.2,2.4),(2.8,3.45)]]
  p=(500*ramp(.005,.04)+150*ramp(.65,.25)-200*ramp(2.45,.3))
  windows=[(.35,.25),(1.20,.20),(2.80,.25),(3.1,.25)]
 else:events=[[(.08,1.95)],[(.65,1.35)]];windows=[(.35,.25),(.85,.25),(1.55,.25)]
 u=np.array([key(e) for e in events]); geoms=[geometry(D,D['founders'][founder]),geometry(G,BASE)]
 result=run_poly(p,u,fs,*args(geoms),vol*.001,tau*.001,comp,.04);mom,x,q,dp,power,tr,inlet=result
 assert all(np.isfinite(v).all() for v in result)
 if vol:
  cb=vol*.001/(1.2*343**2);prev=np.r_[0.,tr[0,:-1]];assert np.max(abs(cb*(tr[0]-prev)*fs-(tr[2]-inlet.sum(axis=0))))<1e-10;assert np.max(abs(tr[3]))<1e-12
 y=np.array([D['gain']*resample_poly(np.gradient(mom[j].sum(axis=0))*fs/(4*np.pi*343)+.35*1.2*np.gradient(q[j])*fs/(4*np.pi),1,fs//sr) for j in range(2)])
 assert np.max(abs(y.sum(axis=0)))<1
 out.mkdir(parents=True,exist_ok=True);tag=f'{name}_{founder}_{target:g}';write(out/f'{tag}.wav',sr,y.sum(axis=0).astype('float32'))
 rows=[]
 for start,dur in windows:
  sl=slice(round(start*fs),round((start+dur)*fs));sy=slice(round(start*sr),round((start+dur)*sr));row=dict(case=name,founder=founder,target=target,fs=fs,start_s=start,volume_l=vol,tau_ms=tau,comp=comp,pressure_pa=float(tr[0,sl].mean()),pressure_sd_pa=float(tr[0,sl].std()),pressure_target_error=float(np.mean(tr[0,sl]-p[sl])),peak=float(np.max(abs(y.sum(axis=0)))))
  for j,n in enumerate([38,67]):
   a0=x[j,0,0,sl];a1=x[j,1,0,sl];std=a0.std();std1=a1.std();freq=440*2**((n-69)/12);f0=pitch(a0,fs,geoms[j][5][0,0]) if std>1e-6 else np.nan;f1=pitch(a1,fs,geoms[j][5][1,0]) if std1>1e-6 else np.nan;cents=1200*np.log2(f0/freq);rms=20*np.log10(max(y[j,sy].std(),1e-15));peak=float(np.max(abs(x[j,:,:,sl])/geoms[j][0][:,None,None]));row.update({f'flow{j}_l_s':float(inlet[j,sl].mean()*1000),f'dp{j}_pa':float(dp[j,sl].mean()),f'rms{j}_dbfs':float(rms),f'reed{j}_um':float(std*1e6),f'octave{j}_um':float(std1*1e6),f'pitch{j}_cents':float(cents),f'octave{j}_error_hz':float(f1-2*f0),f'gate{j}':bool(abs(cents)<=35 and abs(f1-2*f0)<=3 and rms>-65 and peak<.2)})
  rows.append(row)
 return rows

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fs',type=int,default=96000);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--cases',nargs='+',choices=CASES,default=list(CASES));ap.add_argument('--founder',choices=['B','C'],default='C');ap.add_argument('--target',type=float,default=650);ap.add_argument('--exercise',action='store_true');a=ap.parse_args();rows=[]
 for name in a.cases:
  r=render(name,a.fs,a.out,a.exercise,a.founder,a.target);rows.extend(r);print(name,[(round(v['pressure_pa'],1),round(v['pitch0_cents'],1),v['gate0'],v['gate1']) for v in r],flush=True)
  with (a.out/'summary.csv').open('w',newline='') as fp:
   w=csv.DictWriter(fp,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
