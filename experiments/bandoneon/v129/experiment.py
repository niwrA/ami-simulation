"""One-way directional jet source sensitivity; no change to physical forces."""
import argparse,csv
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from trial import D,area_fraction,pitch
from geometry_kernel import run_geometry as base
from direction_kernel import run_geometry

def run(name,fs,hi,lo,out):
 sr=48000; L,W,H,P,m,f,rest,shape,drag,threshold=[np.array(D[k]) for k in ['length','width','thickness','shape_modes','mass','frequencies','rest','rest_shape','drag','threshold']];t=np.arange(round(2.2*fs))/fs
 ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1));u=area_fraction(.004*ramp(.08,.008)*(1-ramp(1.95,.012)));p=hi*ramp(.005,.04)+(lo-hi)*ramp(.95,.35)
 plate,root,tip,end,setting,path,edge,Q,cham,port=D['founders'][name]
 geom=(fs,L,W,H,P,m,f,rest*setting,shape,D['gap_root']*root,D['gap_tip']*tip,D['gap_end']*end,D['split'],D['port']*port,D['chamber']*cham,drag,threshold,np.ones(3,dtype=np.int64),5e-6,.5,np.full((2,3),Q),False,plate*.001,path*.001,edge,0.,.005)
 z=run_geometry(p,u,*geom);mom,x,q,dp,power,tr,normal,lateral=z
 old=base(p[:fs//4],u[:fs//4],*geom)
 for a,b in zip(old,z[:6]):np.testing.assert_array_equal(a,b[...,:fs//4])
 assert all(np.isfinite(a).all() for a in z)
 # Signed components are coherent sums. Physical jet vector magnitude cannot exceed the sum of absolute individual momenta.
 # Flow reversals can cancel the signed scalar, so do not impose a bound against signed momentum.
 conv=lambda a:D['gain']*resample_poly(np.gradient(a)*fs/(4*np.pi*343),1,fs//sr)
 jet0=conv(mom.sum(axis=0));flow=D['gain']*resample_poly(.35*1.2*np.gradient(q)*fs/(4*np.pi),1,fs//sr)
 cases={'scalar':jet0}
 for k in range(3):
  for deg in [0,45,75,90]:
   a=np.deg2rad(deg);cases[f'scale{k}_{deg}']=conv(np.cos(a)*normal[k].sum(axis=0)+np.sin(a)*lateral[k].sum(axis=0))
 rows=[];tag=f'{name}_{hi}_{lo}_{fs}'
 for case,jet in cases.items():
  for weight in [1.,.1,0.]:
   y=jet+weight*flow
   if weight==1:write(out/f'{tag}_{case}.wav',sr,y.astype('float32'))
   for start in [.5,1.65]:
    sl=slice(round(start*fs),round((start+.25)*fs));sy=slice(round(start*sr),round((start+.25)*sr));a=y[sy];f0,f1=[pitch(x[r,0,sl],fs,f[r,0]) for r in range(2)];cents=1200*np.log2(f0/(440*2**((38-69)/12)));hz=np.fft.rfftfreq(65536,1/sr);spec=lambda a:abs(np.fft.rfft((a-a.mean())*np.hanning(len(a)),65536))**2;sp=spec(a);j=spec(jet[sy]);h=np.array([np.max(sp[abs(hz-k*f0)<max(4,.003*k*f0)],initial=0) for k in range(1,25)]);band=(hz>=4000)&(hz<8000);total=(hz>=45)&(hz<10000);mid=(hz>=2000)&(hz<4000)
    rows.append(dict(founder=name,fs=fs,hi=hi,lo=lo,case=case,flow_weight=weight,start=start,cents=cents,octave_hz=f1-2*f0,rms_dbfs=20*np.log10(max(a.std(),1e-15)),high_pct=100*h[7:].sum()/max(h.sum(),1e-30),band2_4_pct=100*sp[mid].sum()/max(sp[total].sum(),1e-30),band4_8_pct=100*sp[band].sum()/max(sp[total].sum(),1e-30),band4_8_abs_db=10*np.log10(max(sp[band].sum(),1e-30)),jet4_8_abs_db=10*np.log10(max(j[band].sum(),1e-30))))
 print(tag,'done',flush=True);return rows
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--fs',type=int,default=96000);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--histories',nargs='+',default=['650:350','800:200']);a=ap.parse_args();a.out.mkdir(exist_ok=True,parents=True);rows=[]
 for name in ['B','C']:
  for hist in a.histories:
   hi,lo=map(int,hist.split(':'));rows+=run(name,a.fs,hi,lo,a.out)
   with (a.out/'summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
