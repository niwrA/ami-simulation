"""Compare warmed kernels on an identical multi-chamber schedule."""
import argparse,json,time,csv
from pathlib import Path
import numpy as np
from poly_trial import geometry,args,D,area_fraction
from impedance_trial import BASE
from phrase import EVENTS
from experiment import options
from reference_kernel import run_poly as reference
from poly_kernel import run_poly as optimized
HERE=Path(__file__).parent

def inputs(fs,case):
 t=np.arange(round(4.05*fs))/fs;ramp=lambda s,d:.5-.5*np.cos(np.pi*np.clip((t-s)/d,0,1));p=550*ramp(.005,.04)+100*ramp(.85,.25)-100*ramp(2.5,.3)
 geoms=[];u=[]
 for (h,n),ev in EVENTS.items():
  d=json.loads((HERE/'inventory'/f'{h}_{n}.json').read_text()) if (h,n)!=('left',38) else D
  geoms.append(geometry(d,D['founders'][case[0]] if (h,n)==('left',38) else BASE));depth=np.zeros_like(t)
  for a,b in ev:depth=np.maximum(depth,.004*ramp(a,.008)*(1-ramp(b,.012)))
  u.append(area_fraction(depth))
 return p,np.array(u),args(geoms),options(len(geoms),case)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fs',type=int,default=96000);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--case',default='C_valve');ap.add_argument('--seconds',type=float,default=4.05);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 p,u,g,o=inputs(a.fs,a.case);n=round(a.seconds*a.fs);p=p[:n].copy();u=u[:,:n].copy()
 # Warm both kernels; compile/setup time excluded.
 for fn in (reference,optimized):fn(p[:128],u[:,:128].copy(),a.fs,*g,.02,.005,1.,.04,*o)
 t=time.perf_counter();old=reference(p,u,a.fs,*g,.02,.005,1.,.04,*o);dt0=time.perf_counter()-t
 t=time.perf_counter();new=optimized(p,u,a.fs,*g,.02,.005,1.,.04,*o);dt1=time.perf_counter()-t
 for x,y in zip(old,new):np.testing.assert_array_equal(x,y)
 result=dict(fs=a.fs,case=a.case,seconds=len(p)/a.fs,reference_s=dt0,optimized_s=dt1,speedup=dt0/dt1,exact=True,returned_bytes=sum(v.nbytes for v in new));(a.out/'benchmark.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
if __name__=='__main__':main()
