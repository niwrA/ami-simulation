"""Two physical note chambers, distinct keyboard gestures and common supply.
Frozen D2 C and legacy G4 geometry; prescribed and shared pressure controls.
"""
import argparse,json,csv
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from trial import D,area_fraction,pitch
from geometry_kernel import run_geometry
from legacy_poly_kernel import run_poly
HERE=Path(__file__).parent
G=json.loads((HERE/'g4_parameters.json').read_text())

def geometry(d,g):
 plate,root,tip,end,setting,path,edge,Q,cham,port=g
 L,W,H,P,m,f,rest,shape,drag,threshold=[np.array(d[k]) for k in ['length','width','thickness','shape_modes','mass','frequencies','rest','rest_shape','drag','threshold']]
 return (L,W,H,P,m,f,rest*setting,shape,d['gap_root']*root,d['gap_tip']*tip,d['gap_end']*end,d['split'],d['port']*port,d['chamber']*cham,drag,threshold,np.full((2,3),Q),plate*.001,path*.001,edge)

def args(geoms):
 a=[np.array(i) for i in zip(*geoms)]
 return (*a[:16],np.ones(3,dtype=np.int64),5e-6,.5,a[16],False,*a[17:])

def single_args(geom):
 return (*geom[:16],np.ones(3,dtype=np.int64),5e-6,.5,geom[16],False,*geom[17:])

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fs',type=int,default=96000);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 fs=a.fs;sr=48000;t=np.arange(round(2.2*fs))/fs;ramp=lambda s,d:.5-.5*np.cos(np.pi*np.clip((t-s)/d,0,1))
 p=650*ramp(.005,.04);bass=area_fraction(.004*ramp(.08,.008)*(1-ramp(1.95,.012)));treble=area_fraction(.004*ramp(.65,.008)*(1-ramp(1.35,.012)))
 geoms=[geometry(D,D['founders']['C']),geometry(G,[2.5,1,1,1,1,4,2,100,1,1])]
 # Bitwise check of active single-note branch against archived v114 kernel.
 ns=round(.25*fs)
 for vol in [0.,.005]:
  old=run_geometry(p[:ns],bass[:ns],fs,*single_args(geoms[0]),vol,.005)
  new=run_poly(p[:ns],bass[None,:ns],fs,*args(geoms[:1]),vol,.005)
  for x,y in zip(old[:5],new[:5]):np.testing.assert_array_equal(x,y[0])
  np.testing.assert_array_equal(old[5],new[5]);print('single regression',fs,vol,flush=True)
 rows=[]
 for name,vol,other in [('prescribed',0.,True),('coupled_bass',.005,False),('coupled_both',.005,True)]:
  u=np.array([bass,treble if other else np.zeros_like(t)])
  result=run_poly(p,u,fs,*args(geoms),vol,.005);mom,x,q,dp,power,tr,inlet=result
  assert all(np.isfinite(v).all() for v in result)
  if vol:
   cb=vol/(1.2*343**2);prev=np.r_[0.,tr[0,:-1]];assert np.max(abs(cb*(tr[0]-prev)*fs-(tr[2]-inlet.sum(axis=0))))<1e-10;assert np.max(abs(tr[3]))<1e-12
  y=np.array([D['gain']*resample_poly(np.gradient(mom[j].sum(axis=0))*fs/(4*np.pi*343)+.35*1.2*np.gradient(q[j])*fs/(4*np.pi),1,fs//sr) for j in range(2)])
  assert np.max(abs(y.sum(axis=0)))<1
  write(a.out/f'{name}.wav',sr,y.sum(axis=0).astype('float32'))
  for start in [.35,.85,1.55]:
   sl=slice(round(start*fs),round((start+.25)*fs));sy=slice(round(start*sr),round((start+.25)*sr));row=dict(case=name,fs=fs,start_s=start,pressure_pa=float(tr[0,sl].mean()),pressure_sd_pa=float(tr[0,sl].std()),bellows_energy_residual_J=float(np.max(abs(tr[3]))))
   for j,n in enumerate([38,67]):
    a0=x[j,0,0,sl];std=a0.std();target=440*2**((n-69)/12);row.update({f'flow{j}_l_s':float(inlet[j,sl].mean()*1000),f'dp{j}_pa':float(dp[j,sl].mean()),f'rms{j}_dbfs':float(20*np.log10(max(y[j,sy].std(),1e-15))),f'reed{j}_um':float(std*1e6),f'octave{j}_um':float(x[j,1,0,sl].std()*1e6),f'pitch{j}_cents':float(1200*np.log2(pitch(a0,fs,geoms[j][5][0,0])/target)) if std>1e-6 else None})
   rows.append(row);print(row,flush=True)
  np.savez_compressed(a.out/f'{name}_trace.npz',time=t[::fs//1000],pressure=tr[0,::fs//1000],inlet=inlet[:,::fs//1000],chamber=dp[:,::fs//1000]);del result,mom,x,q,dp,power,tr,inlet
 with (a.out/'summary.csv').open('w',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
