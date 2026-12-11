"""Combined contraction and one-way directional observation; private development reference."""
import argparse, csv, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from trial import D,area_fraction,pitch
from combined_kernel import run_geometry
from contraction_kernel import run_geometry as contraction
from direction_kernel import run_geometry as direction
from reference_features import d2_features
CASES={'base':(.75,.75,1.),'open_rise':(.55,.95,1.),'steep_rise':(.55,.95,.25)}
L,W,H,P,m,f,rest,shape,drag,threshold=[np.array(D[k]) for k in ['length','width','thickness','shape_modes','mass','frequencies','rest','rest_shape','drag','threshold']]
def geometry(name,fs):
 plate,root,tip,end,setting,path,edge,Q,cham,port=D['founders'][name]
 return (fs,L,W,H,P,m,f,rest*setting,shape,D['gap_root']*root,D['gap_tip']*tip,D['gap_end']*end,D['split'],D['port']*port,D['chamber']*cham,drag,threshold,np.ones(3,dtype=np.int64),5e-6,.5,np.full((2,3),Q),False,plate*.001,path*.001,edge,0.,.005)
def inputs(fs,hi,lo):
 t=np.arange(round(2.2*fs))/fs; ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1));return hi*ramp(.005,.04)+(lo-hi)*ramp(.95,.35),area_fraction(.004*ramp(.08,.008)*(1-ramp(1.95,.012)))
def regression(fs):
 p,u=inputs(fs,650,350); p=p[:fs//4];u=u[:fs//4]
 for name in ['B','C']:
  g=geometry(name,fs)
  for case,pars in CASES.items():
   z=run_geometry(p,u,*g,*pars);old=contraction(p,u,*g,*pars)
   for a,b in zip(z[:6],old):np.testing.assert_array_equal(a,b)
   if case=='base':
    for a,b in zip(z,direction(p,u,*g)):np.testing.assert_array_equal(a,b)
 print('regression passed',fs,flush=True)
def evaluate(task):
 name,case,fs,hi,lo,out=task
 from score_reference import score
 p,u=inputs(fs,hi,lo); z=run_geometry(p,u,*geometry(name,fs),*CASES[case]);mom,x,q,dp,power,tr,normal,lateral=z
 assert all(np.isfinite(a).all() for a in z)
 conv=lambda a:D['gain']*resample_poly(np.gradient(a)*fs/(4*np.pi*343),1,fs//48000)
 flow=D['gain']*resample_poly(.35*1.2*np.gradient(q)*fs/(4*np.pi),1,fs//48000)
 src={'scalar':mom.sum(axis=0),'normal_05':normal[0].sum(axis=0),'normal_125':normal[1].sum(axis=0)}
 rows=[]; details=[]
 for mode,a in src.items():
  jet=conv(a);y=jet+flow; tag=f'{name}_{case}_{hi}_{lo}_{fs}_{mode}'; write(out/(tag+'.wav'),48000,y.astype('float32')); feats=[]
  for start in [.5,1.65]:
   sl=slice(round(start*fs),round((start+.25)*fs));sy=slice(round(start*48000),round((start+.25)*48000));w=y[sy];r=d2_features(w,48000);f0,f1=[pitch(x[i,0,sl],fs,f[i,0]) for i in range(2)];cents=1200*np.log2(f0/(440*2**((38-69)/12)));amp=x[:,0,sl].std(axis=1)*1e6; peak=float(np.max(abs(x)/L[:,None,None]));hz=np.fft.rfftfreq(65536,1/48000);sp=abs(np.fft.rfft((w-w.mean())*np.hanning(len(w)),65536))**2;band=(hz>=4000)&(hz<8000)
   r.update(acoustic_cents=1200*np.log2(r['f0_hz']/(440*2**((38-69)/12))),peak_over_length=peak,audio_peak=float(abs(y).max()),lower_rms_um=float(amp[0]),upper_rms_um=float(amp[1]),mechanical_cents=cents,octave_hz=f1-2*f0,octave_cents=1200*np.log2(f1/(2*f0)),band4_8_abs_db=10*np.log10(max(sp[band].sum(),1e-30)),gate=bool(abs(cents)<=35 and abs(f1-2*f0)<=3 and r['rms_dbfs']>-65 and peak<.2 and abs(y).max()<1));feats.append(r)
   details.append(dict(founder=name,case=case,fs=fs,hi=hi,lo=lo,direction=mode,start=start,**r))
  result=score(feats); rows.append(dict(founder=name,case=case,fs=fs,hi=hi,lo=lo,direction=mode,**{k:v for k,v in result.items() if k!='response'},both_gate=all(r['gate'] for r in feats),early_high=feats[0]['high_harmonic_peak_share_pct'],late_high=feats[1]['high_harmonic_peak_share_pct'],late_band4_8=feats[1]['band4_8_abs_db'],late_cents=feats[1]['mechanical_cents'],late_octave_cents=feats[1]['octave_cents']))
 print(name,case,fs,hi,lo,[(r['direction'],round(r['loss'],2),round(r['late_high'],1),r['both_gate']) for r in rows],flush=True);return rows,details
def main():
 a=argparse.ArgumentParser();a.add_argument('--fs',type=int,default=96000);a.add_argument('--out',type=Path,required=True);a.add_argument('--reference',type=Path,required=True);a.add_argument('--histories',nargs='+',default=['650:350','800:200']);a.add_argument('--founders',nargs='+',default=['B','C']);a.add_argument('--cases',nargs='+',default=list(CASES));a.add_argument('--workers',type=int,default=3);args=a.parse_args();os.environ['D2_REFERENCE_CSV']=str(args.reference.resolve());args.out.mkdir(parents=True,exist_ok=True);regression(args.fs);tasks=[(n,c,args.fs,*map(int,h.split(':')),args.out) for n in args.founders for c in args.cases for h in args.histories];rows=[];details=[]
 with ProcessPoolExecutor(max_workers=args.workers) as pool:
  for r,d in pool.map(evaluate,tasks):
   rows+=r;details+=d
   for fn,arr in [('v130_summary.csv',rows),('v130_windows.csv',details)]:
    with (args.out/fn).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=arr[0]);w.writeheader();w.writerows(arr)
if __name__=='__main__':main()
