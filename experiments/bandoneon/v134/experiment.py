"""v134: localized emerging-edge loss sensitivity, not a measured discharge law."""
import argparse, csv, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from trial import D,area_fraction,pitch
from edge_kernel import run_geometry
CASES={'base':(.75,.75,1.,0.,1.),'steep':(.55,.95,.25,0.,1.),'edge_wide':(.75,.75,1.,.20,2.),'edge_narrow':(.75,.75,1.,.20,.5),'edge_steep':(.55,.95,.25,.15,1.)}
L,W,H,P,m,f,rest,shape,drag,threshold=[np.array(D[k]) for k in ['length','width','thickness','shape_modes','mass','frequencies','rest','rest_shape','drag','threshold']]
NOM=440*2**((38-69)/12)
def geometry(name,fs):
 plate,root,tip,end,setting,path,edge,Q,cham,port=D['founders'][name]
 return (fs,L,W,H,P,m,f,rest*setting,shape,D['gap_root']*root,D['gap_tip']*tip,D['gap_end']*end,D['split'],D['port']*port,D['chamber']*cham,drag,threshold,np.ones(3,dtype=np.int64),5e-6,.5,np.full((2,3),Q),False,plate*.001,path*.001,edge,0.,.005)
def inputs(fs,hi,lo):
 t=np.arange(round(2.2*fs))/fs; ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1));return hi*ramp(.005,.04)+(lo-hi)*ramp(.95,.35),area_fraction(.004*ramp(.08,.008)*(1-ramp(1.95,.012)))
def spectrum(a,fs=48000,nominal=73.416):
 a=a.astype(float); dur=len(a)/fs;n=2**int(np.ceil(np.log2(len(a)*16)));hz=np.fft.rfftfreq(n,1/fs);z=abs(np.fft.rfft((a-a.mean())*np.hanning(len(a)),n));candidates=np.linspace(nominal*.975,nominal*1.025,401);hs=np.arange(1,9);scores=np.sum(np.log1p(np.interp(candidates[:,None]*hs,hz,z)/max(z.max()*1e-4,1e-30)),axis=1);f0=candidates[scores.argmax()];h=np.arange(1,int(8000/f0)+1);peaks=[];prom=[]
 for c in h*f0:
  w=min(.20*f0,max(1.5/dur,c*.003));pk=z[abs(hz-c)<=w].max(initial=0);flank=z[(abs(hz-c)>=.28*f0)&(abs(hz-c)<=.46*f0)];peaks.append(pk);prom.append(20*np.log10(max(pk,1e-30)/max(np.median(flank),1e-30)))
 peaks=np.array(peaks);db=20*np.log10(np.maximum(peaks,1e-30)/max(peaks.max(),1e-30));return f0,db[:64],np.array(prom)[:64],peaks[:64]

def evaluate(task):
 founder,case,fs,hi,lo,out=task;p,u=inputs(fs,hi,lo);z=run_geometry(p,u,*geometry(founder,fs),*CASES[case]);mom,x,q,dp,power,tr=z;assert all(np.isfinite(a).all() for a in z)
 y=D['gain']*resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)+.35*1.2*np.gradient(q)*fs/(4*np.pi),1,fs//48000);name=f'{founder}_{case}_{hi}_{lo}_{fs}';write(out/(name+'.wav'),48000,y.astype('float32'));rows=[];details=[]
 for start,phase in [(.5,'early'),(1.65,'late')]:
  sl=slice(round(start*fs),round((start+.25)*fs));sy=slice(round(start*48000),round((start+.25)*48000));w=y[sy];af,db,pr,peaks=spectrum(w);f0,f1=[pitch(x[i,0,sl],fs,f[i,0]) for i in range(2)];cents=1200*np.log2(f0/NOM);octave=1200*np.log2(f1/(2*f0));rms=20*np.log10(max(w.std(),1e-15));peak=float(np.max(abs(x)/L[:,None,None]));gate=bool(abs(cents)<=35 and abs(f1-2*f0)<=3 and rms>-65 and peak<.2 and abs(y).max()<1)
  base=dict(founder=founder,case=case,fs=fs,hi=hi,lo=lo,phase=phase)
  rows.append(dict(**base,mechanical_cents=cents,octave_cents=octave,octave_hz=f1-2*f0,acoustic_f0=af,rms_dbfs=rms,peak_over_length=peak,gate=gate,h8_16_db=np.median(db[7:16]),h17_24_db=np.median(db[16:24]),h25_64_db=np.median(db[24:64]),h10_db=db[9],h22_db=db[21],detected_64=np.sum((db>=-40)&(pr>=10)),lower_rms_um=x[0,0,sl].std()*1e6,upper_rms_um=x[1,0,sl].std()*1e6))
  details.extend(dict(**base,harmonic=k,relative_db=d,prominence_db=p,detected=bool(d>=-40 and p>=10)) for k,d,p in zip(range(1,65),db,pr))
 print(name,[(r['phase'],round(r['h17_24_db'],1),r['gate']) for r in rows],flush=True);return rows,details

def main():
 p=argparse.ArgumentParser();p.add_argument('--fs',type=int,default=96000);p.add_argument('--out',type=Path,required=True);p.add_argument('--cases',nargs='+',default=list(CASES));p.add_argument('--histories',nargs='+',default=['650:350','800:200']);p.add_argument('--workers',type=int,default=3);p.add_argument('--founders',nargs='+',default=['B','C']);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
 # Compile before forking; exact regression on two 0.25 s controls.
 from v130.contraction_kernel import run_geometry as old
 for founder in a.founders:
  p,u=inputs(a.fs,650,350);p=p[:a.fs//4];u=u[:a.fs//4]
  for case in ['base','steep']:
   args=CASES[case];new=run_geometry(p,u,*geometry(founder,a.fs),*args);before=old(p,u,*geometry(founder,a.fs),*args[:3]);
   for x,y in zip(new,before):np.testing.assert_array_equal(x,y)
 print('exact control regression passed',flush=True)
 tasks=[(f,c,a.fs,*map(int,h.split(':')),a.out) for f in a.founders for c in a.cases for h in a.histories];rows=[];details=[]
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  for r,d in pool.map(evaluate,tasks):
   rows+=r;details+=d;pd.DataFrame(rows).to_csv(a.out/'summary.csv',index=False);pd.DataFrame(details).to_csv(a.out/'harmonics.csv',index=False)
if __name__=='__main__':main()
