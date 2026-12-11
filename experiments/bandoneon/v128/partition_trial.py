"""Variable inertance sensitivity; retain prescribed pressure and legacy source gain."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from trial import D,area_fraction,pitch
from geometry_kernel import run_geometry as base
from partition_kernel import run_geometry
HERE=Path(__file__).parent
CASES={'base':(0.,0.,1.,.0005),'local25':(1.,1.,.25,.0005),'local50':(1.,1.,.5,.0005),'local75':(1.,1.,.75,.0005),'reciprocal':(1.,1.,1.,.0005)}
def run(name,case,fs,hi,lo,out):
 sr=48000; L,W,H,P,m,f,rest,shape,drag,threshold=[np.array(D[k]) for k in ['length','width','thickness','shape_modes','mass','frequencies','rest','rest_shape','drag','threshold']];t=np.arange(round(2.2*fs))/fs
 ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1));u=area_fraction(.004*ramp(.08,.008)*(1-ramp(1.95,.012)));p=hi*ramp(.005,.04)+(lo-hi)*ramp(.95,.35)
 plate,root,tip,end,setting,path,edge,Q,cham,port=D['founders'][name]
 geom=(fs,L,W,H,P,m,f,rest*setting,shape,D['gap_root']*root,D['gap_tip']*tip,D['gap_end']*end,D['split'],D['port']*port,D['chamber']*cham,drag,threshold,np.ones(3,dtype=np.int64),5e-6,.5,np.full((2,3),Q),False,plate*.001,path*.001,edge,0.,.005)
 z=run_geometry(p,u,*geom,*CASES[case]);mom,x,q,dp,power,tr=z
 if case=='base':
  old=base(p[:fs//4],u[:fs//4],*geom);new=run_geometry(p[:fs//4],u[:fs//4],*geom,0.,0.,1.,.0005)
  for a,b in zip(old,new):np.testing.assert_array_equal(a,b)
 assert all(np.isfinite(a).all() for a in z)
 jet=D['gain']*resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343),1,fs//sr);flow=D['gain']*resample_poly(.35*1.2*np.gradient(q)*fs/(4*np.pi),1,fs//sr);y=jet+flow
 tag=f'{name}_{case}_{hi}_{lo}_{fs}';write(out/f'{tag}.wav',sr,y.astype('float32')); rows=[]
 for start in [.5,1.65]:
  sl=slice(round(start*fs),round((start+.25)*fs));sy=slice(round(start*sr),round((start+.25)*sr));a=y[sy];f0,f1=[pitch(x[r,0,sl],fs,f[r,0]) for r in range(2)];cents=1200*np.log2(f0/(440*2**((38-69)/12)));hz=np.fft.rfftfreq(65536,1/sr);spec=lambda a:abs(np.fft.rfft((a-a.mean())*np.hanning(len(a)),65536))**2;sp=spec(a);j=spec(jet[sy]);h=np.array([np.max(sp[abs(hz-k*f0)<max(4,.003*k*f0)],initial=0) for k in range(1,25)]);peak=float(np.max(abs(x)/L[:,None,None]));rms=20*np.log10(max(a.std(),1e-15));band=(hz>=4000)&(hz<8000);total=(hz>=45)&(hz<10000);amp=x[:,0,sl].std(axis=1)*1e6
  rows.append(dict(founder=name,case=case,fs=fs,hi=hi,lo=lo,start=start,cents=cents,octave_hz=f1-2*f0,octave_cents=1200*np.log2(f1/(2*f0)),lower_um=amp[0],upper_um=amp[1],rms_dbfs=rms,high_pct=100*h[7:].sum()/max(h.sum(),1e-30),band4_8_pct=100*sp[band].sum()/max(sp[total].sum(),1e-30),band4_8_abs_db=10*np.log10(max(sp[band].sum(),1e-30)),jet4_8_abs_db=10*np.log10(max(j[band].sum(),1e-30)),peak_over_length=peak,gate=bool(abs(cents)<=35 and abs(f1-2*f0)<=3 and rms>-65 and peak<.2 and abs(y).max()<1)))
 return rows
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--fs',type=int,default=96000);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--cases',nargs='+',default=list(CASES));ap.add_argument('--founders',nargs='+',default=['B','C']);ap.add_argument('--histories',nargs='+',default=['650:350','800:200']);a=ap.parse_args();a.out.mkdir(exist_ok=True,parents=True);rows=[]
 for name in a.founders:
  for hist in a.histories:
   hi,lo=map(int,hist.split(':'))
   for case in a.cases:
    r=run(name,case,a.fs,hi,lo,a.out);rows+=r;print(name,case,hi,lo,[(round(x['high_pct'],2),round(x['cents'],1),x['gate']) for x in r],flush=True)
    with (a.out/'summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
