"""Render a common musical score in bounded-memory physical blocks.
Mechanical diagnostic traces are decimated (unfiltered) to 12 kHz; not acoustic output.
Acoustic raw sources remain at full rate on disk until final whole-note resampling.
"""
import argparse,csv,json,time,tempfile,sys
sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parent.parent/"v125"))
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from poly_trial import geometry,args,D,area_fraction,pitch
from impedance_trial import BASE
from register_kernel import run_block
from musical_score import NOTES,DURATION,events_seconds,controls
HERE=Path(__file__).resolve().parent.parent/"v125"
CASES=['C_tuned','C_mild','C_mild_tuned','C_retune_only','C_robust']

def setup(case):
 geoms=[];nn=len(NOTES);closure=np.zeros(nn,dtype=np.int64);valve=closure.copy();cl=np.full(nn,350.);hz=np.full(nn,80.)
 for j,(h,n) in enumerate(NOTES):
  d=D if (h,n)==('left',38) else json.loads((HERE/'inventory'/f'{h}_{n}.json').read_text())
  # Controlled generalization: apply the same dimensionless founder scaling to every bass chamber.
  g=D['founders'][case[0]] if h=='left' and (case!='C_D2_only' or n==38) else BASE
  geom=geometry(d,g)
  if case in CASES:
   tune=json.loads((HERE/'tuning.json').read_text())[f'{h}_{n}'];geom[5][:,0]*=np.array(tune['scale'])
  if case in ('C_mild_tuned','C_retune_only','C_robust') and h=='left':
   correction=json.loads((Path(__file__).parent/('robust_calibration.json' if case=='C_robust' else 'bass_calibration.json')).read_text())[f'{h}_{n}'];geom[5][:,0]*=np.array(correction['scale'])
  geoms.append(geom)
  if h=='left' and case in ('B_parallel','C_valve'):closure[j]=1
  if h=='left' and case=='C_valve':valve[j]=1;cl[j]=200.
 o=(closure,np.full(nn,.75),np.ones(nn),np.ones(nn,dtype=np.int64),valve,cl,hz,np.full(nn,3.),np.full(nn,.15))
 bass=np.array([h=='left' for h,n in NOTES]); change=bass & (case not in ('C_tuned','C_retune_only'))
 return geoms,(*args(geoms),.02,.005,1.,.04,*o,np.where(change,.65,.75),np.where(change,.85,.75),np.ones(nn),np.where(bass,0.,.5))

def render(case,fs,out,block_seconds=.25,seconds=DURATION,expressive=True):
 sr=48000;ds=fs//12000;nt=round(seconds*fs);nn=len(NOTES);geoms,settings=setup(case)
 # Align blocks to the measurement grid; all eight output arrays stay within block.
 bs=max(ds,round(block_seconds*fs)//ds*ds);nd=(nt+ds-1)//ds;md=np.empty((nn,2,nd));pdiag=np.empty(nd);diag=np.empty((2,nd));peak=np.zeros(nn);inlet_volume=0.;ma=0.;er=0.;ve=0.;vr=0.;max_bytes=0;state=None;prev=0.;tic=time.perf_counter()
 # Disk-backed full-rate source arrays. Output computation uses original radiation model.
 with tempfile.TemporaryDirectory(dir=out) as tmp:
  raw=np.memmap(Path(tmp)/'sources.dat',mode='w+',dtype='float64',shape=(2,nn,nt))
  for lo in range(0,nt,bs):
   hi=min(nt,lo+bs);t=np.arange(lo,hi)/fs;p,u=controls(t,area_fraction,expressive)
   z,state=run_block(p,u,fs,*settings,state);mom,x,q,dp,power,tr,inlet,vt=z
   if not all(np.isfinite(a).all() for a in z):raise RuntimeError('nonfinite block')
   max_bytes=max(max_bytes,sum(a.nbytes for a in z));cb=.02/(1.2*343**2);mass=cb*(tr[0]-np.r_[prev,tr[0,:-1]])*fs-(tr[2]-inlet.sum(axis=0));ma=max(ma,float(abs(mass).max()));prev=tr[0,-1];er=max(er,float(abs(tr[3]).max()));ve=max(ve,float(abs(vt[:,:,5]).max()));vr=min(vr,float(vt[:,:,4].min()));assert vt[:,:,0].min()>=0
   raw[0,:,lo:hi]=mom.sum(axis=1);raw[1,:,lo:hi]=q
   md[:,:,lo//ds:(hi+ds-1)//ds]=x[:,:,0,::ds];pdiag[lo//ds:(hi+ds-1)//ds]=tr[0,::ds];diag[0,lo//ds:(hi+ds-1)//ds]=p[::ds];diag[1,lo//ds:(hi+ds-1)//ds]=inlet.sum(axis=0)[::ds]
   L=np.array([g[0] for g in geoms]);peak=np.maximum(peak,np.max(abs(x)/L[:,:,None,None],axis=(1,2,3)));inlet_volume+=float(inlet.sum()/fs)
   del z,mom,x,q,dp,power,tr,inlet,vt
   if hi==nt or (lo//bs)%8==7:print(case,fs,hi/fs,'s',round(time.perf_counter()-tic,1),'wall',flush=True)
  assert ma<1e-10 and er<1e-12 and ve<1e-12 and vr>-1e-9,(ma,er,ve,vr)
  raw.flush();ys=np.empty((nn,(nt+fs//sr-1)//(fs//sr)))
  components=np.empty((2,nn,ys.shape[1]))
  for j in range(nn):
   jet=np.gradient(raw[0,j])*fs/(4*np.pi*343); flow=.35*1.2*np.gradient(raw[1,j])*fs/(4*np.pi)
   ys[j]=D['gain']*resample_poly(jet+flow,1,fs//sr)
   components[0,j]=D['gain']*resample_poly(jet,1,fs//sr)
   components[1,j]=D['gain']*resample_poly(flow,1,fs//sr)
  np.testing.assert_allclose(components.sum(axis=0),ys,atol=1e-14,rtol=1e-10)
  # v132: omit large redundant source-component archive; waveforms and diagnostics retained.
  del raw
 dry=ys.sum(axis=0);assert np.isfinite(dry).all() and abs(dry).max()<1
 write(out/f'{case}.wav',sr,dry.astype('float32'))
 for h in ('left','right'):write(out/f'{case}_{h}.wav',sr,ys[[j for j,(hh,n) in enumerate(NOTES) if h==hh]].sum(axis=0).astype('float32'))
 np.savez_compressed(out/f'{case}_diag.npz',time=np.arange(nd)/12000,pressure=pdiag,command=diag[0],flow=diag[1],first_modes=md)
 rows=[]
 for h,n,a,b in events_seconds():
  if b>seconds:continue
  j=NOTES.index((h,n));start=max(a+.030,b-.20);stop=b-.010;row=dict(case=case,fs=fs,hand=h,midi=n,on=a,off=b)
  sig=ys[j,round(a*sr):round(b*sr)];rms10=np.sqrt(np.convolve(sig**2,np.ones(480)/480,mode='valid'));row.update(peak10_dbfs=float(20*np.log10(max(rms10.max(),1e-15))))
  if stop-start<.045:rows.append(dict(**row,status='short_not_scored'));continue
  sl=slice(round(start*12000),round(stop*12000));sy=slice(round(start*sr),round(stop*sr));m0,m1=md[j,:,sl];sd,sd1=m0.std(),m1.std();freq=440*2**((n-69)/12);f0=pitch(m0,12000,geoms[j][5][0,0]) if sd>1e-6 else np.nan;f1=pitch(m1,12000,geoms[j][5][1,0]) if sd1>1e-6 else np.nan;ct=1200*np.log2(f0/freq);rms=20*np.log10(max(ys[j,sy].std(),1e-15));gate=bool(abs(ct)<=35 and abs(f1-2*f0)<=3 and rms>-65 and peak[j]<.2)
  aa=ys[j,sy];hz=np.fft.rfftfreq(65536,1/sr);z=abs(np.fft.rfft((aa-aa.mean())*np.hanning(len(aa)),65536));hp=np.array([np.max(z[abs(hz-k*f0)<max(4,.003*k*f0)],initial=0) for k in range(1,25)]) if np.isfinite(f0) else np.zeros(24)
  rows.append(dict(**row,status='scored',rms_dbfs=rms,reed_um=sd*1e6,octave_um=sd1*1e6,cents=ct,octave_cents=1200*np.log2(f1/(2*freq)),interval_cents=1200*np.log2(f1/(2*f0)),octave_error_hz=f1-2*f0,peak_over_length_whole=peak[j],gate=gate,high_pct=100*np.sum(hp[7:]**2)/max(np.sum(hp**2),1e-30),pressure_pa=float(pdiag[sl].mean())))
 summary=dict(case=case,fs=fs,seconds=seconds,notes=nn,events=len(rows),scored=sum(x['status']=='scored' for x in rows),passed=sum(x.get('gate',False) for x in rows),peak=float(abs(dry).max()),rms_dbfs=float(20*np.log10(dry.std())),max_block_array_bytes=max_bytes,estimated_monolithic_bytes=int(max_bytes*nt/bs),retained_diag_bytes=md.nbytes+pdiag.nbytes+diag.nbytes,raw_source_disk_bytes=2*nn*nt*8,inlet_liters=inlet_volume*1000,max_mass_residual=ma,max_bellows_energy_residual=er,max_valve_residual=ve,min_valve_reaction=vr,elapsed_s=time.perf_counter()-tic)
 (out/f'{case}_summary.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
 if rows:
  with (out/f'{case}_notes.csv').open('w',newline='') as fp:w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--fs',type=int,choices=[96000,192000],default=96000);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--case',choices=CASES,required=True);ap.add_argument('--block',type=float,default=.25);ap.add_argument('--seconds',type=float,default=DURATION);ap.add_argument('--flat',action='store_true');a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True);render(a.case,a.fs,a.out,a.block,a.seconds,not a.flat)
