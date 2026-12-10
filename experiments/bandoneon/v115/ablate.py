"""Ablate prescribed full-rate pressure traces; frozen v114 C D2 model."""
import argparse,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.signal import butter,sosfiltfilt,resample_poly
from scipy.io.wavfile import write
from trial import D,area_fraction,pitch,run_geometry

def low(p,f,fs):return sosfiltfilt(butter(4,f,fs=fs,output='sos'),p)
def metrics(res,signal,fs,L,f):
 mom,x,q,dp,power,tr=res;assert all(np.isfinite(a).all() for a in res)
 y=D['gain']*resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)+.35*1.2*np.gradient(q)*fs/(4*np.pi),1,fs//48000)
 rows=[]
 for start in [.15,.40,.65,1.05,1.30,1.55,2.,2.5,3.,3.5,4.]:
  dur=.2;sl=slice(round(start*fs),round((start+dur)*fs));a=y[round(start*48000):round((start+dur)*48000)];f0=pitch(x[0,0,sl],fs,f[0,0]);f1=pitch(x[1,0,sl],fs,f[1,0]);cents=1200*np.log2(f0/(440*2**((38-69)/12)));rms=20*np.log10(max(a.std(),1e-15));peak=float(np.max(abs(x[:,:,sl])/L[:,None,None]));gate=bool(abs(cents)<=35 and abs(f1-2*f0)<=3 and rms>-65 and peak<.2 and abs(y).max()<1)
  hz=np.fft.rfftfreq(65536,1/48000);z=abs(np.fft.rfft((a-a.mean())*np.hanning(len(a)),65536));h=np.array([np.max(z[abs(hz-k*f0)<max(4,.003*k*f0)],initial=1e-30) for k in range(1,25)])
  rows.append(dict(start_s=start,rms_dbfs=rms,cents=cents,octave_mismatch_hz=f1-2*f0,peak_over_length=peak,high_pct=100*np.sum(h[7:]**2)/max(np.sum(h*h),1e-30),pressure_mean=float(signal[sl].mean()),pressure_std=float(signal[sl].std()),gate=gate))
 # Oscillatory mechanical energy proxy: subtract static displacement; finite-difference velocity.
  for reed in range(2):
   for mode in range(3):
    zmode=x[reed,mode,sl];v=np.diff(zmode)*fs;zmode=zmode-zmode.mean()
    prefix=f'r{reed}_m{mode}'
    rows[-1][prefix+'_rms_um']=float(zmode.std()*1e6)
    rows[-1][prefix+'_osc_energy_uj']=float(.5*D['mass'][reed][mode]*(np.mean(v*v)+(2*np.pi*f[reed,mode])**2*np.mean(zmode*zmode))*1e6)
 return rows,y

def task(item):
 name,kind,value=item;fs,t,u,geom,L,f,pb,base,out=G
 ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1));r=pb-base
 if kind=='full':p=pb
 elif kind=='low':p=low(pb,value,fs)
 elif kind=='scale':p=base+value*r
 elif kind=='only':a,b=value;p=base+r*ramp(a,.02)*(1-ramp(b,.02))
 elif kind=='omit':a,b=value;p=pb-r*ramp(a,.02)*(1-ramp(b,.02))
 elif kind=='band':a,b=value;p=base+low(pb,b,fs)-low(pb,a,fs)
 elif kind=='high':p=base+pb-low(pb,value,fs)
 elif kind=='late_constant':p=pb*(1-ramp(1.35,.02))+value*ramp(1.35,.02)
 elif kind=='direct':p=value*ramp(.005,.04)
 elif kind=='late_shift':p=pb+(np.roll(r,round(value*fs))-r)*ramp(1.35,.02)*(1-ramp(4.29,.02))
 elif kind=='closed':
  volume,tau=value
  cmd=900*ramp(.005,.04)+(257-900)*ramp(.95,.35)
  res=run_geometry(cmd,u,*geom,volume,tau);p=res[5][0]
  rows,y=metrics(res,p,fs,L,f)
  write(out/(name+'.wav'),48000,y.astype('float32'))
  for row in rows:row.update(case=name,kind=kind,value=str(value),fs=fs)
  return rows
 else:raise ValueError(kind)
 res=run_geometry(p,u,*geom,0.,.005);rows,y=metrics(res,p,fs,L,f)
 write(out/(name+'.wav'),48000,y.astype('float32'))
 for row in rows:row.update(case=name,kind=kind,value=str(value),fs=fs)
 return rows

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fs',type=int,default=96000);ap.add_argument('--founder',default='C');ap.add_argument('--out',type=Path,required=True);ap.add_argument('--suite',choices=['time','freq','confirm','robust','freqconfirm','modal'],default='time');a=ap.parse_args();fs=a.fs;out=a.out;out.mkdir(parents=True,exist_ok=True)
 L,W,H,P,m,f,rest,shape,drag,threshold=[np.array(D[k]) for k in ['length','width','thickness','shape_modes','mass','frequencies','rest','rest_shape','drag','threshold']];plate,root,tip,end,setting,path,edge,Q,cham,port=D['founders'][a.founder];geom=(fs,L,W,H,P,m,f,rest*setting,shape,D['gap_root']*root,D['gap_tip']*tip,D['gap_end']*end,D['split'],D['port']*port,D['chamber']*cham,drag,threshold,np.ones(3,dtype=np.int64),5e-6,.5,np.full((2,3),Q),False,plate*.001,path*.001,edge)
 t=np.arange(round(4.5*fs))/fs;ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1));u=area_fraction(.004*ramp(.08,.008)*(1-ramp(4.3,.012)));cmd=900*ramp(.005,.04)+(257-900)*ramp(.95,.35)
 res=run_geometry(cmd,u,*geom,.005,.005);pb=res[5][0].copy();base=low(pb,30,fs);rows,y=metrics(res,pb,fs,L,f);del res
 write(out/'coupled.wav',48000,y.astype('float32'))
 for row in rows:row.update(case='coupled',kind='coupled',value='',fs=fs)
 np.savez_compressed(out/'pressure_full.npz',p=pb,base=base,fs=fs)
 global G;G=(fs,t,u,geom,L,f,pb,base,out)
 tasks=[('full','full',0),('low30','low',30)]
 if a.suite=='time':
  for n,bounds in [('attack',(0,.30)),('plateau',(.30,.93)),('ramp',(.93,1.35)),('late',(1.35,4.5)),('pre_ramp',(0,.93)),('ramp_late',(.93,4.5))]:tasks.extend([(n+'_only','only',bounds),(n+'_omit','omit',bounds)])
 elif a.suite=='freq':
  tasks += [(f'low{v}','low',v) for v in [60,100,150,300,600,1200]]+[(f'scale{v}','scale',v) for v in [.125,.25,.5,.75,1.5]]+[(f'band{a}_{b}','band',(a,b)) for a,b in [(30,100),(100,200),(200,400),(400,800),(800,1600)]]
 elif a.suite=='robust':
  tasks += [(f'late_constant{v}','late_constant',v) for v in [199.55,200.,201.]]+[(f'direct{v}','direct',v) for v in [199.55,200.]]+[(f'late_shift{v}','late_shift',v) for v in [.0005,.001,.003,.006]]+[(f'closed{v}L','closed',(v*.001,v*.001)) for v in [2.5,4.,4.5,5.5,6.,10.]]
 elif a.suite=='modal':
  tasks += [('late_constant199.55','late_constant',199.55),('direct199.55','direct',199.55),('closed2.5L','closed',(.0025,.0025)),('closed10.0L','closed',(.01,.01))]
 elif a.suite=='freqconfirm':
  tasks += [(f'low{v}','low',v) for v in [150,300,600]]+[(f'closed{v}L','closed',(v*.001,v*.001)) for v in [2.5,4.5,5.5,10.]]+[(f'late_constant{v}','late_constant',v) for v in [199.55,200.]]
 else:tasks += [('ramp_only','only',(.93,1.35)),('ramp_omit','omit',(.93,1.35)),('attack_only','only',(0,.30)),('attack_omit','omit',(0,.30)),('late_only','only',(1.35,4.5)),('late_omit','omit',(1.35,4.5))]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for rr in pool.map(task,tasks):
   rows.extend(rr);print(rr[-1]['case'],round(rr[-1]['rms_dbfs'],3),round(rr[-1]['cents'],2),rr[-1]['gate'],flush=True)
   with (out/'metrics.csv').open('w',newline='') as file:w=csv.DictWriter(file,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
