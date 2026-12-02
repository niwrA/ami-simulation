from pathlib import Path
import sys,csv
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT.parent/'v35'))
import run as old
from tuned_kernel import solve_with_strategy
FS=old.FS; SR=old.SR; a=old.a; b=old.b

def simulate(f,p,u,tuning):
 L,W,H,P,M,tip=b.geometry(f,'profile');rest=L*.01;rest[0]*=2
 c,v0,_=a.calibration()
 mom,x,qo,dp,flows=solve_with_strategy(p,u,FS,f,L,W,H,P,M,120e-6,10e-6,100e-6,rest,np.array([c,c]),np.array([2*v0,v0]),a.thresholded_drag,np.array([2.,1.]),np.array(tuning))
 stems=resample_poly(np.gradient(mom,axis=1)*FS/(4*np.pi*343),1,2,axis=1)
 return b.sound(mom,qo),stems,x,flows

def peak(x,f,fs):
 x=x-np.mean(x); w=np.hanning(len(x)); n=2**18; z=abs(np.fft.rfft(x*w,n)); hz=np.fft.rfftfreq(n,1/fs); ids=np.flatnonzero((hz>f*.85)&(hz<f*1.15)); j=ids[np.argmax(z[ids])]; q=np.log(np.maximum(z[j-1:j+2],1e-30)); d=.5*(q[0]-q[2])/(q[0]-2*q[1]+q[2]); return (j+d)*fs/n

def pitch(x,f):return np.array([peak(x[r,int(.9*FS):int(1.4*FS)],f*(r+1),FS) for r in range(2)])

def main():
 t=np.arange(2*FS)/FS;u=a.valve(t,[(.15,.23),(.5,1.5)]);gain=float((ROOT.parent/'v35/gain.txt').read_text()); rows=[]; clips={k:[] for k in ['control','tuned']}; stems={k:[] for k in clips}; tunings=[]
 for f in [73.416,146.832,293.665]:
  target=np.array([f,2*f]); tune=np.ones(2)
  for i in range(4):
   y,s,x,q=simulate(f,np.full_like(t,500),u,tune); measured=pitch(x,f); cents=1200*np.log2(measured/target); print(f,i,tune,cents,flush=True)
   if np.max(abs(cents))<1:break
   tune=np.clip(tune*(target/measured),.9,1.15)
  tunings.append([f,*tune]);
  for p in [500,800]:
   for k,tt in [('control',np.ones(2)),('tuned',tune)]:
    y,s,x,q=simulate(f,np.full_like(t,p),u,tt); measured=pitch(x,f); sl=slice(int(.9*SR),int(1.4*SR)); rows.append([k,f,p,*tt,*measured,* (1200*np.log2(measured/target)),old.rms(y[sl]),old.rms(s[0,sl]),old.rms(s[1,sl])]);clips[k].append(y);stems[k].append(s[0]); print(rows[-1],flush=True)
 for k in clips:
  for suffix,arr in [('pair',clips[k]),('lower',stems[k])]:
   y=np.concatenate(arr)*gain; print(k,suffix,np.max(abs(y)),flush=True); assert np.isfinite(y).all() and np.max(abs(y))<1;write(ROOT/f'{k}_{suffix}.wav',SR,y.astype('float32'))
 for name,header,data in [('pitch_results.csv',['case','target_hz','pa','lower_scale','upper_scale','lower_hz','upper_hz','lower_cents','upper_cents','pair_rms','lower_rms','upper_rms'],rows),('tuning.csv',['target_hz','lower_scale','upper_scale'],tunings)]:
  with open(ROOT/name,'w') as f: w=csv.writer(f);w.writerow(header);w.writerows(data)
if __name__=='__main__':main()
