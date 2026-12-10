"""Distinguish pressure envelope from fast pressure modulation (C D2)."""
import argparse,csv
from pathlib import Path
import numpy as np
from scipy.signal import butter,sosfiltfilt,resample_poly
from scipy.io.wavfile import write
from trial import D,area_fraction,pitch,run_geometry
from legacy_geometry import run_geometry as legacy

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fs',type=int,default=96000,choices=[96000,192000]);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();fs=args.fs;sr=48000;out=args.out;out.mkdir(parents=True,exist_ok=True)
 L,W,H,P,m,f,rest,shape,drag,threshold=[np.array(D[k]) for k in ['length','width','thickness','shape_modes','mass','frequencies','rest','rest_shape','drag','threshold']];plate,root,tip,end,setting,path,edge,Q,cham,port=D['founders']['C'];geom=(fs,L,W,H,P,m,f,rest*setting,shape,D['gap_root']*root,D['gap_tip']*tip,D['gap_end']*end,D['split'],D['port']*port,D['chamber']*cham,drag,threshold,np.ones(3,dtype=np.int64),5e-6,.5,np.full((2,3),Q),False,plate*.001,path*.001,edge)
 t=np.arange(round(4.5*fs))/fs;ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1));u=area_fraction(.004*ramp(.08,.008)*(1-ramp(4.3,.012)));command=900*ramp(.005,.04)+(257-900)*ramp(.95,.35)
 # Rigid limit: bitwise comparison against exact v113 source recovered by Git blob hash.
 n=round(.25*fs);old=legacy(command[:n],u[:n],*geom);new=run_geometry(command[:n],u[:n],*geom,0.,.005)
 for a,b in zip(old,new[:5]):np.testing.assert_array_equal(a,b)
 print('legacy rigid path bitwise equal',flush=True)
 coupled=run_geometry(command,u,*geom,.005,.005);pb=coupled[5][0];rows=[]
 for name,signal in [('coupled',None),('replay_full',pb),('replay_10Hz',sosfiltfilt(butter(4,10,fs=fs,output='sos'),pb)),('replay_30Hz',sosfiltfilt(butter(4,30,fs=fs,output='sos'),pb))]:
  if signal is None:res=coupled;signal=pb
  else:res=run_geometry(signal,u,*geom,0.,.005)
  mom,x,q,dp,power,tr=res;y=D['gain']*resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)+.35*1.2*np.gradient(q)*fs/(4*np.pi),1,fs//sr);assert np.isfinite(y).all();write(out/f'{name}_{fs}.wav',sr,y.astype('float32'))
  for start in [.65,1.3,1.55,2.,2.5,3.,3.5,4.]:
   stop=start+.25;sl=slice(round(start*fs),round(stop*fs));a=y[round(start*sr):round(stop*sr)];f0=pitch(x[0,0,sl],fs,f[0,0]);f1=pitch(x[1,0,sl],fs,f[1,0]);cents=1200*np.log2(f0/(440*2**((38-69)/12)));rms=20*np.log10(max(a.std(),1e-15));peak=float(np.max(abs(x[:,:,sl])/L[:,None,None]));gate=bool(abs(cents)<=35 and abs(f1-2*f0)<=3 and rms>-65 and peak<.2 and abs(y).max()<1)
   rows.append(dict(case=name,fs=fs,start_s=start,mean_bellows_pa=float(signal[sl].mean()),std_bellows_pa=float(signal[sl].std()),rms_dbfs=rms,cents=cents,octave_mismatch_hz=f1-2*f0,peak_over_length=peak,gate=gate))
  with (out/'replay.csv').open('w',newline='') as file:
   w=csv.DictWriter(file,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
  print(name,rows[-1],flush=True)
if __name__=='__main__':main()
