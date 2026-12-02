from pathlib import Path
import sys,itertools,csv
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT.parent/'v43'))
import geometry as g

def run(n,side,tip,voicing,thickness=.00022,seconds=.36,fs=192000,pressure=500,articulation=False):
 f=440*2**((n-69)/12);L,W,H,P,M=g.c.a.music.uniform(f,thickness)
 gr,gt=(25e-6,40e-6) if side else (35e-6,100e-6)
 ge=75e-6 if tip else 150e-6
 rest=np.clip(.01*L,60e-6,250e-6) if voicing else np.full(2,.00025)
 t=np.arange(int(seconds*fs))/fs;u=g.c.a.valve(t,[(.03,.13),(.36,.86)] if articulation else [(.03,seconds-.01)])
 mom,x,qo,dp,flows=g.solve_with_strategy(np.full_like(t,float(pressure)),u,fs,f,L,W,H,P,M,120e-6,10e-6,gt,rest,np.zeros(2),np.zeros(2),g.c.a.no_extra_loss,np.ones(2),np.ones(2),gr,ge)
 y=resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)+g.c.b.BALANCE*1.2*np.gradient(qo)*fs/(4*np.pi),1,fs//48000)
 a,b=(.62,.83) if articulation else (seconds-.09,seconds-.02)
 sl=slice(int(a*fs),int(b*fs)); ys=y[int(a*48000):int(b*48000)]
 sd=np.std(x[:,sl],axis=1); rms=np.sqrt(np.mean(ys**2)); return y,[n,side,tip,voicing,thickness,pressure,fs,seconds,*sd,rms]
HEADER=['midi','tight_side','tight_tip','scaled_rest','thickness_m','pressure_pa','fs','seconds','lower_sd_m','upper_sd_m','rms']
if __name__=='__main__':
 with open(ROOT/'factorial.csv','w') as file:
  w=csv.writer(file);w.writerow(HEADER)
  for n in [84,88,95]:
   for s,t,v in itertools.product([0,1],repeat=3):
    _,row=run(n,s,t,v);w.writerow(row);file.flush();print(row,flush=True)
