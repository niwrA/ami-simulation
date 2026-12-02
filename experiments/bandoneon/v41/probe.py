from pathlib import Path
import sys,csv
import numpy as np
from numba import njit
from scipy.signal import resample_poly
from scipy.io.wavfile import write
ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT.parent/'v40'))
import scan
c=scan.c
@njit
def fixed(overlap,g): return .004
@njit
def short(overlap,g): return overlap+2*g
@njit
def intermediate(overlap,g): return .001+overlap+2*g
src=(ROOT.parent/'v37/tuned_kernel.py').read_text().replace('shape,tuning):','shape,tuning,inertance_length):').replace('rho*.004/A','rho*inertance_length(overlap,g)/A')
exec(src)
strategies={'fixed':fixed,'local':short,'intermediate':intermediate}
def simulate(n,strategy,fs=96000):
 f=440*2**((n-69)/12); t=np.arange(int(1.05*fs))/fs;u=c.a.valve(t,[(.03,.13),(.36,.86)]);p=np.full_like(t,500.);L,W,H,P,M=c.a.music.uniform(f,.00022)
 mom,x,qo,dp,flows=solve_with_strategy(p,u,fs,f,L,W,H,P,M,120e-6,10e-6,100e-6,np.full(2,.00025),np.zeros(2),np.zeros(2),c.a.no_extra_loss,np.ones(2),np.ones(2),strategies[strategy]);y=resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)+c.b.BALANCE*1.2*np.gradient(qo)*fs/(4*np.pi),1,fs//48000);sl=slice(int(.62*fs),int(.83*fs));return y,[n,strategy,fs,np.std(x[0,sl]),np.std(x[1,sl]),np.sqrt(np.mean(y[29760:39840]**2)),np.sqrt(np.mean(y[1440:7200]**2))]
if __name__=='__main__':
 rows=[]
 for n in [69,81,84,88,92,95]:
  for strategy in strategies:
   y,m=simulate(n,strategy);rows.append(m);print(m,flush=True);np.save(ROOT/f'{n}_{strategy}.npy',y)
 with open(ROOT/'probe.csv','w') as f:w=csv.writer(f);w.writerow(['midi','strategy','fs','lower_sd_m','upper_sd_m','sustain_rms','tap_rms']);w.writerows(rows)
