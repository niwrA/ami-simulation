"""Diagnostic source separation; no change to reed dynamics or digital EQ."""
from pathlib import Path
import sys,csv
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT.parent/'v37'))
import calibrate as c
FS,SR=c.FS,c.SR

def sources(f,p,u,tune):
 L,W,H,P,M,tip=c.b.geometry(f,'profile');rest=L*.01;rest[0]*=2
 k,v0,_=c.a.calibration()
 mom,x,qo,dp,flows=c.solve_with_strategy(p,u,FS,f,L,W,H,P,M,120e-6,10e-6,100e-6,rest,np.array([k,k]),np.array([2*v0,v0]),c.a.thresholded_drag,np.array([2.,1.]),np.array(tune))
 d=resample_poly(np.gradient(mom.sum(axis=0))*FS/(4*np.pi*343),1,2)
 m=resample_poly(1.2*np.gradient(qo)*FS/(4*np.pi),1,2)
 return d,m,qo,flows,x

def rms(x):return np.sqrt(np.mean(x*x))
def harmonic(y,f):
 t=np.arange(len(y))/SR;w=np.hanning(len(y));return np.array([abs(np.sum(w*y*np.exp(-2j*np.pi*f*n*t)))*2/sum(w) for n in range(1,7)])

def main():
 t=np.arange(2*FS)/FS;u=c.a.valve(t,[(.15,.23),(.5,1.5)]);s=slice(int(.9*SR),int(1.4*SR));sx=slice(int(.9*FS),int(1.4*FS));cases={'legacy':c.b.BALANCE,'outlet_035':.35,'outlet_100':1.};clips={k:[] for k in cases};rows=[]
 for f,lo,hi in np.loadtxt(ROOT.parent/'v37/tuning.csv',delimiter=',',skiprows=1):
  for pa in [500,800]:
   d,m,q,flows,x=sources(f,np.full_like(t,pa),u,[lo,hi]);freq=c.pitch(x,f)[0];base=rms((d+cases['legacy']*m)[s]);
   for name,g in cases.items():
    y=d+g*m;clips[name].append(y);h=harmonic(y[s],freq);rows.append([f,pa,name,g,freq,rms(d[s]),rms(m[s]),np.corrcoef(d[s],m[s])[0,1],np.std(q[sx])*1000,* (np.std(flows[:,sx],axis=1)*1000),rms(y[s]),20*np.log10(rms(y[s])/base),* (20*np.log10(np.maximum(h,1e-20)/max(h[0],1e-20)))])
   print(f,pa,rows[-1],flush=True)
 gain=float((ROOT.parent/'v35/gain.txt').read_text());peak=max(np.max(abs(np.concatenate(v))) for v in clips.values());gain=min(gain,.95/peak);print('gain',gain,'peak',peak,flush=True)
 for name,ys in clips.items():write(ROOT/f'{name}.wav',SR,(gain*np.concatenate(ys)).astype('float32'))
 with open(ROOT/'metrics.csv','w') as f:w=csv.writer(f);w.writerow(['hz','pa','strategy','outlet_coefficient','playing_hz','dipole_rms','unscaled_monopole_rms','correlation','outlet_ac_Ls','lower_slot_ac_Ls','upper_slot_ac_Ls','combined_rms','delta_db',*[f'h{i}_db' for i in range(1,7)]]);w.writerows(rows)
 (ROOT/'gain.txt').write_text(str(gain))
if __name__=='__main__':main()
