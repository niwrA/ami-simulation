"""Cold vs pre-excited note tests with identical target holds, unchanged C_reference."""
import os,sys,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.io.wavfile import write
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'v69'));os.environ.setdefault('V69_OUT','.')
from loading_experiment import sim,GAIN,ga
FS=192000; SR=48000; DUR=3.0

def run(case):
 n,p,hot=case;t=np.arange(round(DUR*FS))/FS
 pressure=np.interp(t,[0,.06,.75,1.05,2.7,2.85,3],[0,800 if hot else p,800 if hot else p,p,p,0,0]);ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1));depth=.004*ramp(.12,.012)*(1-ramp(2.7,.018))
 y,x,dp,power,f=sim('right',n,pressure,ga.area_fraction(depth,ga.Keyboard()),FS,'C_reference')
 row=dict(midi=n,target_Pa=p,pre_excited=hot)
 for name,a,b in [('initial',.5,.7),('early',1.2,1.5),('late',2.3,2.65)]:
  yy=y[round(a*SR):round(b*SR)];xx=x[:,:,round(a*FS):round(b*FS)];row[name+'_dBFS']=float(20*np.log10(max(np.std(yy)*GAIN,1e-30)));row[name+'_B1_um']=float(np.std(xx[0,0])*1e6);row[name+'_octave_B1_um']=float(np.std(xx[1,0])*1e6);row[name+'_local_Pa']=float(np.mean(dp[round(a*FS):round(b*FS)]))
 a=np.array([np.std(x[0,0,round(s*FS):round((s+.1)*FS)]) for s in np.arange(1.2,2.6,.1)])
 row['late_growth_per_s']=float(np.polyfit(np.arange(len(a))*.1,np.log(np.maximum(a,1e-25)),1)[0]);print(row,flush=True)
 return row,(y*GAIN).astype(np.float32)

def main():
 out=Path(os.environ['V82_OUT']);out.mkdir(exist_ok=True,parents=True)
 cases=[(n,p,h) for n in (74,84) for p in (200,350,500) for h in (False,True)]
 rows=[]; clips=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for r,y in pool.map(run,cases):
   rows.append(r);clips.append(y);write(out/f"activation_{r['midi']}_{r['target_Pa']}_{int(r['pre_excited'])}.wav",SR,y)
   with (out/'activation.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 write(out/'activation_comparison.wav',SR,np.concatenate([np.r_[y,np.zeros(SR//4,dtype=np.float32)] for y in clips]))
if __name__=='__main__':main()
