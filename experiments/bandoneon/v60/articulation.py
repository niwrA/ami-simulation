"""Independent pressure and valve controls; no imposed audio envelope."""
import os,sys,csv
from pathlib import Path
import numpy as np
from scipy.io.wavfile import write
from scipy.ndimage import uniform_filter1d
OUT=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('BANDONEON_LEGACY','/mnt/data/v59/repo/experiments/bandoneon'))
sys.path.insert(0,str(ROOT/'v58'));os.environ['BANDONEON_LEGACY']=str(ROOT)
import benchmark as b

def valve(t,s,e,a,r=.005):return .5*(1-np.cos(np.pi*np.clip((t-s)/a,0,1)))*.5*(1+np.cos(np.pi*np.clip((t-e)/r,0,1)))
def save(name,y):
 assert np.isfinite(y).all();write(OUT/(name+'.wav'),b.SR,(b.GAIN*y).astype('float32'))
def csvsave(name,rows):
 with (OUT/name).open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def fade():
 rows=[];clips=[];t=b.tvec(3.2);s=.2;e=2.85
 for ramp in [False,True]:
  for a in [.001,.2]:
   p=np.interp(t,[0,s,s+1.6,e,3.15],[0,0,500,500,0]) if ramp else np.full_like(t,500.)
   y,x,dp=b.sim('right',67,p,valve(t,s,e,a));name=f'g4_{"ramp" if ramp else "constant"}_{a*1000:.0f}ms';save(name,y);clips.append(y)
   fs=b.SR;w=round(.025*fs);env=np.sqrt(np.maximum(0,uniform_filter1d(y*y,w,origin=(w-1)//2,mode='nearest')));late=b.rms(y[round(2.2*fs):round(2.7*fs)])
   def crossing(frac):
    inds=np.flatnonzero((np.arange(len(y))/fs>=s)&(env>=frac*late));return float(1000*(inds[0]/fs-s)) if len(inds) else None
   row=dict(case=name,opening_ms=a*1000,pressure_ramp_ms=1600 if ramp else 0,late_rms=late,first_100ms_rms=b.rms(y[round(s*fs):round((s+.1)*fs)]),first_500ms_rms=b.rms(y[round(s*fs):round((s+.5)*fs)]),cross10_ms=crossing(.1),cross90_ms=crossing(.9));rows.append(row);csvsave('fade.csv',rows);print(row,flush=True)
 save('fade_comparison',np.concatenate([np.pad(y,(0,b.SR//2)) for y in clips]))
def taps():
 rows=[]
 for hand,n in [('left',60),('right',67)]:
  clips=[]
  for a in [.001,.020]:
   t=b.tvec(2.2);p=np.interp(t,[0,.15,1.9,2.15],[0,800,800,0]);events=[(.3,.010),(.65,.020),(1,.040),(1.4,.080)];u=np.zeros_like(t)
   for s,d in events:u=np.maximum(u,valve(t,s,s+d,a,.001))
   y,x,dp=b.sim(hand,n,p,u);name=f'{hand}_{n}_taps_{a*1000:.0f}ms';save(name,y);clips.append(y)
   for s,d in events:
    sl=slice(round(s*b.SR),round((s+d+.001)*b.SR));tail=slice(round((s+d+.001)*b.SR),round((s+d+.081)*b.SR));sx=slice(round(s*b.FS),round((s+d+.001)*b.FS));rows.append(dict(case=name,opening_ms=a*1000,tap_ms=d*1000,peak_valve=float(u[sx].max()),rms_during=b.rms(y[sl]),peak_during=float(max(abs(y[sl]))),tail_rms=b.rms(y[tail]),reed_sd_mm=float(x[0,sx].std()*1000)))
   csvsave('taps.csv',rows);print(name,rows[-1],flush=True)
  save(f'{hand}_{n}_taps_comparison',np.concatenate([np.pad(y,(0,b.SR//2)) for y in clips]))
if __name__=='__main__':
 if len(sys.argv)==1 or sys.argv[1]=='fade':fade()
 if len(sys.argv)==1 or sys.argv[1]=='taps':taps()
