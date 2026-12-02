from pathlib import Path
import sys,os,csv,json
from dataclasses import asdict
import numpy as np
from scipy.io.wavfile import write
from scipy.ndimage import uniform_filter1d
from mechanism import Keyboard,area_fraction,force_motion
OUT=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('BANDONEON_LEGACY',str(OUT/'repo/experiments/bandoneon')))
os.environ['BANDONEON_LEGACY']=str(ROOT)
sys.path.insert(0,str(ROOT/'v58'))
import benchmark as b
K=Keyboard()
def shape(t,s,e,a,r):return .5*(1-np.cos(np.pi*np.clip((t-s)/a,0,1)))*.5*(1+np.cos(np.pi*np.clip((t-e)/r,0,1)))
def save_csv(name,rows):
 with (OUT/name).open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def save(name,y):
 assert np.isfinite(y).all();write(OUT/(name+'.wav'),b.SR,(b.GAIN*y).astype('float32'))
def metrics(y,s):
 fs=b.SR;w=round(.025*fs);env=np.sqrt(np.maximum(0,uniform_filter1d(y*y,w,origin=(w-1)//2,mode='nearest')));late=b.rms(y[round(2.2*fs):round(2.7*fs)])
 def crossing(frac):
  i=np.flatnonzero((np.arange(len(y))/fs>=s)&(env>=frac*late));return float(1000*(i[0]/fs-s)) if len(i) else None
 return dict(late_rms=late,first100ms=b.rms(y[round(s*fs):round((s+.1)*fs)]),cross10_ms=crossing(.1),cross90_ms=crossing(.9))
def fade():
 rows=[];t=b.tvec(3.2);s=.2;e=2.85
 for ramp,a in [(False,.001),(True,.2)]:
  p=np.interp(t,[0,s,s+1.6,e,3.15],[0,0,500,500,0]) if ramp else np.full_like(t,500.)
  x=K.travel*shape(t,s,e,a,.005);clips=[]
  for strategy in ['linear','curtain','series']:
   u=area_fraction(x,K,strategy);y,_,_=b.sim('right',67,p,u);case=f'fade_{"ramp" if ramp else "constant"}_{strategy}';save(case,y);clips.append(y);rows.append(dict(case=case,opening_ms=a*1000,max_u=float(u.max()),**metrics(y,s)));save_csv('fade.csv',rows);print(rows[-1],flush=True)
  save(f'fade_{"ramp" if ramp else "constant"}_comparison',np.concatenate([np.pad(y,(0,b.SR//2)) for y in clips]))
def taps(hand,n):
 rows=[];t=b.tvec(2.2);p=np.interp(t,[0,.15,1.9,2.15],[0,800,800,0]);events=[(.3,.010),(.65,.020),(1,.040),(1.4,.080)];clips=[]
 for strategy in ['linear','curtain','series','force']:
  c=np.zeros_like(t)
  for s,d in events:c=np.maximum(c,shape(t,s,s+d,.001,.001))
  if strategy=='force':x,v=force_motion(1.15*c,np.zeros_like(t),b.FS);u=area_fraction(x,K,'curtain')
  else:x=K.travel*c;u=area_fraction(x,K,strategy)
  y,xx,_=b.sim(hand,n,p,u);name=f'{hand}_{n}_{strategy}';save(name,y);clips.append(y)
  for s,d in events:
   sl=slice(round(s*b.SR),round((s+d+.001)*b.SR));sx=slice(round(s*b.FS),round((s+d+.001)*b.FS));tail=slice(round((s+d+.001)*b.SR),round((s+d+.081)*b.SR));rows.append(dict(case=name,tap_ms=d*1000,peak_u=float(u[sx].max()),peak_travel_mm=float(x[sx].max()*1000),rms_during=b.rms(y[sl]),tail_rms=b.rms(y[tail]),reed_sd_mm=float(xx[0,sx].std()*1000)))
  save_csv(f'{hand}_{n}_taps.csv',rows);print(rows[-4:],flush=True)
 save(f'{hand}_{n}_comparison',np.concatenate([np.pad(y,(0,b.SR//2)) for y in clips]))
def verify():
 x=np.linspace(0,K.travel,401);rows=[]
 for v in x:rows.append(dict(travel_mm=v*1000,linear=float(area_fraction(v,K,'linear')),curtain=float(area_fraction(v,K,'curtain')),series=float(area_fraction(v,K,'series'))))
 save_csv('area.csv',rows)
 for strategy in ['linear','curtain','series']:
  u=area_fraction(x,K,strategy);assert u[0]==0 and np.all(np.diff(u)>=-1e-12) and u.max()<=1
 # displacement verification against dense perimeter quadrature
 rng=np.random.default_rng(42);errs=[]
 z=np.linspace(-K.port_length/2,K.port_length/2,10001)
 for xi in rng.uniform(0,K.travel,40):
  h=np.maximum(0,(K.pallet_arm+z)*xi/K.button_arm-K.seal_lost_lift);num=min(1,(2*np.trapz(h,z)+K.port_width*(h[0]+h[-1]))/K.area);errs.append(abs(num-area_fraction(xi,K)))
 rows=[]
 for fs in [48000,96000,192000,384000]:
  t=np.arange(round(.12*fs))/fs;c=shape(t,.01,.05,.001,.001)
  for sign in [-1,0,1]:
   x,v=force_motion(1.15*c,np.full_like(t,800.),fs,pressure_sign=sign);u=area_fraction(x,K);i=np.flatnonzero(u>=.9);j=np.flatnonzero((t>=.05)&(u<=.01));rows.append(dict(fs=fs,pressure_sign=sign,peak_mm=float(x.max()*1000),open90_ms=float((t[i[0]]-.01)*1000) if len(i) else None,release01_ms=float((t[j[0]]-.05)*1000) if len(j) else None,final_mm=float(x[-1]*1000)))
 save_csv('mechanical_verification.csv',rows);print('max geometry quadrature error',max(errs),flush=True);print(rows[-6:],flush=True)
 (OUT/'settings.json').write_text(json.dumps(dict(parameters=asdict(K),geometry_quadrature_error=max(errs),force_reference_N=.75,force_reference_at_assumed_midtravel=True,pressure_load_not_coupled=True,output_gain=b.GAIN,fs=b.FS),indent=2))
if __name__=='__main__':
 mode=sys.argv[1] if len(sys.argv)>1 else 'verify';{'verify':verify,'fade':fade,'bass':lambda:taps('left',60),'treble':lambda:taps('right',67)}[mode]()
