"""v57 physical sound stress and original octave phrase tests."""
from pathlib import Path
import sys,csv,json
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT.parent/'v57'))
import audit as A
FS=A.FS; SR=A.SR; GAIN=1.4052506140398087
OUT=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT
OUT.mkdir(parents=True,exist_ok=True)
def sim(hand,n,p,u):
 pp=list(A.args(hand,n)[0]);k,v0,_=A.a.calibration();pp[10]=np.array([k,k]);pp[11]=np.array([2*v0,v0]);pp[12]=A.a.thresholded_drag
 mom,x,qo,dp,flows=A.r.solve_with_strategy(p,u,FS,*pp)
 y=resample_poly(np.gradient(mom.sum(axis=0))*FS/(4*np.pi*343)+.35*1.2*np.gradient(qo)*FS/(4*np.pi),1,4)
 assert np.isfinite(y).all() and np.isfinite(x).all();return y,x,dp
def rms(y):return float(np.sqrt(np.mean(y*y)))
def save_csv(name,rows):
 with open(OUT/name,'w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def tvec(s):return np.arange(round(s*FS))/FS
def stress():
 cases=[('left',36),('left',48),('left',60),('right',60),('right',72),('right',84),('right',90)]
 t=tvec(9.8);p=np.interp(t,[0,.3,4.3,5.3,9.3,9.8],[0,0,800,800,0,0]);u=A.a.valve(t,[(.15,9.55)])
 tt=tvec(3.5);pt=np.interp(tt,[0,.2,2.9,3.35,3.5],[0,500,500,0,0]);taps=[(.4,.010),(.8,.020),(1.2,.040),(1.7,.080),(2.3,.120)];ut=A.a.valve(tt,[(s,s+d) for s,d in taps])
 rows=[];taprows=[];files={}
 for h,n in cases:
  y,x,dp=sim(h,n,p,u);z,xt,dpt=sim(h,n,pt,ut);files[f'{h}_{n}_ramp']=y;files[f'{h}_{n}_taps']=z
  for kind,w in [('ramp',y),('taps',z)]:write(OUT/f'{h}_{n}_{kind}.wav',SR,(GAIN*w).astype('float32'))
  for phase in ['up','down']:
   for pres in [100,200,300,500,800]:
    center=.3+pres/200 if phase=='up' else 9.3-pres/200
    if pres==800:center=4.5 if phase=='up' else 5.1
    sl=slice(round((center-.075)*SR),round((center+.075)*SR));sx=slice(round((center-.075)*FS),round((center+.075)*FS))
    rows.append(dict(hand=h,midi=n,phase=phase,pressure_Pa=pres,rms=rms(y[sl]),reed0_sd_mm=float(np.std(x[0,sx])*1000),reed1_sd_mm=float(np.std(x[1,sx])*1000),local_dp_mean=float(np.mean(dp[sx]))))
  for s,d in taps:
   sl=slice(round(s*SR),round((s+d+.005)*SR));tail=slice(round((s+d+.005)*SR),round((s+d+.105)*SR));taprows.append(dict(hand=h,midi=n,start_s=s,command_ms=d*1000,rms_during=rms(z[sl]),peak_during=float(np.max(abs(z[sl]))),tail_rms=rms(z[tail])))
  print('stress',h,n,'ramp peak',np.max(abs(y)),'tap peak',np.max(abs(z)),flush=True)
 save_csv('ramps.csv',rows);save_csv('taps.csv',taprows);return files,cases
def phrase():
 notes=[(62,.35,.98),(65,1.30,.72),(69,1.98,1.42),(67,3.36,.45),(65,3.78,.53),(64,4.28,.73),(62,4.98,1.76),(60,6.70,.45),(62,7.12,1.38)]
 t=tvec(9.3);p=np.interp(t,[0,.25,1.25,2.6,3.3,4.8,5.65,7,7.65,8.35,9.0,9.3],[0,230,380,660,490,300,560,270,440,230,0,0]);out={};score=[]
 available={(h,d,n) for h,d,i,n in A.scan.layout()}
 for off,label in [(0,'lower'),(12,'upper')]:
  mix=np.zeros(round(len(t)/4))
  for n in sorted(set(n for n,_,_ in notes)):
   iv=[(s,s+d) for nn,s,d in notes if nn==n];lo=max(0,round((min(s for s,e in iv)-.1)*FS)//4*4);hi=min(len(t),round((max(e for s,e in iv)+.4)*FS)//4*4);u=A.a.valve(t[lo:hi],iv);y,_,_=sim('right',n+off,p[lo:hi],u);mix[lo//4:lo//4+len(y)]+=y
   for s,e in iv:score.append(dict(register=label,hand='right',midi=n+off,start_s=s,end_s=e,pull_available=('right','pull',n+off) in available,push_available=('right','push',n+off) in available))
  out[label]=mix;write(OUT/f'phrase_{label}.wav',SR,(GAIN*mix).astype('float32'));print('phrase',label,'rms',rms(mix),flush=True)
 save_csv('phrase_score.csv',score);return out
def main():
 files,cases=stress();music=phrase();files.update({f'phrase_{k}':v for k,v in music.items()});files['phrase_octaves']=np.concatenate([music['upper'],np.zeros(SR),music['lower']]);gain=min(GAIN,.95/max(np.max(abs(y)) for y in files.values()))
 for name,y in files.items():write(OUT/f'{name}.wav',SR,(gain*y).astype('float32'))
 for kind in ['ramp','taps']:
  write(OUT/f'all_{kind}.wav',SR,(gain*np.concatenate([np.concatenate([files[f'{h}_{n}_{kind}'],np.zeros(SR//2)]) for h,n in cases])).astype('float32'))
 (OUT/'settings.json').write_text(json.dumps(dict(gain=gain,fs=FS,sr=SR,cases=cases,pressure_ramp=[[0,0],[.3,0],[4.3,800],[5.3,800],[9.3,0],[9.8,0]],tap_durations_ms=[10,20,40,80,120],tap_pressure_Pa=500,phrase_rms={k:rms(v) for k,v in music.items()},pressure_is_prescribed=True),indent=2));print('gain',gain,flush=True)
if __name__=='__main__':main()
