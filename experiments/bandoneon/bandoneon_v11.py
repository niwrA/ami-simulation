"""Original polyphonic study using v10 reed solver; one-way supply loading estimate."""
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly,lfilter
from scipy.io.wavfile import write
from bandoneon_v10 import solve
from bandoneon_v08 import solve as old
import subprocess,csv
ROOT=Path(__file__).parent
fs=96000; sr=48000; t=np.arange(fs*8)/fs
# MIDI pitch, button opening start, button closing start, hand.
events=[(62,.4,1.15,'R'),(65,1.05,1.7,'R'),(69,1.6,2.4,'R'),(67,2.35,2.85,'R'),(65,2.8,3.35,'R'),(64,3.3,3.85,'R'),(62,3.8,5.0,'R'),(65,4.2,5.0,'R'),(69,4.45,5.0,'R'),(64,5.25,5.8,'R'),(67,5.25,5.8,'R'),(69,5.25,5.8,'R'),(62,6.1,7.45,'R'),(65,6.3,7.45,'R'),(69,6.5,7.45,'R'),(50,1.6,2.4,'L'),(57,2.4,3.0,'L'),(50,3.8,5.0,'L'),(57,5.25,5.8,'L'),(50,6.1,7.45,'L')]
def ramp(a,d): return .5-.5*np.cos(np.pi*np.clip((t-a)/d,0,1))
p0=(480+180*np.sin(np.pi*t/8)**2+70*np.sin(2*np.pi*t/1.5))*ramp(.1,.2)*(1-ramp(7.5,.4))
tt=np.arange(fs*10)/fs; pp=900*np.sin(np.pi*np.clip((tt-.3)/8.8,0,1))**2; D=np.zeros(len(tt)); M=D.copy()
for r in [1,2]:
 mom,x,q,dp,qo,W,L=old(pp,369.994*r,fs,16,.00022,False)
 D+=np.gradient(mom)*fs/(4*np.pi*343); M+=1.2*np.gradient(qo)*fs/(4*np.pi)
balance=np.linalg.norm(resample_poly(D,1,2))/np.linalg.norm(resample_poly(M,1,2)); print('balance',balance,flush=True)
keys=sorted(set((n,h) for n,a,b,h in events)); rows=[]
def render(p,label):
 y=np.zeros(len(t)); flow=np.zeros(len(t))
 for n,h in keys:
  intervals=[(a,b) for nn,a,b,hh in events if (nn,hh)==(n,h)]
  lo=max(0,int((min(a for a,b in intervals)-.12)*fs)); hi=min(len(t),int((max(b for a,b in intervals)+.5)*fs)); sl=slice(lo,hi)
  u=np.zeros(len(t))
  for a,b in intervals: u=np.maximum(u,ramp(a,.025)*(1-ramp(b,.025)))
  f=440*2**((n-69)/12)
  for r in [1,2]:
   mom,x,q,dp,qo,W,L=solve(p[sl],u[sl],f*r,fs,16,.0005 if h=='L' else .00022,True)
   assert np.isfinite(x).all() and np.isfinite(mom).all()
   y[sl]+=np.gradient(mom)*fs/(4*np.pi*343)+balance*1.2*np.gradient(qo)*fs/(4*np.pi)
   flow[sl]+=np.divide(W[:,4]*fs,p[sl],out=np.zeros_like(x),where=p[sl]>1)
   rows.append([label,n,h,r,float(np.max(abs(x))*1000),float(np.std(x)*1000)])
  print(label,n,h,flush=True)
 return y,flow
fixed,q=render(p0,'fixed')
alpha=1-np.exp(-1/(fs*.025)); qavg=lfilter([alpha],[1,-(1-alpha)],q)
p1=np.maximum(0,p0-1.5e5*np.maximum(qavg,0))
loaded,_=render(p1,'loaded')
outs=[resample_poly(y,1,2) for y in [fixed,loaded]]; gain=.85/max(np.max(abs(y)) for y in outs)
for name,y in zip(['fixed','loaded'],outs):
 path=ROOT/f'bandoneon_v11_{name}.wav'; write(path,sr,(gain*y).astype(np.float32)); subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(path),'-b:a','192k',str(path.with_suffix('.mp3'))],check=True)
with open(ROOT/'bandoneon_v11_metrics.csv','w') as f:
 w=csv.writer(f); w.writerow(['case','midi','hand','reed_ratio','peak_mm','std_mm']); w.writerows(rows)
print('max pressure reduction',np.max(p0-p1),'mean',np.mean(p0-p1),'max flow L/s',np.max(qavg)*1000,'gain',gain,flush=True)
