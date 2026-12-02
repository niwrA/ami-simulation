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
beat=.48; events=[]
for m,(bass,ch) in enumerate([(50,[62,65,69]),(55,[62,67,70]),(57,[61,64,67]),(50,[62,65,69])]):
 for b in range(4):
  a=.25+(m*4+b)*beat; events.append((bass,a,a+.30,'L'))
 for b,d in ([(0,.62),(1,.58),(2,.62),(3,.58)] if m==0 else [(0,.75),(1.5,.9),(3,.55)] if m==1 else [(0,.65),(1,.6),(2.5,1.05)] if m==2 else [(0,.65),(1,.55),(2,1.5)]):
  a=.25+(m*4+b)*beat
  for n in ch: events.append((n,a,min(7.7,a+d*beat),'R'))
def ramp(a,d): return .5-.5*np.cos(np.pi*np.clip((t-a)/d,0,1))
p0=(690+95*np.cos(2*np.pi*(t-.25)/beat)+45*np.cos(np.pi*(t-.25)/beat))*ramp(.02,.18)*(1-ramp(7.7,.2))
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
  for a,b in intervals: u=np.maximum(u,ramp(a,.025 if label=="control" else .005)*(1-ramp(b,.025 if label=="control" else .005)))
  f=440*2**((n-69)/12)
  for r in [1,2]:
   mom,x,q,dp,qo,W,L=solve(p[sl],u[sl],f*r,fs,16,.0005 if h=='L' else .00022,True)
   assert np.isfinite(x).all() and np.isfinite(mom).all()
   y[sl]+=np.gradient(mom)*fs/(4*np.pi*343)+balance*1.2*np.gradient(qo)*fs/(4*np.pi)
   flow[sl]+=np.divide(W[:,4]*fs,p[sl],out=np.zeros_like(x),where=p[sl]>1)
   rows.append([label,n,h,r,float(np.max(abs(x))*1000),float(np.std(x)*1000)])
  print(label,n,h,flush=True)
 return y,flow
attacks=sorted(set(a for n,a,b,h in events))
outs=[]
for name,width,peak in [('control',0,0),('hard',.040,1500),('knee',.020,2200)]:
 p=p0.copy() if width==0 else np.full_like(t,150.)
 if width:
  for a in attacks:
   z=(t-a)/width
   p+=peak*np.where((z>=0)&(z<=1),np.sin(np.pi*np.clip(z,0,1))**2,0)
 y,q=render(p,name); outs.append(resample_poly(y,1,2)); print(name,'peak pressure',p.max(), 'rms',np.std(y),flush=True)
gain=.85/max(np.max(abs(y)) for y in outs)
for name,y in zip(['control','hard','knee'],outs):
 path=ROOT/f'bandoneon_v13_{name}.wav'; write(path,sr,(gain*y).astype(np.float32)); subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(path),'-b:a','192k',str(path.with_suffix('.mp3'))],check=True)
with open(ROOT/'bandoneon_v13_metrics.csv','w') as f:
 w=csv.writer(f); w.writerow(['case','midi','hand','reed_ratio','peak_mm','std_mm']); w.writerows(rows)
