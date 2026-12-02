from pathlib import Path
import numpy as np
from scipy.signal import resample_poly,fftconvolve
from scipy.io.wavfile import write
from numba import njit
import bandoneon_spatial as sp
from bandoneon_v08 import solve as old
import subprocess,csv
root=Path(__file__).parent
s='def shared'+(root/'bandoneon_v16.py').read_text().split('@njit\ndef shared')[1].split('\ndef main():')[0]
s=s.replace('relax=0.):','relax=0.,pitch=369.994,thickness=.00022):').replace('h=.00022','h=thickness').replace('f=np.array([369.994,739.988])','f=np.array([pitch,2*pitch])').replace('C=30e-6/(rho*343**2)','C=10e-6/(rho*343**2)')
s=s.replace('  else: qi=(qi+beta*(bell-pu+a*total))/(1+dt*R/(u[i]**2*I)+a*beta)', '''  else:
   rhs=qi+beta*(bell-pu+a*total)
   lin=1+dt*R/I+a*beta
   quad=beta*rho/(2*(.75*120e-6*u[i])**2)
   qi=2*rhs/(lin+np.sqrt(lin*lin+4*quad*abs(rhs)))''')
exec(s); shared=njit(shared)
fs=96000; sr=48000; t=np.arange(fs*20)/fs; ev=[]
def note(h,n,a,d):ev.append((h,n,a,a+d))
def chord(h,ns,a,d):
 for n in ns:note(h,n,a,d)
for a,ns,b in [(.5,[62,65,69],50),(1,[62,65,69],45),(1.5,[64,67,70],48),(2,[61,64,69],45)]:
 chord('R',ns,a,.075);note('L',b,a,.085)
for n,a,d in [(62,2.5,.67),(65,3.1,.66),(69,3.7,.96),(67,4.58,.48),(65,5.02,.52),(64,5.5,.5),(62,5.96,.97)]:note('R',n,a,d)
for n,a,d in [(50,2.5,1.15),(53,3.65,1),(48,4.65,.85),(45,5.5,.48),(50,5.98,.93)]:note('L',n,a,d)
for n,a,d in [(62,7.25,2),(65,7.25,.78),(64,8,.62),(65,8.58,.68),(69,7.45,1.85)]:note('R',n,a,d)
note('L',50,7.25,1.12);note('L',45,8.35,.9)
for i,n in enumerate([62,65,69,74,69,65]):note('R',n,9.65+i*.23,.26)
for i,n in enumerate([45,52,55,61,55,52]):note('L',n,11.25+i*.23,.25)
for i,(l,r) in enumerate(zip([50,53,57,62],[65,69,74,77])):note('L',l,12.85+i*.25,.27);note('R',r,12.97+i*.25,.24)
for a,ns,b in [(14.2,[62,65,69],50),(14.7,[62,67,70],43),(15.45,[61,64,69],45),(15.95,[61,64,67,69],45)]:chord('R',ns,a,.07);note('L',b,a,.085)
for i,n in enumerate([61,64,67,69]):note('R',n,16.75+i*.045,.4-i*.045)
note('L',45,16.75,.4);chord('R',[62,65,69],17.35,2.1);chord('L',[50,57],17.35,2.1)
p=650+90*np.sin(2*np.pi*t/2.1)
for a in sorted(set(a for h,n,a,b in ev if b-a<.11)):
 z=t-a;p+=1150*np.exp(-np.where(z<0,-z/.018,z/.04))
p+=550*np.exp(-((t-16.95)/.19)**2);p*=1-.7*(.5-.5*np.cos(np.pi*np.clip((t-18.7)/.75,0,1)))
tt=np.arange(960000)/96000;pp=900*np.sin(np.pi*np.clip((tt-.3)/8.8,0,1))**2;D=np.zeros(len(tt));M=D.copy()
for f in (369.994,739.988):
 mom,x,q,dp,qo,W,L=old(pp,f,96000,16,.00022,False);D+=np.gradient(mom)*96000/(4*np.pi*343);M+=1.2*np.gradient(qo)*96000/(4*np.pi)
balance=np.linalg.norm(resample_poly(D,1,2))/np.linalg.norm(resample_poly(M,1,2));print('balance',balance,flush=True)
N=22*sr; mono=np.zeros(N);free=np.zeros((N,2));room=free.copy();rows=[]
for h,n in sorted(set((h,n) for h,n,a,b in ev)):
 intervals=[(a,b) for hh,nn,a,b in ev if (hh,nn)==(h,n)];lo=max(0,int((min(a for a,b in intervals)-.1)*fs)//2*2);hi=min(len(t),int((max(b for a,b in intervals)+.5)*fs)//2*2);ts=t[lo:hi];u=np.zeros(len(ts))
 for a,b in intervals:
  ramp=lambda start:.5-.5*np.cos(np.pi*np.clip((ts-start)/.005,0,1));u=np.maximum(u,ramp(a)*(1-ramp(b)))
 f=440*2**((n-69)/12);mom,x,qo,dp,flows,bell,qi=shared(p[lo:hi],u,fs,16,0.,0.,f,.0005 if h=='L' else .00022)
 y=resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)+balance*1.2*np.gradient(qo)*fs/(4*np.pi),1,2);assert np.isfinite(y).all();start=lo//2
 src=np.array([2+(-.27 if h=='L' else .27),2.76+((n%4)-1.5)*.018,.77+((n%5)-2)*.012]);r=np.linalg.norm(src-sp.HEAD);delay=round(r/343*sr);mono[start+delay:start+delay+len(y)]+=y/r
 for mode,out in [('free',free),('dry',room)]:
  ir=sp.kernel(src,0,mode)
  for ear in range(2):
   z=fftconvolve(y,ir[:,ear]);end=min(N,start+len(z));out[start:end,ear]+=z[:end-start]
 rows.append([h,n,float(np.max(abs(x))),float(np.sqrt(np.mean(y*y)))]);print(h,n,rows[-1][2],flush=True)
room=free+.5*(room-free);outs={'room':room,'free':free,'mono':mono};gain=.85/max(np.max(abs(z)) for z in outs.values())
for k,z in outs.items():
 path=root/f'bandoneon_v18_{k}.wav';write(path,sr,(gain*z).astype(np.float32));subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(path),'-b:a','192k',str(path.with_suffix('.mp3'))],check=True);print(k,z.shape,np.max(abs(z))*gain,flush=True)
for name,header,data in [('score',['hand','midi','open_s','close_s'],ev),('metrics',['hand','midi','peak_displacement_m','rms_raw'],rows)]:
 with open(root/f'bandoneon_v18_{name}.csv','w') as f:w=csv.writer(f);w.writerow(header);w.writerows(data)
print('pressure range',p.min(),p.max(),'events',len(ev),'pairs',len(rows),flush=True)
