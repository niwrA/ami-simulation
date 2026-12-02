"""Shared pneumatic chambers experiment; empirical jet model retained."""
from pathlib import Path
import numpy as np
from numba import njit
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from bandoneon_v10 import solve
from bandoneon_v08 import solve as old
import csv, subprocess
ROOT=Path(__file__).parent
@njit
def shared(p,u,fs,n=16,volume=0.,relax=0.):
 rho=1.2; mu=1.81e-5; E=200e9; steel=7800.; w=.003; h=.00022; dt=1/fs
 f=np.array([369.994,739.988]); L=np.sqrt(1.875104**2/(2*np.pi*f)*h*np.sqrt(E/(12*steel)))
 s=(np.arange(n)+.5)/n; b=1.875104; sig=(np.cosh(b)+np.cos(b))/(np.sinh(b)+np.sin(b)); phi=(np.cosh(b*s)-np.cos(b*s)-sig*(np.sinh(b*s)-np.sin(b*s)))/2
 dx=L/n; m=steel*w*h*dx*np.sum(phi**2); k=m*(2*np.pi*f)**2; c=m*2*np.pi*f/100; area=w*dx*np.sum(phi)
 q=np.zeros((2,n)); x=np.zeros(2); v=x.copy(); mom=np.zeros((2,len(p))); xx=mom.copy(); out=np.zeros(len(p)); dp=out.copy(); flows=xx.copy()
 # Two original chambers in parallel: preserve volume and port impedance per reed under symmetric loading.
 C=30e-6/(rho*343**2); I=rho*.008/120e-6; R=1e5; a=dt/C; beta=dt/I; d=1+dt*R/I+a*beta
 pu=0.; pd=0.; qi=0.; qo=0.; flow=0.
 bell=p[0]; history=np.zeros(len(p)); inlet=history.copy();
 for i in range(len(p)):
  if volume==0.: bell=p[i]
  elif u[i]<=0.: bell+=(p[i]-bell)*dt/.035
  total=flow-np.dot(area,v)
  if u[i]<=0: qi=0.
  else: qi=(qi+beta*(bell-pu+a*total))/(1+dt*R/(u[i]**2*I)+a*beta)
  qo=(qo+beta*(pd+a*total))/d; pu+=a*(qi-total); pd+=a*(total-qo); pressure=pu-pd; flow=0.
  for r in range(2):
   force=0.; momentum=0.; fr=0.
   for j in range(n):
    z=phi[j]*(.00025+x[r]); gap=35e-6+65e-6*s[j]; width=2*dx[r]
    if j==n-1: gap=(width*gap+w*150e-6)/(width+w); width+=w
    overlap=max(0.,min(0.,z+h)-max(-.0025,z)); separation=max(0.,z,-.0025-z-h); g=np.sqrt(gap**2+separation**2); visc=max(gap,overlap); A=width*g; cd=.75
    inert=rho*.004/A; resistance=12*mu*visc/(width*g**3); loss=rho/(2*(cd*A)**2)
    z=q[r,j]+dt*pressure/inert; linear=1+dt*resistance/inert; quad=dt*loss/inert; q[r,j]=2*z/(linear+np.sqrt(linear*linear+4*quad*abs(z)))
    jet=q[r,j]/(cd*A); force-=.32*w*dx[r]*phi[j]*.5*rho*jet*abs(jet); momentum+=rho*q[r,j]*abs(jet); fr+=q[r,j]
   v[r]=(v[r]+dt*(force-area[r]*pressure-k[r]*x[r])/m[r])/(1+dt*c[r]/m[r]); x[r]+=dt*v[r]; mom[r,i]=momentum; xx[r,i]=x[r]; flows[r,i]=fr; flow+=fr
  out[i]=qo; dp[i]=pressure; history[i]=bell; inlet[i]=qi
  if volume>0. and u[i]>0.:
   bell-=dt*(rho*343**2/volume)*qi
   bell-=dt*relax*bell
 return mom,xx,out,dp,flows,history,inlet


def main():
 fs=96000; sr=48000; t=np.arange(fs*3)/fs
 tt=np.arange(fs*10)/fs; pp=900*np.sin(np.pi*np.clip((tt-.3)/8.8,0,1))**2; D=np.zeros(len(tt)); M=D.copy()
 for f in (369.994,739.988):
  mom,x,q,dp,qo,W,L=old(pp,f,fs,16,.00022,False); D+=np.gradient(mom)*fs/(4*np.pi*343); M+=1.2*np.gradient(qo)*fs/(4*np.pi)
 balance=np.linalg.norm(resample_poly(D,1,2))/np.linalg.norm(resample_poly(M,1,2))
 ramp=lambda a,d:.5-.5*np.cos(np.pi*np.clip((t-a)/d,0,1)); u=np.zeros(len(t)); starts=.25+np.arange(6)*.4; holds=[.02,.04,.06,.10,.15,.06]
 for a,h in zip(starts,holds): u=np.maximum(u,ramp(a,.005)*(1-ramp(a+h,.005)))
 outs={}; rows=[]; traces={}
 for pressure in (1200,2400):
  for case,vol,relax in [('fixed',0.,0.),('reservoir',.005,0.),('relax',.005,25.)]:
   mom,x,qo,dp,flows,bell,qi=shared(np.full_like(t,float(pressure)),u,fs,16,vol,relax)
   y=resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)+balance*1.2*np.gradient(qo)*fs/(4*np.pi),1,2); assert np.isfinite(y).all(); name=f'{case}_{pressure}'; outs[name]=y; traces[name]=bell[::96]
   for a,h in zip(starts,holds):
    start=int(round(a*fs)); end=int(round((a+h+.005)*fs)); z=x[:,start:end]; yy=y[start//2:end//2]; freq=np.fft.rfftfreq(len(yy),1/sr); spec=abs(np.fft.rfft(yy*np.hanning(len(yy))))**2; bands=[spec[abs(freq-f)<max(30,2/(h+.005))].sum() for f in (369.994,739.988)]
    rows.append([name,h*1000,bell[start],bell[end-1],bell[start:end].min(),*np.std(z,axis=1)*1000,10*np.log10((bands[1]+1e-30)/(bands[0]+1e-30)),np.sqrt(np.mean(yy**2))])
   print(name,rows[-1],flush=True)
 gain=.85/max(np.max(abs(y)) for y in outs.values())
 for name,y in outs.items():
  path=ROOT/f'bandoneon_v16_{name}.wav'; write(path,sr,(gain*y).astype(np.float32)); subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(path),'-b:a','192k',str(path.with_suffix('.mp3'))],check=True)
 with open(ROOT/'bandoneon_v16_metrics.csv','w') as f:
  w=csv.writer(f); w.writerow(['case','hold_ms','initial_pa','end_pa','min_pa','lower_std_mm','upper_std_mm','740_to_370_db','rms_raw']); w.writerows(rows)
 np.savez_compressed(ROOT/'bandoneon_v16_pressure.npz',time=t[::96],**traces)
if __name__=='__main__':main()
