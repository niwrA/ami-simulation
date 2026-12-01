"""Controlled chamber-loading experiment; reduced-order acoustic network, not CFD.
Two independent reed paths, each with upstream/downstream compliant volumes.
Backward Euler passive acoustic network, explicit coupling to nonlinear slit flow.
All geometry unmeasured; SI units. No audio envelope or EQ.
"""
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from numba import njit
from pathlib import Path
ROOT=Path(__file__).parent
@njit
def solve(p,f,fs,n,chamber):
 rho=1.2; mu=1.81e-5; E=200e9; steel=7800.; w=.003; h=.00022; dt=1/fs
 L=np.sqrt(1.875104**2/(2*np.pi*f)*h*np.sqrt(E/(12*steel)))
 s=(np.arange(n)+.5)/n; b=1.875104; sig=(np.cosh(b)+np.cos(b))/(np.sinh(b)+np.sin(b)); phi=(np.cosh(b*s)-np.cos(b*s)-sig*(np.sinh(b*s)-np.sin(b*s)))/2
 dx=L/n; m=steel*w*h*dx*np.sum(phi**2); k=m*(2*np.pi*f)**2; c=m*2*np.pi*f/100
 widths=np.full(n,2*dx); widths[-1]+=w
 q=np.zeros(n); x=0.; v=0.; mom=np.zeros(len(p)); xx=mom.copy(); vol=mom.copy(); dpout=mom.copy(); exitflow=mom.copy()
 # Two 15 cm3 cavities, fed/drained through 60 mm2, 8 mm effective length ports.
 C=15e-6/(rho*343**2); I=rho*.008/60e-6; R=2e5
 pu=0.; pd=0.; qi=0.; qo=0.; flow=0.
 a=dt/C; beta=dt/I; d=1+dt*R/I+a*beta
 for i in range(len(p)):
  if chamber:
   qi=(qi+beta*(p[i]-pu+a*flow))/d
   qo=(qo+beta*(pd+a*flow))/d
   pu+=a*(qi-flow); pd+=a*(flow-qo)
   pressure=pu-pd
  else: pressure=p[i]
  force=0.; momentum=0.; flow=0.
  for j in range(n):
   g=np.sqrt((35e-6)**2+(phi[j]*(.00025+x))**2)
   A=widths[j]*g; ell=.004; cd=.75
   inert=rho*ell/A; resistance=12*mu*h/(widths[j]*g**3); loss=rho/(2*(cd*A)**2)
   z=q[j]+dt*pressure/inert; linear=1+dt*resistance/inert; quad=dt*loss/inert
   q[j]=2*z/(linear+np.sqrt(linear*linear+4*quad*abs(z)))
   jet=q[j]/(cd*A)
   force-=.32*w*dx*phi[j]*.5*rho*jet*abs(jet)
   momentum+=rho*q[j]*abs(jet); flow+=q[j]
  v=(v+dt*(force-k*x)/m)/(1+dt*c/m); x+=dt*v
  mom[i]=momentum; xx[i]=x; vol[i]=flow; dpout[i]=pressure; exitflow[i]=qo if chamber else flow
 return mom,xx,vol,dpout,exitflow

def main():
 fs=192000; t=np.arange(fs*10)/fs; p=900*np.sin(np.pi*np.clip((t-.3)/8.8,0,1))**2
 outputs=[]; rows=[]
 for chamber in [False,True]:
  mix=np.zeros(len(t)); port=mix.copy()
  for ratio in [1,2]:
   mom,x,q,dp,qo=solve(p,369.994*ratio,fs,16,chamber)
   y=np.gradient(mom)*fs/(4*np.pi*343); mix+=y; port+=1.2*np.gradient(qo)*fs/(4*np.pi)
   for sec in [1,2,3,4,5,6,7,8,9]:
    mask=(t>=sec-.1)&(t<sec+.1); rows.append([int(chamber),ratio,sec,np.mean(p[mask]),np.mean(dp[mask]),np.std(x[mask])*1e6,np.std(y[mask])])
   print(chamber,ratio,np.max(abs(x)),np.max(abs(dp)),np.all(np.isfinite(y)),flush=True)
  outputs.append(resample_poly(mix,1,4))
  if chamber: portout=resample_poly(port,1,4)
 gain=.8/max(np.max(abs(y)) for y in outputs)
 for name,y in zip(['control','chambers'],outputs): write(ROOT/f'bandoneon_v04_{name}.wav',48000,(y*gain).astype(np.float32))
 # Separate outlet monopole diagnostic, independently scaled, not a calibrated mix.
 write(ROOT/'bandoneon_v04_outlet.wav',48000,(portout*.8/max(np.max(abs(portout)),1e-12)).astype(np.float32))
 np.savetxt(ROOT/'bandoneon_v04_metrics.csv',rows,delimiter=',',header='chambers,octave_ratio,time_s,drive_Pa,local_mean_Pa,reed_rms_um,source_rms',comments='')
if __name__=='__main__':main()
