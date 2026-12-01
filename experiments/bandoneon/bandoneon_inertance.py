"""Exploratory lumped unsteady flow, not CFD or reproduction of Ricot et al.
Air slug momentum: rho*l/A*dQ/dt = P-rho/2*(Q/(Cd*A))**2.
Upstream pressure deficit drives reed in closing direction. SI units.
"""
import numpy as np
from numba import njit
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from pathlib import Path
FS=192000
@njit
def reed(p,f):
 rho=1.2; E=200e9; density=7800.; w=.003; h=.00022; dt=1/FS
 L=np.sqrt(1.875104**2/(2*np.pi*f)*h*np.sqrt(E/(12*density)))
 m=.236*density*w*h*L; k=m*(2*np.pi*f)**2; c=m*2*np.pi*f/100
 x=0.; v=0.; q=0.; g=.00025; gap=35e-6; cd=.75; ell=.004; out=np.zeros(len(p)); xx=out.copy()
 for i in range(len(p)):
  # Closing displacement is negative. Positive opening on either side of slot.
  A=(2*L+w)*np.sqrt(gap**2+(g+x)**2)
  # Implicit positive root of inertial flow update; stable even at small area.
  b=dt*A/(rho*ell); a=b*rho/(2*(cd*A)**2); z=q+b*p[i]
  q=2*z/(1+np.sqrt(1+4*a*z))
  jet=q/(cd*A); load=.5*rho*jet*jet
  # Assumed pressure recovery/load fraction, not experimentally identified.
  force=-.32*w*L*load
  v=(v+dt*(force-k*x)/m)/(1+dt*c/m); x+=dt*v
  out[i]=rho*q*jet; xx[i]=x
 return out,xx
if __name__=='__main__':
 t=np.arange(FS*7)/FS; mix=np.zeros((len(t),2));
 for start,peak in [(0.15,250),(1.6,450),(3.05,700),(4.5,900)]:
  s=t-start; p=peak*np.clip(s/.15,0,1)*np.clip((1.2-s)/.12,0,1)
  for ratio in [1,2]:
   mom,x=reed(p,369.994*ratio); print(peak,ratio,np.std(x[(s>.5)&(s<.9)])*1e6,np.max(abs(x))*1e6)
   y=np.gradient(mom)*FS/(4*np.pi*343); mix[:,0]+=y; mix[:,1]+=y
 y=resample_poly(mix,1,4,axis=0); y*=.8/max(np.max(abs(y)),1e-12); write(Path(__file__).with_name('bandoneon_inertance.wav'),48000,y.astype(np.float32))
