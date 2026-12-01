"""Distributed quasi-1D slit flow / cantilever model, NOT full CFD.
Each strip has independent unsteady volume flux, viscous resistance and jet loss.
Geometry and pressure loading are uncalibrated. SI units.
"""
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from numba import njit
from pathlib import Path
ROOT=Path(__file__).parent
@njit
def solve(p,f,fs,n):
 rho=1.2; mu=1.81e-5; E=200e9; steel=7800.; w=.003; h=.00022; dt=1/fs
 L=np.sqrt(1.875104**2/(2*np.pi*f)*h*np.sqrt(E/(12*steel)))
 s=(np.arange(n)+.5)/n; b=1.875104; sig=(np.cosh(b)+np.cos(b))/(np.sinh(b)+np.sin(b)); phi=(np.cosh(b*s)-np.cos(b*s)-sig*(np.sinh(b*s)-np.sin(b*s)))/2
 dx=L/n; m=steel*w*h*dx*np.sum(phi**2); k=m*(2*np.pi*f)**2; c=m*2*np.pi*f/100
 # Each side slit plus the tip slit, represented by extra width in the last strip.
 widths=np.full(n,2*dx); widths[-1]+=w
 q=np.zeros(n); x=0.; v=0.; mom=np.zeros(len(p)); xx=mom.copy(); vol=mom.copy()
 for i in range(len(p)):
  force=0.; momentum=0.; flow=0.
  for j in range(n):
   # Slot opening from local bending; clearance remains when reed crosses plate.
   g=np.sqrt((35e-6)**2+(phi[j]*(.00025+x))**2)
   A=widths[j]*g; ell=.004; cd=.75
   inert=rho*ell/A; resistance=12*mu*h/(widths[j]*g**3); loss=rho/(2*(cd*A)**2)
   z=q[j]+dt*p[i]/inert; linear=1+dt*resistance/inert; quad=dt*loss/inert
   q[j]=2*z/(linear+np.sqrt(linear*linear+4*quad*z))
   jet=q[j]/(cd*A)
   # Approximate mean pressure loading; not a resolved pressure field.
   force-=.32*w*dx*phi[j]*.5*rho*jet*jet
   momentum+=rho*q[j]*jet; flow+=q[j]
  v=(v+dt*(force-k*x)/m)/(1+dt*c/m); x+=dt*v
  mom[i]=momentum; xx[i]=x; vol[i]=flow
 return mom,xx,vol

def main():
 fs=96000; t=np.arange(fs*7)/fs; mix=np.zeros(len(t)); rows=[]
 for start,peak in [(0.15,250),(1.6,450),(3.05,700),(4.5,900)]:
  s=t-start; p=peak*np.clip(s/.15,0,1)*np.clip((1.2-s)/.12,0,1)
  for ratio in [1,2]:
   f=369.994*ratio; active=(s>=0)&(s<1.4); mom,x,q=solve(p[active],f,fs,16); yy=np.gradient(mom)*fs/(4*np.pi*343); y=np.zeros(len(t)); y[active]=yy; mix+=y; xfull=np.zeros(len(t)); xfull[active]=x; x=xfull
   mask=(s>.5)&(s<.9); sig=y[mask]; freq=np.fft.rfftfreq(len(sig),1/fs); spec=abs(np.fft.rfft(sig*np.hanning(len(sig)))); pk=freq[np.argmax(spec[1:])+1]; row=(peak,ratio,pk,np.std(x[mask])*1e6,np.max(abs(x))*1e6,np.sqrt(np.mean(sig**2))); rows.append(row); print(row,flush=True)
 y=resample_poly(mix,1,2); y*=.8/max(np.max(abs(y)),1e-12); write(ROOT/'bandoneon_v03.wav',48000,y.astype(np.float32)); np.savetxt(ROOT/'bandoneon_v03_metrics.csv',rows,delimiter=',',header='pressure_Pa,octave_ratio,dominant_Hz,reed_rms_um,reed_peak_um,source_rms',comments='')
if __name__=='__main__': main()
