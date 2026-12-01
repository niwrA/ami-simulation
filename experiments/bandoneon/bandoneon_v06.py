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
def solve(p,f,fs,n,chamber,plate):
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
   zedge=abs(phi[j]*(.00025+x))
   # Distance between reed and plate corners; overlap maintains narrow slit.
   # plate is a hypothetical thickness; zero selects original geometry.
   if plate>0:
    overlap=max(0.,min(plate,h,(plate+h)/2-zedge))
    separation=max(0.,zedge-(plate+h)/2)
    g=np.sqrt((35e-6)**2+separation**2)
    viscous_length=max(35e-6,overlap)
   else:
    g=np.sqrt((35e-6)**2+zedge**2)
    viscous_length=h
   A=widths[j]*g; ell=.004; cd=.75
   inert=rho*ell/A; resistance=12*mu*viscous_length/(widths[j]*g**3); loss=rho/(2*(cd*A)**2)
   z=q[j]+dt*pressure/inert; linear=1+dt*resistance/inert; quad=dt*loss/inert
   q[j]=2*z/(linear+np.sqrt(linear*linear+4*quad*abs(z)))
   jet=q[j]/(cd*A)
   force-=.32*w*dx*phi[j]*.5*rho*jet*abs(jet)
   momentum+=rho*q[j]*abs(jet); flow+=q[j]
  v=(v+dt*(force-k*x)/m)/(1+dt*c/m); x+=dt*v
  mom[i]=momentum; xx[i]=x; vol[i]=flow; dpout[i]=pressure; exitflow[i]=qo if chamber else flow
 return mom,xx,vol,dpout,exitflow


def main():
 import subprocess
 fs=192000; sr=48000; t=np.arange(fs*10)/fs
 p=900*np.sin(np.pi*np.clip((t-.3)/8.8,0,1))**2
 rms=lambda y:np.sqrt(np.mean(y*y))
 outputs=[]; rows=[]; balance=None
 for plate in [0.,.0003,.0006]:
  D=np.zeros(len(t)); M=D.copy()
  for ratio in [1,2]:
   mom,x,q,dp,qo=solve(p,369.994*ratio,fs,16,True,plate)
   D+=np.gradient(mom)*fs/(4*np.pi*343); M+=1.2*np.gradient(qo)*fs/(4*np.pi)
   print('plate',plate,'reed',ratio,'peak displacement',max(abs(x)),flush=True)
  D=resample_poly(D,1,4); M=resample_poly(M,1,4)
  if balance is None: balance=rms(D)/rms(M)
  y=D+balance*M; outputs.append(y)
  for sec in range(2,9):
   a=y[int((sec-.1)*sr):int((sec+.1)*sr)]; spec=abs(np.fft.rfft(a*np.hanning(len(a))))**2; freq=np.fft.rfftfreq(len(a),1/sr)
   rows.append([plate*1000,sec,rms(a),100*sum(spec[freq>4000])/max(sum(spec),1e-30)])
 gain=.85/max(max(abs(y)) for y in outputs)
 for name,y in zip(['control','plate03','plate06'],outputs):
  path=ROOT/f'bandoneon_v06_{name}.wav'; write(path,sr,(gain*y).astype(np.float32)); subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(path),'-b:a','192k',str(path.with_suffix('.mp3'))],check=True)
 np.savetxt(ROOT/'bandoneon_v06_metrics.csv',rows,delimiter=',',header='plate_mm,time_s,rms_raw,energy_above_4khz_percent',comments='')
 print('balance',balance,'gain',gain,flush=True)
if __name__=='__main__':main()
