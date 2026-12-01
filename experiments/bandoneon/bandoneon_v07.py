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
def solve(p,f,fs,n,chamber,plate,taper,tip,h=.00022):
 rho=1.2; mu=1.81e-5; E=200e9; steel=7800.; w=.003; dt=1/fs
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
   z=phi[j]*(.00025+x)
   zedge=abs(z)
   gap=35e-6+taper*s[j]
   if j==n-1: gap=(2*dx*gap+w*tip)/(2*dx+w)
   # Distance between reed and plate corners; overlap maintains narrow slit.
   # plate is a hypothetical thickness; zero selects original geometry.
   if plate>0:
    # Plate spans [-plate,0]; tongue spans [z,z+h], resting above face.
    overlap=max(0.,min(0.,z+h)-max(-plate,z))
    separation=max(0.,z,-plate-z-h)
    g=np.sqrt(gap**2+separation**2)
    viscous_length=max(gap,overlap)
   else:
    g=np.sqrt(gap**2+zedge**2)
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
 import subprocess,csv
 fs=96000; sr=48000; t=np.arange(fs*10)/fs
 p=900*np.sin(np.pi*np.clip((t-.3)/8.8,0,1))**2
 rms=lambda y:np.sqrt(np.mean(y*y))
 outputs=[]; rows=[]; balance=None
 for name,plate,taper,tip,h in [('control',0,0,35e-6,.00022),('face25',.0025,0,35e-6,.00022),('taper25',.0025,65e-6,150e-6,.00022),('taper35',.0035,65e-6,150e-6,.00022),('thick_tongue',.0025,65e-6,150e-6,.0005)]:
  D=np.zeros(len(t)); M=D.copy(); states=[]
  for ratio in [1,2]:
   mom,x,q,dp,qo=solve(p,369.994*ratio,fs,16,True,plate,taper,tip,h)
   D+=np.gradient(mom)*fs/(4*np.pi*343); M+=1.2*np.gradient(qo)*fs/(4*np.pi); states.append(x)
   print(name,ratio,'peak um',max(abs(x))*1e6,flush=True)
  D=resample_poly(D,1,2); M=resample_poly(M,1,2)
  if balance is None: balance=rms(D)/rms(M)
  y=D+balance*M; outputs.append((name,y))
  for sec in range(2,9):
   a=y[int((sec-.1)*sr):int((sec+.1)*sr)]; spec=abs(np.fft.rfft(a*np.hanning(len(a))))**2; freq=np.fft.rfftfreq(len(a),1/sr)
   xx=[np.std(x[int((sec-.1)*fs):int((sec+.1)*fs)])*1e6 for x in states]
   rows.append([name,sec,rms(a),100*sum(spec[freq>4000])/max(sum(spec),1e-30),*xx])
 gain=.85/max(max(abs(y)) for _,y in outputs)
 for name,y in outputs:
  path=ROOT/f'bandoneon_v07_{name}.wav'; write(path,sr,(gain*y).astype(np.float32)); subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(path),'-b:a','192k',str(path.with_suffix('.mp3'))],check=True)
 with open(ROOT/'bandoneon_v07_metrics.csv','w',newline='') as f:
  w=csv.writer(f); w.writerow(['case','time_s','rms_raw','energy_above_4khz_percent','lower_osc_rms_um','upper_osc_rms_um']); w.writerows(rows)
 print('balance',balance,'gain',gain,flush=True)
if __name__=='__main__':main()
