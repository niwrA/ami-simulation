"""Energy audit and reciprocal pressure loading experiment, based on v0.7.
Not CFD. Pressure load and displaced volume use the same modal area, so their
continuous-time power terms cancel. Retains the old empirical jet force.
"""
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from numba import njit
from pathlib import Path
import subprocess,csv
ROOT=Path(__file__).parent
@njit
def solve(p,f,fs,n,h,reciprocal):
 rho=1.2; mu=1.81e-5; E=200e9; steel=7800.; w=.003; dt=1/fs
 L=np.sqrt(1.875104**2/(2*np.pi*f)*h*np.sqrt(E/(12*steel)))
 s=(np.arange(n)+.5)/n; b=1.875104; sig=(np.cosh(b)+np.cos(b))/(np.sinh(b)+np.sin(b)); phi=(np.cosh(b*s)-np.cos(b*s)-sig*(np.sinh(b*s)-np.sin(b*s)))/2
 dx=L/n; m=steel*w*h*dx*np.sum(phi**2); k=m*(2*np.pi*f)**2; c=m*2*np.pi*f/100; modal_area=w*dx*np.sum(phi)
 widths=np.full(n,2*dx); widths[-1]+=w
 q=np.zeros(n); x=0.; v=0.; mom=np.zeros(len(p)); xx=mom.copy(); vol=mom.copy(); dpout=mom.copy(); exitflow=mom.copy(); works=np.zeros((len(p),5))
 C=15e-6/(rho*343**2); I=rho*.008/60e-6; R=2e5
 pu=0.; pd=0.; qi=0.; qo=0.; flow=0.
 a=dt/C; beta=dt/I; d=1+dt*R/I+a*beta
 # x positive moves against upstream pressure, so swept flow is -area*v
 for i in range(len(p)):
  swept=-modal_area*v if reciprocal else 0.
  total=flow+swept
  qi=(qi+beta*(p[i]-pu+a*total))/d
  qo=(qo+beta*(pd+a*total))/d
  pu+=a*(qi-total); pd+=a*(total-qo)
  pressure=pu-pd
  force=0.; momentum=0.; flow=0.
  for j in range(n):
   z=phi[j]*(.00025+x); gap=35e-6+65e-6*s[j]
   if j==n-1: gap=(2*dx*gap+w*150e-6)/(2*dx+w)
   overlap=max(0.,min(0.,z+h)-max(-.0025,z)); separation=max(0.,z,-.0025-z-h)
   g=np.sqrt(gap**2+separation**2); viscous_length=max(gap,overlap)
   A=widths[j]*g; ell=.004; cd=.75
   inert=rho*ell/A; resistance=12*mu*viscous_length/(widths[j]*g**3); loss=rho/(2*(cd*A)**2)
   z=q[j]+dt*pressure/inert; linear=1+dt*resistance/inert; quad=dt*loss/inert
   q[j]=2*z/(linear+np.sqrt(linear*linear+4*quad*abs(z)))
   jet=q[j]/(cd*A); force-=.32*w*dx*phi[j]*.5*rho*jet*abs(jet)
   momentum+=rho*q[j]*abs(jet); flow+=q[j]
  fp=-modal_area*pressure if reciprocal else 0.
  oldv=v; oldx=x
  v=(v+dt*(force+fp-k*x)/m)/(1+dt*c/m); x+=dt*v
  displacement=x-oldx
  works[i,0]=force*displacement; works[i,1]=fp*displacement; works[i,2]=c*v*v*dt
  works[i,3]=.5*m*v*v+.5*k*x*x; works[i,4]=p[i]*qi*dt
  mom[i]=momentum; xx[i]=x; vol[i]=flow; dpout[i]=pressure; exitflow[i]=qo
 return mom,xx,vol,dpout,exitflow,works,L

def main():
 fs=96000; sr=48000; t=np.arange(fs*10)/fs; p=900*np.sin(np.pi*np.clip((t-.3)/8.8,0,1))**2
 rms=lambda y:np.sqrt(np.mean(y*y)); outputs=[]; rows=[]; balance=None
 for name,h,rec in [('treble_control',.00022,False),('treble_coupled',.00022,True),('basslike_control',.0005,False),('basslike_coupled',.0005,True)]:
  D=np.zeros(len(t)); M=D.copy()
  for ratio in [1,2]:
   mom,x,q,dp,qo,W,L=solve(p,369.994*ratio,fs,16,h,rec)
   D+=np.gradient(mom)*fs/(4*np.pi*343); M+=1.2*np.gradient(qo)*fs/(4*np.pi)
   assert np.isfinite(W).all() and np.isfinite(x).all()
   for sec in range(2,9):
    sl=slice(int((sec-.1)*fs),int((sec+.1)*fs)); a=W[sl]; sums=a[:,[0,1,2,4]].sum(axis=0)/.2
    rows.append([name,ratio,sec,L*1000,np.std(x[sl])*1e6,*sums,a[-1,3]-a[0,3]])
   print(name,ratio,'peak mm',max(abs(x))*1000,'jet/pressure/damping work J',W[:,:3].sum(axis=0),flush=True)
  D=resample_poly(D,1,2); M=resample_poly(M,1,2)
  if balance is None: balance=rms(D)/rms(M)
  y=D+balance*M; outputs.append((name,y))
 gain=.85/max(max(abs(y)) for _,y in outputs)
 for name,y in outputs:
  path=ROOT/f'bandoneon_v08_{name}.wav'; write(path,sr,(gain*y).astype(np.float32)); subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(path),'-b:a','192k',str(path.with_suffix('.mp3'))],check=True)
  print(name,'rms',rms(y)*gain,flush=True)
 with open(ROOT/'bandoneon_v08_energy.csv','w',newline='') as f:
  w=csv.writer(f); w.writerow(['case','reed_ratio','time_s','length_mm','oscillation_rms_um','jet_power_W','pressure_power_W','mechanical_dissipation_W','bellows_input_power_W','change_mechanical_energy_J']); w.writerows(rows)
 print('balance',balance,'gain',gain,flush=True)
if __name__=='__main__':main()
