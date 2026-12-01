"""Exploratory lumped free-reed model; NOT validated CFD or Ricot reproduction.
SI units. Run: pip install numpy scipy numba; python bandoneon_v0.py
"""
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from numba import njit
from pathlib import Path
FS=192000
@njit
def reed(p,f):
    dt=1/FS; rho=1.2; E=200e9; steel=7800.; w=0.003; h=0.00022
    L=np.sqrt(1.875104**2/(2*np.pi*f)*h*np.sqrt(E/(12*steel)))
    m=.236*steel*w*h*L; k=m*(2*np.pi*f)**2; c=m*2*np.pi*f/100
    a=35e-6; g=0.00018; tau=0.00010; cd=.65
    x=1e-8; v=0.; q=0.; out=np.zeros(len(p)); xx=np.zeros(len(p))
    # Assumed delayed closing load from jet flow: phenomenological closure.
    for i in range(len(p)):
        P=p[i]; U=np.sqrt(2*P/rho); A=2*L*np.sqrt(a*a+x*x)+w*np.sqrt(a*a+x*x)
        # Rest offset produces blown-closed geometry and a nonzero slope.
        A=(2*L+w)*np.sqrt(a*a+(g+x)**2)
        target=cd*A*U
        q+=(target-q)*min(dt/tau,1.)
        force=-.16*P*w*L*q/(cd*(2*L+w)*g*U+1e-12)
        # geometric hardening bounds high-amplitude excursions
        acc=(force-c*v-k*x-k*x*x*x/(.00055**2))/m
        v+=dt*acc; x+=dt*v
        out[i]=rho*q*U; xx[i]=x
    return out,xx

def main():
    t=np.arange(int(FS*7))/FS; mix=np.zeros((len(t),2));
    # Original test sequence; each event pressure is prescribed, not shared solved.
    events=[(0.15,1.35,220,-.22,500),(1.6,2.85,329.63,.22,650),(3.1,4.35,261.63,.22,750),(4.55,6.65,130.81,-.24,650),(4.55,6.65,329.63,.24,650),(4.55,6.65,392,.18,650)]
    for start,end,f,xpos,peak in events:
        s=t-start; dur=end-start
        p=peak*np.clip(s/.15,0,1)*np.clip((dur-s)/.12,0,1)
        p*=1+.12*np.sin(2*np.pi*3*t)
        for ratio in [1,2]:
            momentum,x=reed(p,f*ratio)
            # compact dipole far-field term, directional factor omitted in this test
            src=np.gradient(momentum)*FS/(4*np.pi*343)
            print(f*ratio, 'max displacement um',np.max(np.abs(x))*1e6,'steady std',np.std(x[(s>.5)&(s<.9)])*1e6)
            for j,ear in enumerate([-.09,.09]):
                r=np.sqrt((xpos-ear)**2+.75**2); delay=r/343*FS
                mix[:,j]+=np.interp(np.arange(len(t))-delay,np.arange(len(t)),src,left=0,right=0)/r
    y=resample_poly(mix,1,4,axis=0); y-=y.mean(axis=0); y*=.8/max(np.max(np.abs(y)),1e-12)
    write(Path(__file__).with_name('bandoneon_v0.wav'),48000,y.astype(np.float32))
if __name__=='__main__':main()
