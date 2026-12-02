"""Geometry-only comparison; legacy pressure closure unchanged. SI units."""
from pathlib import Path
import sys,csv
import numpy as np
from scipy.linalg import eigh
from scipy.signal import resample_poly
from scipy.io.wavfile import write
ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT.parent/'v41'))
import probe
c=probe.c
E=200e9; RHO=7800.
# Retain the legacy force model, expose independently selectable slot dimensions.
src=(ROOT.parent/'v37/tuned_kernel.py').read_text().replace('shape,tuning):','shape,tuning,gap_root,gap_end):').replace('gap=35e-6+(gap_tip-35e-6)*s[j]','gap=gap_root+(gap_tip-gap_root)*s[j]').replace('w*150e-6','w*gap_end')
exec(src)

def profiled(f,w,ne=32,n=16):
    # Dimensionless beam at 20 mm, then use exact L^-2 frequency scaling.
    L=.02; le=L/ne; K=np.zeros((2*ne+2,2*ne+2)); M=K.copy()
    def thick(s):return .0005*(1-.45*np.sin(np.pi*s)**2-.15*s)
    ke=np.array([[12,6*le,-12,6*le],[6*le,4*le**2,-6*le,2*le**2],[-12,-6*le,12,-6*le],[6*le,2*le**2,-6*le,4*le**2]])
    me=np.array([[156,22*le,54,-13*le],[22*le,4*le**2,13*le,-3*le**2],[54,13*le,156,-22*le],[-13*le,-3*le**2,-22*le,4*le**2]])
    for i in range(ne):
        h=thick((i+.5)/ne); sl=slice(2*i,2*i+4);K[sl,sl]+=E*w*h**3/(12*le**3)*ke;M[sl,sl]+=RHO*w*h*le/420*me
    K=K[2:,2:];M=M[2:,2:];a,v=eigh(K,M,subset_by_index=[0,0]);v=v[:,0]/v[-2,0];factor=np.sqrt(np.sqrt(a[0])/(2*np.pi*f));s=(np.arange(n)+.5)/n;j=(s*ne).astype(int);z=s*ne-j;full=np.r_[0.,0.,v];phi=(1-3*z*z+2*z**3)*full[2*j]+le*(z-2*z*z+z**3)*full[2*j+1]+(3*z*z-2*z**3)*full[2*j+2]+le*(-z*z+z**3)*full[2*j+3]
    return L*factor,thick(s),phi,(v@M@v)*factor

def geometry(f,kind):
    L,W,H,P,M=c.a.music.uniform(f,.00022 if kind in ('legacy','clearance') else .0005)
    if kind in ('thick','profile','combined'):
        Wnew=np.clip(2.5e-3-.00032*np.log2(np.array([f,2*f])/440),.0017,.003);M*=Wnew/W;W=Wnew
    if kind in ('profile','combined'):
        for r in range(2):L[r],H[r],P[r],M[r]=profiled(f*(r+1),W[r])
    rest=np.full(2,.00025); gaps=(35e-6,100e-6,150e-6)
    if kind in ('clearance','combined'):rest=np.clip(.01*L,60e-6,250e-6);gaps=(25e-6,40e-6,75e-6)
    return L,W,H,P,M,rest,gaps

def simulate(n,kind,fs=192000):
    f=440*2**((n-69)/12);L,W,H,P,M,rest,(gr,gt,ge)=geometry(f,kind);t=np.arange(int(.95*fs))/fs;u=c.a.valve(t,[(.03,.13),(.36,.86)]);p=np.full_like(t,500.)
    mom,x,qo,dp,flows=solve_with_strategy(p,u,fs,f,L,W,H,P,M,120e-6,10e-6,gt,rest,np.zeros(2),np.zeros(2),c.a.no_extra_loss,np.ones(2),np.ones(2),gr,ge)
    y=resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)+c.b.BALANCE*1.2*np.gradient(qo)*fs/(4*np.pi),1,fs//48000);sl=slice(int(.62*fs),int(.83*fs));sd=np.std(x[:,sl],axis=1);rms=np.sqrt(np.mean(y[29760:39840]**2));return y,[n,kind,*L,*W,*rest,gr,gt,ge,*sd,rms]
if __name__=='__main__':
    rows=[];clips={k:[] for k in ['legacy','clearance','thick','profile','combined']}
    for n in [69,81,84,88,95]:
        for k in clips:
            y,m=simulate(n,k);rows.append(m);clips[k].append(y);print(n,k,m[-3:],flush=True)
    with open(ROOT/'metrics.csv','w') as f:w=csv.writer(f);w.writerow(['midi','strategy','L0_m','L1_m','W0_m','W1_m','rest0_m','rest1_m','gap_root_m','gap_tip_m','gap_end_m','sd0_m','sd1_m','rms']);w.writerows(rows)
    gain=float(np.genfromtxt(c.a.ROOT/'music_levels.csv',delimiter=',',names=True,dtype=None,encoding=None)['gain'][0]);peak=max(np.max(abs(np.concatenate(v))) for v in clips.values());gain=min(gain,.95/max(peak,1e-30));print('gain',gain,'peak',peak,flush=True)
    for k,v in clips.items():write(ROOT/f'{k}.wav',48000,(np.concatenate(v)*gain).astype(np.float32))
