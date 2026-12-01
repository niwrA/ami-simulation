"""Experimental spatial renderer. Requires bandoneon_v0.py, numpy scipy numba h5py.
Set SOFA to a local MIT KEMAR normal pinna SOFA file. Fixed poses; approximate
near-field correction, not measured distance-dependent HRTFs. SI units.
"""
import os, itertools
from pathlib import Path
import numpy as np
import h5py
from scipy.signal import resample_poly, fftconvolve
from scipy.io.wavfile import write
from bandoneon_v0 import reed, FS
ROOT=Path(__file__).parent
SR=48000; C=343.; HEAD=np.array([2.,2.5,1.25]); ROOM=np.array([4.,5.,2.6])
with h5py.File(os.environ.get('SOFA','/usr/share/libmysofa/MIT_KEMAR_normal_pinna.sofa')) as f:
    pos=f['SourcePosition'][:]; hr=resample_poly(f['Data.IR'][:],160,147,axis=-1)
a,e=np.deg2rad(pos[:,:2]).T
unit=np.stack([np.cos(e)*np.cos(a),np.cos(e)*np.sin(a),np.sin(e)],axis=1)
def kernel(src,yaw,mode):
    n=SR*2; ir=np.zeros((n,2)); theta=np.deg2rad(yaw)
    front=np.array([np.sin(theta),np.cos(theta),0]); left=np.array([-np.cos(theta),np.sin(theta),0]); up=np.array([0,0,1.]); ears=np.array([HEAD+.0875*left,HEAD-.0875*left])
    order=0 if mode=='free' else (5 if mode=='dry' else 16)
    # Assumed energy absorption, broadband. Image sources in shoebox room.
    alpha=np.array([.45,.45,.5]) if mode=='dry' else np.array([.07,.07,.07])
    for idx in itertools.product(range(-order,order+1),repeat=3):
        if sum(abs(i) for i in idx)>order: continue
        j=np.array(idx); image=j*ROOM+np.where(j%2==0,src,ROOM-src)
        # For odd j, image formula gives (j+1)*L-src; even j gives j*L+src.
        d=image-HEAD; r=np.linalg.norm(d); u=d/r
        local=np.array([u@front,u@left,u@up]); k=np.argmax(unit@local)
        gain=np.prod((1-alpha)**(abs(j)/2))/r
        # Correct relative ear distance versus plane-wave geometry; HRTF already contains ITD.
        for ear in range(2):
            re=np.linalg.norm(image-ears[ear]); plane=r-u@(ears[ear]-HEAD)
            delay=(r+re-plane)/C*SR
            # Remove dataset common onset (approx 0.3 ms) only via shared timing convention: retain HRIR delay.
            i=int(delay); frac=delay-i; h=hr[k,ear]*gain*r/re
            if i+len(h)+1<n:
                ir[i:i+len(h),ear]+=h*(1-frac); ir[i+1:i+len(h)+1,ear]+=h*frac
    return ir

def main():
    t=np.arange(int(FS*7))/FS
    events=[(.15,1.35,220,-.22,500),(1.6,2.85,329.63,.22,650),(3.1,4.35,261.63,.22,750),(4.55,6.65,130.81,-.24,650),(4.55,6.65,329.63,.24,650),(4.55,6.65,392,.18,650)]
    outputs={k:np.zeros((SR*9,2)) for k in ['free','dry','concrete','turned']}
    mono=np.zeros(SR*9)
    for start,end,f,xpos,peak in events:
        s=t-start; p=peak*np.clip(s/.15,0,1)*np.clip((end-t)/.12,0,1)*(1+.12*np.sin(2*np.pi*3*t))
        for ratio in [1,2]:
            m,_=reed(p,f*ratio); signal=resample_poly(np.gradient(m)*FS/(4*np.pi*C),1,4)
            src=np.array([2+xpos,2.8,.75+(ratio-1)*.025]); r=np.linalg.norm(src-HEAD); delay=round(r/C*SR)
            mono[delay:delay+len(signal)]+=signal/r
            for key,output in outputs.items():
                ir=kernel(src,45 if key=='turned' else 0,'dry' if key=='turned' else key)
                for ear in range(2):
                    y=fftconvolve(signal,ir[:,ear]); output[:len(y),ear]+=y
    outputs['mono']=np.stack([mono,mono],axis=1)
    gain=.85/max(np.max(np.abs(v)) for v in outputs.values())
    for k,v in outputs.items():
        y=v*gain; write(ROOT/f'bandoneon_{k}.wav',SR,y.astype(np.float32)); print(k,'peak',np.max(abs(y)),'rms',np.sqrt(np.mean(y*y)))
if __name__=='__main__': main()
