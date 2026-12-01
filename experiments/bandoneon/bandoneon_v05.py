"""Diagnostic coherent source combination, not CFD or calibrated external radiation.
Requires bandoneon_v04.py alongside this file. No independent normalization.
"""
from bandoneon_v04 import solve
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from pathlib import Path
root=Path(__file__).parent
fs=192000; sr=48000
t=np.arange(fs*10)/fs
p=900*np.sin(np.pi*np.clip((t-.3)/8.8,0,1))**2
D=np.zeros(len(t)); M=D.copy()
for ratio in (1,2):
    mom,x,q,dp,qo=solve(p,369.994*ratio,fs,16,True)
    D+=np.gradient(mom)*fs/(4*np.pi*343)
    M+=1.2*np.gradient(qo)*fs/(4*np.pi)
D=resample_poly(D,1,4); M=resample_poly(M,1,4)
# Assumed compact source convention, positive dipole along outlet axis.
# The outlet is assumed 2 cm downstream; observer far enough for plane projection.
# This is a diagnostic approximation: internal dipole transmission is unknown.
variants={'dipole':D,'outlet':M}
for angle in (0,60,90,180):
    c=np.cos(np.deg2rad(angle)); idx=np.arange(len(D)); delay=.02*c/343*sr
    # Common absolute travel time omitted; relative outlet arrival advanced on axis.
    shifted=np.interp(idx+delay,idx,M,left=0,right=0)
    variants[f'angle{angle}']=c*D+shifted
# Include an explicitly hypothetical equal-RMS comparison, not a physical prediction.
rms=lambda a: np.sqrt(np.mean(a*a))
variants['equal_rms_test']=D+M*rms(D)/rms(M)
gain=.85/max(np.max(np.abs(y)) for y in variants.values())
for name,y in variants.items():
    assert np.isfinite(y).all()
    write(root/f'bandoneon_v05_{name}.wav',sr,(gain*y).astype(np.float32))
    print(name, 'rms',rms(y),'peak',np.max(abs(y)),flush=True)
print('M/D dB',20*np.log10(rms(M)/rms(D)), 'correlation',np.corrcoef(M,D)[0,1], 'gain',gain,flush=True)
