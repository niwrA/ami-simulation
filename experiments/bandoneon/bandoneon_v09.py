import numpy as np
from scipy.io.wavfile import read,write
from pathlib import Path
import subprocess
root=Path(__file__).parent
sr,y=read(root/'bandoneon_v08_treble_coupled.wav'); y=y.astype(float)
n=2**int(np.ceil(np.log2(len(y)+sr))); f=np.fft.rfftfreq(n,1/sr); w=2*np.pi*f; k=w/343; a=np.sqrt(60e-6/np.pi)
# One-way plane-wave duct transfer; hypothetical geometry, not feedback.
alpha=(1+.4/np.sqrt(.71))*np.sqrt(w*1.81e-5/(2*1.2))/(a*343)
gamma=alpha+1j*k; zr=(k*a)**2/4+1j*.61*k*a
out={'control':y}; blend=np.clip((5000-f)/2000,0,1)
for L in [.045,.085,.12]:
 H=1/(np.cosh(gamma*L)+zr*np.sinh(gamma*L)); H=1+(H-1)*blend
 out[f'duct{int(L*1000)}']=np.fft.irfft(np.fft.rfft(y,n)*H,n)[:len(y)]
gain=.85/max(np.max(abs(v)) for v in out.values())
for name,v in out.items():
 p=root/f'bandoneon_v09_{name}.wav'; write(p,sr,(v*gain).astype('float32')); subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(p),'-b:a','192k',str(p.with_suffix('.mp3'))],check=True)
 print(name, np.sqrt(np.mean(v*v))*gain, np.isfinite(v).all())
