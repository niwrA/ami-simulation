from pathlib import Path
import numpy as np,csv
from scipy.io.wavfile import read
from scipy.signal import find_peaks
root=Path(__file__).parent
rows=[]
for path in sorted(root.parent.glob('bandoneon_ref_*.wav')):
 fs,x=read(path); x=x.astype(float); x=x.mean(axis=1) if x.ndim==2 else x
 x=x[len(x)//4:3*len(x)//4];w=np.hanning(len(x));n=2**18;z=abs(np.fft.rfft(x*w,n));hz=np.fft.rfftfreq(n,1/fs);ids=np.flatnonzero((hz>70)&(hz<1000));j=ids[np.argmax(z[ids])];q=np.log(np.maximum(z[j-1:j+2],1e-30));d=.5*(q[0]-q[2])/(q[0]-2*q[1]+q[2]);f=(j+d)*fs/n
 levels=[];freqs=[]
 for h in range(1,9):
  ids=np.flatnonzero(abs(hz-h*f)<max(5,.005*h*f));k=ids[np.argmax(z[ids])];levels.append(20*np.log10(max(z[k],1e-30)/z[j]));freqs.append(hz[k])
 peaks,_=find_peaks(z);peaks=peaks[(hz[peaks]>70)&(hz[peaks]<1500)];peaks=peaks[np.argsort(z[peaks])[-6:][::-1]]
 rows.append([path.name,fs,len(x)/fs,f,*levels]);print(path.name,f,np.round(levels,1),np.round(hz[peaks],1),flush=True)
with open(root/'reference_features.csv','w') as f:w=csv.writer(f);w.writerow(['file','sample_rate','analysis_seconds','dominant_peak_hz',*[f'h{i}_relative_db' for i in range(1,9)]]);w.writerows(rows)
