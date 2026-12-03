import numpy as np
from scipy.io import wavfile
from scipy import signal,ndimage
import csv,sys
from pathlib import Path
out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
fs,x=wavfile.read(sys.argv[1]); x=x.astype(float)/32768
n=4096; hop=220; f,t,z=signal.stft(x.mean(1),fs,nperseg=n,noverlap=n-hop); a=np.abs(z)
# select sustained strong spectral components within windows and look for periodic amplitude modulation
rows=[]
for start in np.arange(2, len(x)/fs-3,1):
 mask=(t>=start)&(t<start+3); aa=a[:,mask]; freq=f[(f>=180)&(f<=2400)]; spec=np.mean(aa,axis=1); peaks,_=signal.find_peaks(spec); peaks=[i for i in peaks if 180<=f[i]<=2400]; peaks=sorted(peaks,key=lambda i:spec[i],reverse=True)[:6]
 for i in peaks:
  band=aa[i-1:i+2]; env=np.sqrt(np.sum(band**2,axis=0)); med=np.median(env)
  if med<.00015 or np.quantile(env,.1)<med*.45: continue
  e=signal.detrend(env)/med; mf,mp=signal.periodogram(e,fs=fs/hop,window='hann'); k=np.where((mf>=3)&(mf<=9))[0]; j=k[np.argmax(mp[k])]; total=np.sum(mp[(mf>=1)&(mf<=15)]); frac=mp[j]/max(total,1e-20); amp=np.sqrt(2*np.sum(mp[max(j-1,0):j+2])*(mf[1]-mf[0]));
  rows.append((start, f[i],mf[j],amp,frac,med))
rows.sort(key=lambda r:r[3]*r[4],reverse=True)
with open(out/'am_candidates.csv','w') as w:
 wr=csv.writer(w);wr.writerow(['start_s','spectral_peak_hz','am_hz','relative_am_peak','spectral_fraction','median_band_amplitude']);wr.writerows(rows)
print(*rows[:25],sep='\n');print('stereo correlation',np.corrcoef(x.T)[0,1], 'rms', np.sqrt(np.mean(x*x,axis=0)))
