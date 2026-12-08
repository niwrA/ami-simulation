"""Compare harmonic-band power, and bound achievable high harmonic share from constant source weights."""
import experiment as e
import numpy as np,pandas as pd
from scipy.linalg import eigvalsh
from scipy.io.wavfile import read,write
from scipy.signal import resample_poly
# Reopen original stereo recording; use same spectral peak method as model.
fs,x=read('/mnt/data/real_reference_5611_5612/5612.wav');rows=[]
for ch in [0,1]:
 for start in np.arange(7.5,9.626,.125):
  a=x[round(start*fs):round((start+.25)*fs),ch].astype(float)
  # jointly estimate D2 periodic spacing from strong even partials
  hz=np.fft.rfftfreq(2**17,1/fs);z=np.abs(np.fft.rfft((a-a.mean())*np.hanning(len(a)),2**17));ff=np.arange(72,75,.025);f0=ff[np.argmax(sum(np.interp(ff*k,hz,z)**2 for k in [2,4,6,10,14,22]))]
  h,p=e.spectrum(a,fs,f0);r=dict(channel=ch,start_s=start,f0_Hz=f0,H8_24_pct=p[7:].sum())
  for i in range(24):r[f'H{i+1}_dB']=h[i];r[f'H{i+1}_pct']=p[i]
  rows.append(r)
pd.DataFrame(rows).to_csv(e.out/'real_reanalysis.csv',index=False)
rows=[]
for variant in ['reference','aperture_sharp','gap_half']:
 r,y,result,_=e.case(38,800,variant);mom,xx,q,dp,pow=result;fs=e.FS;sl=slice(round(.85*fs),round(1.28*fs));f0=r['f0_Hz'];
 a=resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343),1,4);b=resample_poly(.35*1.2*np.gradient(q)*fs/(4*np.pi),1,4)
 # Common complex Fourier projection at each estimated harmonic frequency.
 v=np.stack([a[round(.85*e.SR):round(1.28*e.SR)],b[round(.85*e.SR):round(1.28*e.SR)]],axis=1);v-=v.mean(axis=0);t=np.arange(len(v))/e.SR
 H=(np.exp(-2j*np.pi*f0*np.arange(1,25)[:,None]*t[None,:])@(v*np.hanning(len(t))[:,None]))
 T=(H.conj().T@H).real;U=(H[7:].conj().T@H[7:]).real
 best=100*eigvalsh(U,T)[-1]
 mix=np.array([1.,1.]);actual=100*(mix@U@mix)/(mix@T@mix)
 rows.append(dict(variant=variant,f0_Hz=f0,jet_high_pct=100*U[0,0]/T[0,0],volume_high_pct=100*U[1,1]/T[1,1],current_mix_high_pct=actual,max_any_real_constant_mix_high_pct=best,jet_to_volume_harmonic_rms_dB=10*np.log10(T[0,0]/T[1,1])))
 # fixed gain component render, no normalization, not production variants
 write(e.out/f'D2_{variant}_jet_only.wav',e.SR,(e.GAIN*a).astype('float32'));write(e.out/f'D2_{variant}_volume_only.wav',e.SR,(e.GAIN*b).astype('float32'))
pd.DataFrame(rows).to_csv(e.out/'source_audit.csv',index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False),flush=True)
