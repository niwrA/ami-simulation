"""Harmonic band and modulation diagnostics from the rendered audio."""
import depth as d
import pandas as pd,numpy as np
from scipy.io.wavfile import read
p=pd.read_csv(d.OUT/'depth.csv');rows=[]
for (h,n,pr),g in p.groupby(['hand','midi','pressure_pa']):
 fs,y=read(d.OUT/f'{h}_{n}_{pr}_steps.wav'); f=440*2**((n-69)/12)
 for i,(_,r) in enumerate(g.iterrows()):
  a=int(((i+1)*.65-.24)*fs);b=int(((i+1)*.65-.04)*fs);z=y[a:b];v=abs(np.fft.rfft(z*np.hanning(len(z))));hz=np.fft.rfftfreq(len(z),1/fs);power=np.array([np.sum(v[abs(hz-k*f)<max(12,k*f*.03)]**2) for k in range(1,5)]);rels=10*np.log10(np.maximum(power[1:],1e-30)/max(power[0],1e-30)) if r.rms>1e-4 else [np.nan]*3
  rows.append(dict(hand=h,midi=n,pressure_pa=pr,phase=r.phase,depth_mm=r.depth_mm,h2_db=rels[0],h3_db=rels[1],h4_db=rels[2]))
d.csvsave('harmonics.csv',rows)
fs,y=read(d.OUT/'right_67_mod.wav');z=y[2*fs:5*fs].reshape(-1,fs//100);r=np.sqrt(np.mean(z*z,axis=1));t=(np.arange(len(r))+.5)/100;sel=t>.4;r=r[sel];t=t[sel];a=2*abs(np.mean((r-r.mean())*np.exp(-2j*np.pi*4*t)));d.csvsave('modulation.csv',[dict(mean_rms=float(r.mean()),four_hz_amplitude=a,relative_modulation=a/r.mean(),p10=np.percentile(r,10),p90=np.percentile(r,90))])
