"""Independent waveform and held-out spectral audit; args v95 archive and results dir."""
import sys,zipfile
from pathlib import Path
import numpy as np,pandas as pd
from scipy.io.wavfile import read,write
from scipy.signal import lfilter
out=Path(sys.argv[2]); cols=[f'H{i}_dB' for i in range(1,25)]
with zipfile.ZipFile(sys.argv[1]) as z:real=pd.read_csv(z.open('real_reanalysis.csv'))
tar=np.array([real[(real.channel==ch)&(real.start_s>=8.625)][cols].median().to_numpy() for ch in [0,1]])
for file in ['metrics.csv','shunt_metrics.csv']:
 x=pd.read_csv(out/file)
 for a in ['direct','transmitted']:
  x[a+'_heldout_error_dB']=[np.sqrt(np.mean((r[[a+'_'+k for k in cols]].to_numpy(float)-tar)**2,axis=1)).mean() if r.midi==38 and r[a+'_rms_dBFS']>-80 else np.nan for _,r in x.iterrows()]
 x.to_csv(out/file,index=False)
x=pd.read_csv(out/'metrics.csv');s=pd.read_csv(out/'shunt_metrics.csv')
fs,y=read(out/'left_38_comparison.wav');rows=[];parts=[]
for j,p in enumerate([200,500,800]):
 a0=round(j*7.5*fs);clips=[y[a0+round(k*1.75*fs):a0+round((k*1.75+1.5)*fs)] for k in range(4)]
 rate,sh=read(out/f'shunt_left_38_{p}_10.wav');assert rate==fs
 for label,a in zip(['reference','postfilter','series_direct','series_transmitted','shunt'],clips+[sh]):
  a=a.astype(float);late=a[round(.85*fs):round(1.28*fs)];rms=late.std();row=dict(pressure_Pa=p,case=label,rms_dBFS=20*np.log10(max(rms,1e-30)))
  if rms>1e-4:
   data=s if label=='shunt' else x;q=10 if label in ['shunt','series_direct','series_transmitted'] else 0
   f0=data[(data.midi==38)&(data.pressure_Pa==p)&(data.Q==q)&(data.fs==192000)].iloc[0].f0_Hz
   env=np.sqrt(np.maximum(lfilter(np.ones(240)/240,[1],a*a),0));# Require a 40 ms interval above half of the late-window RMS in a 20 ms RMS envelope.
   env=np.sqrt(np.maximum(lfilter(np.ones(960)/960,[1],a*a),0));good=env[round(.1*fs):round(1.28*fs)]>=.5*rms;span=round(.04*fs);cumulative=np.r_[0,np.cumsum(good)];ids=np.flatnonzero(cumulative[span:]-cumulative[:-span]==span);row['attack_persistent_half_ms']=1000*ids[0]/fs if len(ids) else np.nan
   z=abs(np.fft.rfft((late-late.mean())*np.hanning(len(late))))**2;hz=np.fft.rfftfreq(len(late),1/fs);k=np.round(hz/f0);band=(hz>=50)&(hz<=8000);mask=(k>=1)&(abs(hz-k*f0)<=12)
   row['off_harmonic_pct']=100*z[band&~mask].sum()/max(z[band].sum(),1e-30)
   n=int((len(late)-1)*f0/fs);cycles=np.interp((np.arange(n)[:,None]+np.arange(128)[None,:]/128)*fs/f0,np.arange(len(late)),late);cycles-=cycles.mean(axis=1,keepdims=True)
   v=np.sqrt(np.mean(cycles**2,axis=1));row['cycle_cv_pct']=100*v.std()/max(v.mean(),1e-30)
  rows.append(row)
 for a in [clips[0],clips[2],sh]:parts.extend([a,np.zeros(fs//4)])
 parts.append(np.zeros(fs//2))
write(out/'D2_topology_comparison.wav',fs,np.concatenate(parts).astype('float32'))
pd.DataFrame(rows).to_csv(out/'waveform_audit.csv',index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
print('max local energy residual J',max(x.energy_residual_J.max(),s.energy_residual_J.max()),'relative',max(x.energy_relative_residual.max(),s.energy_relative_residual.max()))
for path in out.glob('*.wav'):
 rate,a=read(path);assert np.isfinite(a).all() and np.max(abs(a))<1
