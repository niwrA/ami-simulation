"""Independent comparison on time-separated measured windows; digital render checks."""
from pathlib import Path
from zipfile import ZipFile
import sys
import pandas as pd,numpy as np
from scipy.io.wavfile import read
out=Path(sys.argv[2])
with ZipFile(sys.argv[1]) as z:
 r=pd.read_csv(z.open('real_reanalysis.csv'));d=pd.read_csv(z.open('all_metrics.csv'))
cols=[f'H{i}_dB' for i in range(1,25)]
def target(x):return np.array([x[x.channel==ch][cols].median().to_numpy() for ch in [0,1]])
a=target(r[r.start_s<=8.375]);b=target(r[r.start_s>=8.625]);g=pd.read_csv(out/'transfer_grid.csv');g=g[g.pressure_Pa==800].copy()
f0={row.variant:row.f0_Hz for _,row in d[(d.midi==38)&(d.fs==192000)&(d.pressure_Pa==800)].iterrows()};spec={row.variant:row[[f'total_H{i}_dB' for i in range(1,25)]].to_numpy(float) for _,row in d[(d.midi==38)&(d.fs==192000)&(d.pressure_Pa==800)].iterrows()}
F=np.array([f0[v] for v in g.variant])[:,None]*np.arange(1,25);x=F/g.resonance_Hz.to_numpy()[:,None];H=1/(1-x*x+1j*x/g.Q.to_numpy()[:,None]);h=np.stack([spec[v] for v in g.variant])+20*np.log10(abs(H/H[:,0:1]));g['train_error_dB']=np.sqrt(np.mean((h[:,None,:]-a[None,:,:])**2,axis=-1)).mean(axis=-1);g['heldout_error_dB']=np.sqrt(np.mean((h[:,None,:]-b[None,:,:])**2,axis=-1)).mean(axis=-1)
rows=[]
for cap in [3,5,10]:
 z=g[g.Q<=cap].sort_values('train_error_dB').iloc[0].to_dict();z['Q_cap']=cap;rows.append(z)
pd.DataFrame(rows).to_csv(out/'single_cavity_heldout.csv',index=False);print(pd.DataFrame(rows)[['Q_cap','variant','high_pct','train_error_dB','heldout_error_dB']].to_string(index=False))
# independently read actually rendered paired audio and compare peak shares, not predicted grid.
fs,y=read(out/'D2_two_cavity_AB.wav');assert fs==48000
fit=pd.read_csv(out/'two_cavity_summary.csv');fit=fit[(fit.criterion=='best_training_fit')&(fit.Q_cap==10)].sort_values('train_error_dB').iloc[0]
rows=[]
for i,p in enumerate([200,500,800]):
 f=d[(d.midi==38)&(d.fs==192000)&(d.pressure_Pa==p)&(d.variant==fit.variant)].iloc[0].f0_Hz
 for name,t in [('raw',i*3.75),('filtered',i*3.75+1.75)]:
  x=y[round((t+.85)*fs):round((t+1.28)*fs)].astype(float);z=abs(np.fft.rfft((x-x.mean())*np.hanning(len(x)),2**18));hz=np.fft.rfftfreq(2**18,1/fs);h=np.array([z[abs(hz-k*f)<max(3,.003*k*f)].max() for k in range(1,25)]);H=20*np.log10(np.maximum(h,1e-30)/max(h[0],1e-30));rows.append(dict(pressure_Pa=p,case=name,high_pct=100*np.sum(h[7:]**2)/np.sum(h**2),H10_dB=H[9],H22_dB=H[21],rms_dBFS=20*np.log10(np.std(x))))
print(pd.DataFrame(rows).to_string(index=False));pd.DataFrame(rows).to_csv(out/'render_verification.csv',index=False)
