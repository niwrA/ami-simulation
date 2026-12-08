"""Independent analysis of completed full-rate WAVs; no mechanical data inferred."""
from pathlib import Path
import sys,json,numpy as np,pandas as pd
from scipy.io.wavfile import read,write
from scipy.ndimage import uniform_filter1d
O=Path(__file__).resolve().parent;J=json.loads((O/'selected.json').read_text());T=np.array(J['targets']);V=np.array(J['heldout_targets']);W=np.ones(24);W[:4]=1.5
assign={c['id']:c.get('assignment',0) for c in J['selected']};rows=[]
for path in sorted(O.glob('clip_*.wav')):
 _,i,hand,n,p,fs,opening=path.stem.split('_');i,n,p,fs,opening=map(int,(i,n,p,fs,opening));sr,y=read(path);assert sr==48000; y=y.astype(float); dur=len(y)/sr; a=y[round((dur-.40)*sr):round((dur-.16)*sr)];rms=20*np.log10(max(a.std(),1e-15));nom=440*2**((n-69)/12);N=65536;hz=np.fft.rfftfreq(N,1/sr);z=abs(np.fft.rfft((a-a.mean())*np.hanning(len(a)),N));
 # Fundamental estimate by joint spectral alignment, not the strongest peak.
 ff=nom*2**(np.arange(-65,65.1,.25)/1200);ks=np.arange(1,min(12,int(21000/(nom*1.04)))+1);score=np.sum(np.array([np.interp(ff*k,hz,z)**2 for k in ks]),axis=0);f=ff[np.argmax(score)];h=np.array([np.max(z[abs(hz-k*f)<max(4,.003*k*f)],initial=1e-30) for k in range(1,min(24,int(21000/f))+1)]);db=np.maximum(10*np.log10(np.maximum(h*h,1e-60)/max(np.sum(h*h),1e-60)),-55.);high=100*np.sum(h[7:]**2)/max(np.sum(h*h),1e-60);amp=np.sqrt(np.maximum(0,uniform_filter1d(y*y,size=240,origin=119)));late=np.median(amp[round((dur-.40)*sr):round((dur-.16)*sr)]);ix=np.flatnonzero((amp>=.5*late)&(np.arange(len(y))>=.08*sr));attack=(ix[0]/sr-.08)*1000 if len(ix) and late>1e-4 else np.nan
 row=dict(id=i,hand=hand,midi=n,pressure=p,fs=fs,rms_dBFS=rms,peak_dBFS=20*np.log10(max(abs(y).max(),1e-15)),finite=np.isfinite(y).all(),candidate_pitch_Hz=f,cents=1200*np.log2(f/nom),high_pct=high,attack_ms=attack)
 if n==38 and p in (500,800):idx=(0 if p==500 else 1)^assign[i];row['train_error']=np.sqrt(np.average((db-T[idx])**2,weights=W));row['other_channel_error']=np.sqrt(np.average((db-V[idx])**2,weights=W))
 if rms < -80:
  for key in ['candidate_pitch_Hz','cents','high_pct','attack_ms']:row[key]=np.nan
 rows.append(row)
d=pd.DataFrame(rows);d.to_csv(O/'audio_validation.csv',index=False);print(d[['id','midi','pressure','rms_dBFS','cents','high_pct','train_error','other_channel_error']].round(2).to_string(index=False));print('finite',d.finite.sum(),'max peak',d.peak_dBFS.max());print('D2 mean error',d.groupby('id')[['train_error','other_channel_error']].mean())
# Paired listening clips, each pressure original then two evolved candidates. Fixed gain.
for hand,n,label in [('left',38,'D2'),('left',48,'C3'),('left',50,'D3'),('right',74,'D5'),('right',84,'C6'),('right',93,'A6')]:
 clips=[]
 for p in (200,500,800):
  for i in (0,47,40):
   _,y=read(O/f'clip_{i}_{hand}_{n}_{p}_192000_8.wav');clips.extend([y,np.zeros(round(sr*.25),dtype=np.float32)])
  clips.append(np.zeros(round(sr*.5),dtype=np.float32))
 write(O/f'{label}_ABC.wav',sr,np.concatenate(clips))
