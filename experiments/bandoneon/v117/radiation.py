"""Diagnostic source mixing only. No fitted EQ or change to reed dynamics."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.io.wavfile import write
from radiation_render import render, score, d2_features, FOUNDERS
out=Path('radiation');out.mkdir(exist_ok=True)
rows=[]
for name,g in FOUNDERS.items():
 for hi,lo in [(800,200),(650,350)]:
  old,_,dip,mono=render(np.array(g),192000,hi,lo,True)
  for coeff in [-1.,-.35,0.,.1,.35,1.,3.,10.,'mono']:
   y=mono if coeff=='mono' else dip+coeff*mono
   features=[]
   for i,start in enumerate([.5,1.65]):
    a=y[round(start*48000):round((start+.25)*48000)];r=d2_features(a,48000);r.update({k:old[i][k] for k in ['peak_over_length','lower_rms_um','upper_rms_um']});r.update(acoustic_cents=1200*np.log2(r['f0_hz']/(440*2**((38-69)/12))),audio_peak=float(abs(y).max()));features.append(r)
   s=score(features); row=dict(founder=name,hi=hi,lo=lo,mix=str(coeff),**{k:v for k,v in s.items() if k!='response'},**{f'{k}_{i}':v for i,x in enumerate(features) for k,v in x.items() if not k.startswith('H')});rows.append(row)
  np.savez_compressed(out/f'{name}_{hi}_{lo}_stems.npz',dip=dip,mono=mono)
pd.DataFrame(rows).sort_values('loss').to_csv(out/'metrics.csv',index=False)
print(pd.DataFrame(rows).sort_values('loss')[['founder','hi','lo','mix','loss','holdout','high_harmonic_peak_share_pct_0','high_harmonic_peak_share_pct_1','penalty']].head(12).to_string(index=False)); print('max shares',max(r['high_harmonic_peak_share_pct_0'] for r in rows),max(r['high_harmonic_peak_share_pct_1'] for r in rows))
