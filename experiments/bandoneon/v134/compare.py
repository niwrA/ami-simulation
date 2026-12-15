"""Recompute v133-consistent harmonic normalization, summarize absolute bands and reference fit.
Reference is optional private v133 harmonic medians; only aggregate errors are exported.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.io.wavfile import read
from experiment import spectrum

def run(folder,ref):
 s=pd.read_csv(folder/'summary.csv');h=[];bands=[]
 for i,r in s.iterrows():
  f,c,hi,lo,rate=r[['founder','case','hi','lo','fs']];fs,x=read(folder/f'{f}_{c}_{hi}_{lo}_{rate}.wav');_,b=read(folder/f'{f}_base_{hi}_{lo}_{rate}.wav');st=.5 if r.phase=='early' else 1.65
  win=lambda a:a[round(st*fs):round((st+.25)*fs)].astype(float);w=win(x);v=win(b);af,db,pr,peaks=spectrum(w,fs);base={k:r[k] for k in ['founder','case','fs','hi','lo','phase']}
  for k,val in {'acoustic_f0':af,'h8_16_db':np.median(db[7:16]),'h17_24_db':np.median(db[16:24]),'h25_64_db':np.median(db[24:64]),'h10_db':db[9],'h22_db':db[21],'detected_64':np.sum((db>=-40)&(pr>=10))}.items():s.loc[i,k]=val
  h.extend(dict(**base,harmonic=k,relative_db=d,prominence_db=p,detected=bool(d>=-40 and p>=10)) for k,d,p in zip(range(1,65),db,pr))
  def band(a,lo,hi):
   z=abs(np.fft.rfft((a-a.mean())*np.hanning(len(a))))**2;hz=np.fft.rfftfreq(len(a),1/fs);return z[(hz>=lo)&(hz<hi)].sum()
  bands.append(dict(**base,**{f'gain_{l}_{u}_db':10*np.log10(band(w,l,u)/band(v,l,u)) for l,u in [(45,500),(500,1800),(1800,4800),(4000,8000)]}))
 h=pd.DataFrame(h);s.to_csv(folder/'summary.csv',index=False);h.to_csv(folder/'harmonics.csv',index=False);pd.DataFrame(bands).to_csv(folder/'absolute_band_gain.csv',index=False)
 if ref:
  r=pd.read_csv(ref);r=r[(r.kind=='recorded')&(r.note=='D2')&(r.harmonic<=64)];q=r.pivot(index='harmonic',columns='tag',values='relative_db');rows=[]
  def rms_centered(x):return float(np.sqrt(np.mean((x-x.mean())**2)))
  for k,g in h.groupby(['founder','case','hi','lo','fs']):
   p=g.pivot(index='harmonic',columns='phase',values='relative_db');delta=(p.late-p.early)-(q.late-q.early);late=p.late-q.late;rows.append(dict(zip(['founder','case','hi','lo','fs'],k))|{'contrast_rmse_H1_24':rms_centered(delta.iloc[:24]),'late_shape_rmse_H1_24':rms_centered(late.iloc[:24]),'contrast_rmse_H1_64':rms_centered(delta),'late_shape_rmse_H1_64':rms_centered(late)})
  pd.DataFrame(rows).to_csv(folder/'reference_fit_aggregate.csv',index=False)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('folder',type=Path);a.add_argument('--reference',type=Path);p=a.parse_args();run(p.folder,p.reference)
