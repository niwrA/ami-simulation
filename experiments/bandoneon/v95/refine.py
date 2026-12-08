import sys
from pathlib import Path
# experiment imports legacy module which clears argv, so preserve before import.
import experiment as e
import numpy as np,pandas as pd
from scipy.io.wavfile import write,read
# independent root/tip clearances, constant mean lateral gap, unchanged tip clearance
original=e.parameters
for label,root,tip,end in [('parallel',67.5,67.5,150),('taper_95',20,115,150),('end_100',35,100,100),('end_200',35,100,200)]:e.VAR[label]=e.VAR['reference']
# apply physical dimensions before legacy multiplier
rows=[]
for label,root,tip,end in [('parallel',67.5,67.5,150),('taper_95',20,115,150),('end_100',35,100,100),('end_200',35,100,200)]:
 def params(h,n):
  pp,P,m,f=original(h,n);pp=list(pp);pp[15]=root*1e-6;pp[8]=tip*1e-6;pp[16]=end*1e-6;return pp,P,m,f
 e.parameters=params
 for pressure in [500,800]:
  r,y,_,_=e.case(38,pressure,label);rows.append(r);write(e.out/f'D38_{pressure}_{label}.wav',e.SR,y)
e.parameters=original
for label in ['reference','gap_half','aperture_sharp']:
 r,y,_,_=e.case(38,800,label,fs=384000);rows.append(r);write(e.out/f'D38_800_{label}_384k.wav',e.SR,y)
# Recover missing metrics from original sweep if snapshots were taken mid-write.
p=e.out/'geometry_metrics.csv';a=pd.read_csv(p);existing=set(zip(a.midi,a.pressure_Pa,a.variant))
for v in ['reference','plate_1p5','gap_half','set_half','path_2','aperture_linear']:
 for pres in [500,800]:
  if (48,pres,v) not in existing:
   r,y,_,_=e.case(48,pres,v);rows.append(r);write(e.out/f'D48_{pres}_{v}.wav',e.SR,y)
b=pd.DataFrame(rows);b.to_csv(e.out/'refinement_and_taper.csv',index=False)
allrows=pd.concat([a,b],ignore_index=True);allrows=allrows.drop_duplicates(['midi','pressure_Pa','variant','fs'],keep='last');allrows.to_csv(e.out/'all_metrics.csv',index=False)
print('complete',len(allrows),flush=True)
print(b[['midi','pressure_Pa','variant','fs','rms_dBFS','f0_Hz','octave_mismatch_Hz','H8_24_pct','total_H10_dB','total_H22_dB']].round(3).to_string(index=False),flush=True)
