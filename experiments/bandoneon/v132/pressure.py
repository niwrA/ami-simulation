import json,csv
from pathlib import Path
import numpy as np
import pandas as pd
import calibrate
from render import setup,NOTES
here=Path(__file__).parent
old=json.loads((here/'bass_calibration.json').read_text());df=pd.read_csv(here.parent/'v131/calibration_holdout.csv');robust={}
for key,item in old.items():
 n=int(key.split('_')[1]);d=df[df.midi==n];vals=np.vstack([d[['before0','before1']].to_numpy(),item['measured_cents']]);delta=-.5*(vals.min(axis=0)+vals.max(axis=0));robust[key]={'correction_cents':delta.tolist(),'scale':(2**(delta/1200)).tolist()}
(here/'robust_calibration.json').write_text(json.dumps(robust,indent=2))
rows=[]
for j,(h,n) in enumerate(NOTES):
 if h!='left':continue
 for case in ('C_mild','C_mild_tuned','C_robust'):
  gs,_=setup(case)
  for p in (450,600):
   c,sd=calibrate.one(gs[j],n,.65,.85,p);rows.append(dict(case=case,midi=n,pressure=p,c0=c[0],c1=c[1],interval=c[1]-c[0],um0=sd[0]*1e6,um1=sd[1]*1e6));pd.DataFrame(rows).to_csv(here/'pressure_holdout.csv',index=False);print(rows[-1],flush=True)
