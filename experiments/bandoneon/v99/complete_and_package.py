import sys
from pathlib import Path
import pandas as pd,numpy as np
from scipy.io.wavfile import read,write
from pressure_experiment import case,SR,out
m=out/'metrics.csv';rows=pd.read_csv(m).to_dict('records');have={(r['hand'],r['midi'],r['pressure_Pa'],r['model'],r['fs']) for r in rows}
tasks=[('left',n,p,l,192000) for n in [38,48] for p in [200,500,800] for l in ['legacy','steady','unsteady','spread_unsteady']]+[('left',38,800,l,384000) for l in ['unsteady','spread_unsteady']]+[('right',n,p,l,192000) for n in [84,93] for p in [500,800] for l in ['legacy','unsteady']]
for task in tasks:
 if task in have:continue
 r,y,*_=case(*task);rows.append(r);h,n,p,l,fs=task
 if fs==192000:
  fn=out/f'{h}_{n}_{p}_{l}.wav'
  if fn.exists():print('rerun sample exact',task,np.array_equal(y,read(fn)[1]))
  write(fn,SR,y)
 print('recovered',task,r['rms_dBFS'],flush=True)
d=pd.DataFrame(rows);assert len(d)==34;d.to_csv(m,index=False)
for n in [38,48]:
 y=np.concatenate([np.r_[read(out/f'left_{n}_{p}_{l}.wav')[1],np.zeros(SR//4,np.float32)] for p in [200,500,800] for l in ['legacy','steady','unsteady','spread_unsteady']]);assert np.isfinite(y).all() and np.max(abs(y))<1
 write(out/f'{n}_force_comparison.wav',SR,y)
print('all rows',len(d),'max power decomposition residual',d.work_sum_residual_W.max(),flush=True)
