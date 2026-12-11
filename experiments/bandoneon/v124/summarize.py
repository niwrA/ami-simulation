"""Measure mechanical pitch and octave errors in cents; split short vs long windows."""
import csv,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).parent
rows=[]
for d,n in [('baseline','C_base'),('tuned','C_tuned')]:
 r=list(csv.DictReader((HERE/d/f'{n}_notes.csv').open()));s=[x for x in r if x['status']=='scored']
 for name,ss in [('all',s),('long',[x for x in s if float(x['off'])-float(x['on'])>=.24]),('short',[x for x in s if float(x['off'])-float(x['on'])<.24]),('bass',[x for x in s if x['hand']=='left']),('treble',[x for x in s if x['hand']=='right'])]:
  if not ss:continue
  a=np.array([[float(x[k]) for k in ['cents','octave_cents','interval_cents']] for x in ss]);fin=np.all(np.isfinite(a),axis=1);v=a[fin];row=dict(case=n,group=name,events=len(r),scored=len(ss),finite=int(fin.sum()),legacy_gate=sum(x['gate']=='True' for x in ss))
  for j,k in enumerate(['fundamental','octave','interval']):
   row[k+'_median_abs_cents']=float(np.median(abs(v[:,j])));row[k+'_max_abs_cents']=float(abs(v[:,j]).max());row[k+'_rms_cents']=float(np.sqrt(np.mean(v[:,j]**2)))
  row['both_10cents_and_interval_10']=int(np.sum(np.all(abs(v)<=10,axis=1)));row['both_20cents_and_interval_15']=int(np.sum(np.all(abs(v)<=np.array([20,20,15]),axis=1)));rows.append(row)
with (HERE/'summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
for r in rows:print(r)
