"""Early-only recording response fit, late-group extrapolation; not a calibrated microphone model."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from evolve import raw,cols,weights,center
HERE=Path(__file__).parent
ref=raw.copy();ref['grp']=(ref.start_s>=7.5).astype(int)
Y=center(np.maximum(ref[cols].values,-55)); ch=ref.channel.values;group=ref.grp.values; train=group==0
# Same harmonic-index response, regardless of small pitch shift. Used as an intentionally generous diagnostic.
rows=[]
for src in ['confirm','parallel192']:
 p=HERE/src/'population.json'
 if not p.exists():continue
 for r in json.loads(p.read_text()):
  h=center(np.maximum(np.array([[z[c] for c in cols] for z in r['features']]),-55)); desired=Y-h[group]
  for method in ['flat','smooth','unrestricted']:
   response=np.zeros((2,24));
   for channel in [0,1]:
    rhs=desired[train&(ch==channel)].mean(axis=0)
    if method=='unrestricted':response[channel]=rhs
    elif method=='smooth':
     x=np.log2(np.arange(1,25)); basis=center(np.exp(-.5*((x[:,None]-np.linspace(0,x.max(),4))/1.25)**2).T).T
     fit=lsq_linear(np.vstack([basis*np.sqrt(weights[:,None]),np.eye(4)*np.sqrt(.055)]),np.r_[rhs*np.sqrt(weights),np.zeros(4)],bounds=(-8,8));response[channel]=basis@fit.x
   err=np.sum((desired-response[ch])**2*weights,axis=1)
   rows.append(dict(source=src,founder=r['founder'],closure=r['closure'],hi=r['hi'],lo=r['lo'],method=method,early_rmse=float(np.sqrt(err[train].mean())),late_rmse=float(np.sqrt(err[~train].mean())),response_span_db=float(np.ptp(response,axis=1).max())))
pd.DataFrame(rows).to_csv(HERE/'response_diagnostic.csv',index=False)
print(pd.DataFrame(rows).sort_values('late_rmse').head(12).to_string(index=False))
