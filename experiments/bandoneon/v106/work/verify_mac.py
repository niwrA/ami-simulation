"""Checks using actual CFD checkpoint, not a periodic surrogate."""
import os,sys
from pathlib import Path
os.environ.setdefault('V71_OUT','.')
sys.path.insert(0,str(Path(__file__).parent/'cfd/solver/v71'))
from conservative import Conservative,speeds,flux_div
import numpy as np,pandas as pd
s=Conservative(50e-6,800);d=np.load('cycle7_checkpoint.npz');s.u=d['u'];s.v=d['v'];s.p=d['p'];h=s.h
rows=[]
for comp in ['u','v']:
 a,mask=(s.u,s.iu) if comp=='u' else (s.v,s.iv)
 cx,cy=speeds(s.u,s.v,comp);dy=cy[1:]-cy[:-1];w=np.ones_like(a)
 if comp=='v':dy[[0,-1]]*=2;w[[0,-1]]*=.5
 md=(cx[:,1:]-cx[:,:-1]+dy)/h
 for lim in [False,True]:
  z,fx,fy=flux_div(a,mask,cx,cy,h,lim,comp=='v');F=h*(np.sum(fy[-1]-fy[0])+np.sum((fx[:,-1]-fx[:,0])*w[:,0]));tot=h*h*np.sum(w*z);wall=h*h*np.sum(w*z*~mask);active=h*h*np.sum(w*z*mask)
  assert abs(tot-F)<1e-12
  rows.append(dict(component=comp,limited=lim,max_active_dual_div_per_s=abs(md[mask]).max(),integrated_momentum_flux=F,active_momentum_divergence=active,inactive_control_volume_exchange=wall,closure=active+wall-F))
print(pd.DataFrame(rows).to_string(index=False));pd.DataFrame(rows).to_csv('../mac_verification.csv',index=False)
