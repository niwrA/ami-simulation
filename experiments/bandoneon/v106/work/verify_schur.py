import os,sys,time
from pathlib import Path
os.environ.setdefault('V71_OUT','.')
sys.path.insert(0,str(Path(__file__).parent/'cfd/solver/v71'))
import numpy as np,pandas as pd
from conservative import Conservative
from combined import FB,FT,WB,NU
z=np.load('cycle7_checkpoint.npz');rows=[]
for scheme in ['fluxdonor','fluxlimited']:
 ss=[Conservative(50e-6,800) for _ in range(2)]
 for k,s in enumerate(ss):s.scheme=scheme;s.fast=bool(k);s.u=z['u'].copy();s.v=z['v'].copy();s.p=z['p'].copy()
 t=float(z['t']);B=148.5018e-6
 for i in range(50):
  dt=min(.25*ss[0].h/max(abs(ss[0].u).max(),abs(ss[0].v).max(),1),.14*ss[0].h**2/NU,1/FT/256);tm=t+dt/2;res=[];times=[]
  for s in ss:
   start=time.perf_counter();res.append(s.advance(dt,0.,0.,B*np.sin(WB*tm),B*WB*np.cos(WB*tm)));times.append(time.perf_counter()-start)
  errs=[np.max(abs(ss[0].u-ss[1].u)),np.max(abs(ss[0].v-ss[1].v)),np.max(abs(ss[0].p-ss[1].p)),abs(res[0][0]-res[1][0])];rows.append([scheme,i,*errs,*times,ss[1].schur.residual_max]);t+=dt
  assert max(errs[:2])<1e-8 and errs[2]<1e-5 and errs[3]<1e-7
r=pd.DataFrame(rows,columns=['scheme','step','u_error','v_error','p_error','force_error','full_seconds','schur_seconds','pressure_residual']);print(r.groupby('scheme').max().to_string());print(r[r.step>0].groupby('scheme')[['full_seconds','schur_seconds']].median());r.to_csv('../schur_verification.csv',index=False)
