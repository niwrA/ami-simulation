import os,sys,time
from pathlib import Path
os.environ.setdefault('V71_OUT','.')
sys.path.insert(0,str(Path(__file__).parent/'cfd/solver/v71'))
import numpy as np,pandas as pd
from conservative import Conservative
from combined import FB,FT,WB,NU
z=np.load('dx25_fluxlimited_s1/checkpoint.npz');ss=[Conservative(25e-6,800) for _ in range(2)]
for i,s in enumerate(ss):s.scheme='fluxlimited';s.cached=bool(i);s.u=z['u'].copy();s.v=z['v'].copy();s.p=z['p'].copy()
t=float(z['t']);B=148.5018e-6;rows=[]
for i in range(100):
 dt=min(.25*ss[0].h/max(abs(ss[0].u).max(),abs(ss[0].v).max(),1),.14*ss[0].h**2/NU,1/FT/256);tm=t+dt/2;res=[];times=[]
 for s in ss:
  start=time.perf_counter();res.append(s.advance(dt,0.,0.,B*np.sin(WB*tm),B*WB*np.cos(WB*tm)));times.append(time.perf_counter()-start)
 err=[np.max(abs(ss[0].u-ss[1].u)),np.max(abs(ss[0].v-ss[1].v)),np.max(abs(ss[0].p-ss[1].p)),abs(res[0][0]-res[1][0])];rows.append([i,*err,*times,ss[1].schur.residual_max,ss[1].schur.refactors,ss[1].schur.iters]);t+=dt
 assert max(err[:2])<1e-8 and err[2]<1e-5 and err[3]<1e-7
r=pd.DataFrame(rows,columns=['step','u_error','v_error','p_error','force_error','direct_seconds','cached_seconds','pressure_residual','refactors','total_pcg_iterations']);r.to_csv('../cache_verification.csv',index=False);print(r.max().to_string());print(r[r.step>0][['direct_seconds','cached_seconds']].median())
