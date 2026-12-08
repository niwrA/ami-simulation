"""One-step donor control against archived implementation; smooth stencil error test."""
from pathlib import Path
import sys,os
import numpy as np,pandas as pd
ROOT=Path(__file__).parent
os.environ['V71_OUT']=str(ROOT)
sys.path.insert(0,str(ROOT/'cfd/solver/v71'))
from combined import Full,Solver,FB,FT,WB,NU
from original_solver import Solver as Original
current=Solver.step
with np.load(ROOT/'cycle7_checkpoint.npz') as z:
 state={k:z[k] for k in ['u','v','p']};t=float(z['t'])
results=[]
for method in [Original.step,current]:
 s=Full(50e-6,800);s.scheme='donor';s.u=state['u'].copy();s.v=state['v'].copy();s.p=state['p'].copy();Solver.step=method
 dt=min(.25*s.h/max(abs(s.u).max(),abs(s.v).max(),1),.14*s.h*s.h/NU,1/FT/256);tm=t+dt/2;B=148.5018e-6
 res=s.advance(dt,0.,0.,B*np.sin(WB*tm),B*WB*np.cos(WB*tm));results.append([s.u,s.v,s.p,np.array(res)])
Solver.step=current
for label,a,b in zip(['u','v','p','returned_diagnostics'],*results):
 print(label,'max abs',np.max(abs(a-b)))
 assert np.allclose(a,b,rtol=1e-10,atol=1e-8)
# For a smooth manufactured sine, test the derivative away from boundaries.
# This is a stencil test, not Navier-Stokes or moving-mask convergence.
rows=[]
for n in [64,128,256,512]:
 h=1/n;x=(np.arange(n)+.5)*h;a=np.tile(np.sin(2*np.pi*x),(4,1));mask=np.ones_like(a,dtype=bool);exact=2*np.pi*np.cos(2*np.pi*x)
 s=Solver(mask,h,0.)
 for scheme in ['donor','blend','limited']:
  s.scheme=scheme;err=s.transport(a,mask,1,np.ones_like(a),'u')[1,3:-3]-exact[3:-3]
  rows.append(dict(cells=n,scheme=scheme,rms_error=np.sqrt(np.mean(err**2))))
d=pd.DataFrame(rows);d.to_csv(ROOT/'stencil_verification.csv',index=False);print(d.to_string(index=False))
