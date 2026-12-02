"""Coupled implicit Brinkman/pressure correction on v23 MAC grid.
Diagnostic: diffuse interface, not sharp-wall traction.
"""
from bandoneon_v23 import Moving,RHO,NU
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from pathlib import Path
import csv,time
class Coupled(Moving):
 def __init__(self,h,dp):
  super().__init__(h,dp); idx=self.idx; self.edges=[]
  for a,b,sl in [(idx[:,:-1],idx[:,1:],0),(idx[:-1,:],idx[1:,:],1)]:
   good=(a>=0)&(b>=0); self.edges.append((a[good],b[good],good,sl))
  self.n=self.fluid.sum(); self.ids=np.arange(self.n)
 def advance(self,dt,z,zdot,eta):
  super(Moving,self).step(dt)
  h=self.h;u=self.u;v=self.v;cu,cv=self.masks(z);target=-zdot
  au=1/(1+dt*cu/eta);av=1/(1+dt*cv/eta)
  us=u*au;vs=av*v+(1-av)*target
  rows=[];cols=[];vals=[];diag=np.zeros(self.n)
  for a,b,g,sl in self.edges:
   w=(au[:,1:-1] if sl==0 else av[1:-1])[g]
   rows.extend([a,b]);cols.extend([b,a]);vals.extend([-w,-w]);np.add.at(diag,a,w);np.add.at(diag,b,w)
  for idx,w in [(self.idx[0],av[0]),(self.idx[-1],av[-1])]:
   g=idx>=0;np.add.at(diag,idx[g],2*w[g])
  rows.append(self.ids);cols.append(self.ids);vals.append(diag)
  mat=coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(self.n,self.n)).tocsc()
  div=(us[:,1:]-us[:,:-1]+vs[1:]-vs[:-1])/h
  p=np.zeros_like(self.p);p[self.fluid]=spsolve(mat,-RHO*h*h/dt*div[self.fluid]);self.p+=p
  us[:,1:-1]-=dt/RHO/h*(p[:,1:]-p[:,:-1])*self.iu[:,1:-1]*au[:,1:-1]
  vs[1:-1]-=dt/RHO/h*(p[1:]-p[:-1])*self.iv[1:-1]*av[1:-1]
  vs[0]-=2*dt/RHO/h*p[0]*self.iv[0]*av[0];vs[-1]+=2*dt/RHO/h*p[-1]*self.iv[-1]*av[-1]
  self.u=us;self.v=vs
  reaction=-RHO*h*h*np.sum(cv*(target-vs))/eta
  mom=RHO*h*h*np.sum(cv*vs)
  slip=np.sqrt(np.sum(cv*(vs-target)**2)/max(cv.sum(),1))
  return reaction,mom,slip

def run(cls,dp,eta,h=50e-6,duration=.00025):
 s=cls(h,dp);t=0;steps=0;hist=[];A=.00025;w=2*np.pi*147;start=time.time()
 while t<duration:
  dt=min(.32*h/max(abs(s.u).max(),abs(s.v).max(),1),.18*h*h/NU,duration-t)
  tm=t+dt/2;z=A*np.sin(w*tm);vel=A*w*np.cos(w*tm)
  r,m,slip=s.advance(dt,z,vel,eta);t+=dt;steps+=1
  qin,qout,_,div,_=s.diagnostics();hist.append((tm,z,vel,r,m,slip,qin,qout,div))
 a=np.array(hist); tail=a[len(a)//2:]; name=f'{cls.__name__}_{dp:g}Pa_{eta*1e6:g}us'
 np.savez_compressed(Path(__file__).parent/f'v24_{name}.npz',history=a)
 row=[name,dp,eta*1e6,steps,duration*1e3,np.mean(tail[:,5]),np.max(a[:,8]),np.mean(tail[:,6]),np.mean(tail[:,3]),time.time()-start]
 print(row,flush=True);return row
if __name__=='__main__':
 import sys
 duration=float(sys.argv[1]) if len(sys.argv)>1 else .00025
 with open(Path(__file__).parent/'bandoneon_v24_metrics.csv','w') as f:
  out=csv.writer(f);out.writerow(['case','dp_pa','eta_us','steps','duration_ms','late_mean_slip_m_s','max_div_s','late_inflow_m2_s','late_penalty_reaction_N_m','elapsed_s'])
  for dp in [0,500]:
   for cls,eta in [(Moving,.2e-6),(Moving,.05e-6),(Coupled,.2e-6),(Coupled,.05e-6),(Coupled,.0125e-6)]:
    out.writerow(run(cls,dp,eta,duration=duration));f.flush()
