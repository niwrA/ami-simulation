"""Experimental lagged banded Cholesky preconditioner for v28 pressure solve.
Exact same discrete system; fallback to direct solve if residual is excessive.
"""
import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded, solveh_banded
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import cg, LinearOperator
import bandoneon_v26 as base
from bandoneon_v27_wide import Wide
import bandoneon_v28 as driver
import time, csv, argparse
from pathlib import Path
ROOT=Path(__file__).parent
class Lagged:
 def __init__(self, solver, refresh=50):
  self.s=solver;self.refresh=refresh;self.count=0;self.factor=None;self.iters=[];self.fallback=0;self.residuals=[]
  self.a=np.concatenate([a for a,b,g,sl in solver.edges]);self.b=np.concatenate([b for a,b,g,sl in solver.edges]);self.delta=self.b-self.a
  self.indices=np.arange(solver.n);self.rows=np.r_[self.indices,self.a,self.b];self.cols=np.r_[self.indices,self.b,self.a]
 def __call__(self, ab, rhs, **kwargs):
  if self.factor is None or self.count%self.refresh==0:
   self.factor=cholesky_banded(ab,lower=True,check_finite=False)
  self.count+=1
  w=ab[self.delta,self.a]
  mat=coo_matrix((np.r_[ab[0],w,w],(self.rows,self.cols)),shape=(self.s.n,self.s.n)).tocsr()
  M=LinearOperator(mat.shape,matvec=lambda x:cho_solve_banded((self.factor,True),x,check_finite=False))
  k=[0]
  def cb(x):k[0]+=1
  x,info=cg(mat,rhs,M=M,rtol=1e-10,atol=1e-12,maxiter=30,callback=cb)
  res=np.linalg.norm(mat@x-rhs)/max(np.linalg.norm(rhs),1e-30)
  if info or res>1e-8:
   self.fallback+=1;self.factor=cholesky_banded(ab,lower=True,check_finite=False);x=cho_solve_banded((self.factor,True),rhs,check_finite=False)
   res=np.linalg.norm(mat@x-rhs)/max(np.linalg.norm(rhs),1e-30)
  self.iters.append(k[0]);self.residuals.append(res)
  return x

def benchmark(steps=80):
 state=np.load(ROOT/'v28_0.25mm_500Pa_25um_0.0125us_state.npz');a=Wide(25e-6,500);b=Wide(25e-6,500)
 for s in (a,b):
  s.u=state['u'].copy();s.v=state['v'].copy();s.p=state['p'].copy()
 p=Lagged(b);t=float(state['t']);wall=[0.,0.];w=2*np.pi*147;maxforce=0.
 for _ in range(steps):
  dt=min(.32*a.h/max(abs(a.u).max(),abs(a.v).max(),1),.18*a.h*a.h/base.NU);tm=t+dt/2;z=.00025*np.sin(w*tm);v=.00025*w*np.cos(w*tm)
  for j,s in enumerate((a,b)):
   base.solveh_banded=solveh_banded if j==0 else p
   start=time.perf_counter();r=s.advance(dt,z,v,.0125e-6);wall[j]+=time.perf_counter()-start
   if j==0:ra=r
  maxforce=max(maxforce,abs(ra[0]-r[0]));t+=dt
 row=dict(steps=steps,start_ms=float(state['t'])*1000,end_ms=t*1000,direct_s=wall[0],lagged_s=wall[1],speedup=wall[0]/wall[1],max_u_error=float(abs(a.u-b.u).max()),max_v_error=float(abs(a.v-b.v).max()),max_reaction_error_N_m=maxforce,mean_iterations=np.mean(p.iters),fallbacks=p.fallback,max_relative_residual=max(p.residuals))
 print(row,flush=True)
 with open(ROOT/'v32_pressure_benchmark.csv','w') as f:
  c=csv.DictWriter(f,fieldnames=row);c.writeheader();c.writerow(row)
 base.solveh_banded=solveh_banded

class FastWide(Wide):
 def __init__(self,h,dp):
  super().__init__(h,dp);self.lagged=Lagged(self)
 def advance(self,*args):
  base.solveh_banded=self.lagged
  try:return super().advance(*args)
  finally:base.solveh_banded=solveh_banded

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--benchmark',action='store_true');p.add_argument('--seconds',type=float,default=10);a=p.parse_args()
 if a.benchmark:benchmark()
 else:
  driver.Wide=FastWide;driver.run(dx=25,seconds=a.seconds)
