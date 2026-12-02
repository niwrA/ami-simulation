"""Coupled implicit Brinkman/pressure correction on v23 MAC grid.
Diagnostic: diffuse interface, not sharp-wall traction.
"""
from bandoneon_v23 import Moving,RHO,NU
import numpy as np
from scipy.sparse import coo_matrix
from scipy.linalg import solveh_banded
from pathlib import Path
import csv,time
class Banded(Moving):
 def __init__(self,h,dp):
  super().__init__(h,dp); idx=self.idx; self.edges=[]
  for a,b,sl in [(idx[:,:-1],idx[:,1:],0),(idx[:-1,:],idx[1:,:],1)]:
   good=(a>=0)&(b>=0); self.edges.append((a[good],b[good],good,sl))
  self.n=self.fluid.sum(); self.ids=np.arange(self.n)
  self.bw=max(int(np.max(b-a)) for a,b,g,sl in self.edges)
  self.ab=np.zeros((self.bw+1,self.n))
 def advance(self,dt,z,zdot,eta):
  super(Moving,self).step(dt)
  h=self.h;u=self.u;v=self.v;cu,cv=self.masks(z);target=-zdot
  au=1/(1+dt*cu/eta);av=1/(1+dt*cv/eta)
  us=u*au;vs=av*v+(1-av)*target
  ab=self.ab;ab.fill(0);diag=ab[0]
  for a,b,g,sl in self.edges:
   w=(au[:,1:-1] if sl==0 else av[1:-1])[g]
   ab[b-a,a]=-w;diag[a]+=w;diag[b]+=w
  for idx,w in [(self.idx[0],av[0]),(self.idx[-1],av[-1])]:
   g=idx>=0;diag[idx[g]]+=2*w[g]
  div=(us[:,1:]-us[:,:-1]+vs[1:]-vs[:-1])/h
  p=np.zeros_like(self.p);p[self.fluid]=solveh_banded(ab,-RHO*h*h/dt*div[self.fluid],lower=True,check_finite=False);self.p+=p
  us[:,1:-1]-=dt/RHO/h*(p[:,1:]-p[:,:-1])*self.iu[:,1:-1]*au[:,1:-1]
  vs[1:-1]-=dt/RHO/h*(p[1:]-p[:-1])*self.iv[1:-1]*av[1:-1]
  vs[0]-=2*dt/RHO/h*p[0]*self.iv[0]*av[0];vs[-1]+=2*dt/RHO/h*p[-1]*self.iv[-1]*av[-1]
  self.u=us;self.v=vs
  reaction=-RHO*h*h*np.sum(cv*(target-vs))/eta
  mom=RHO*h*h*np.sum(cv*vs)
  slip=np.sqrt(np.sum(cv*(vs-target)**2)/max(cv.sum(),1))
  return reaction,mom,slip


def compare():
 from bandoneon_v24 import Coupled
 a,b=Coupled(50e-6,500),Banded(50e-6,500);t=0;elapsed=[0.,0.];w=2*np.pi*147
 for i in range(300):
  dt=min(.32*a.h/max(abs(a.u).max(),abs(a.v).max(),1),.18*a.h*a.h/NU);tm=t+dt/2;z=.00025*np.sin(w*tm);v=.00025*w*np.cos(w*tm)
  for j,s in enumerate([a,b]):
   start=time.perf_counter();r=s.advance(dt,z,v,.0125e-6);elapsed[j]+=time.perf_counter()-start
   if j==0:ra=r
  t+=dt
 result=[*elapsed,abs(a.u-b.u).max(),abs(a.v-b.v).max(),abs(ra[0]-r[0])];print('equivalence',result,flush=True)
 np.savetxt(Path(__file__).parent/'v25_equivalence.csv',[result],delimiter=',',header='old_s,new_s,max_u_difference_m_s,max_v_difference_m_s,force_difference_N_m',comments='')

def run(dp,eta,h,cycles,resume=False,amp=.25):
 root=Path(__file__).parent;s=Banded(h,dp);A=amp*1e-3;freq=147;T=1/freq;w=2*np.pi*freq;t=0
 name=f'v26_{amp:g}mm_{dp:g}Pa_{eta*1e6:g}us_{h*1e6:g}um'
 checkpoint=root/f'{name}_checkpoint.npz'; first=1
 if resume:
  state=np.load(checkpoint);s.u=state['u'];s.v=state['v'];s.p=state['p'];t=float(state['t']);first=int(state['cycle'])+1
 for cycle in range(first,cycles+1):
  hist=[];end=cycle*T;cs=time.time()
  while t<end:
   dt=min(.32*h/max(abs(s.u).max(),abs(s.v).max(),1),.18*h*h/NU,end-t);tm=t+dt/2;z=A*np.sin(w*tm);vel=A*w*np.cos(w*tm)
   r,m,slip=s.advance(dt,z,vel,eta);hist.append([tm,dt,z,vel,r,m,slip,h*s.v[0].sum()]);t+=dt
   if not np.isfinite(r):raise RuntimeError('nonfinite force')
  a=np.array(hist);work=np.sum(-a[:,3]*a[:,4]*a[:,1]);corr=np.sum(-a[:,3]*np.gradient(a[:,5],a[:,0])*a[:,1]);row=[dp,eta*1e6,h*1e6,cycle,work*1e6,(work+corr)*1e6,np.average(a[:,6],weights=a[:,1]),np.average(a[:,7],weights=a[:,1]),len(a),time.time()-cs]
  np.savez_compressed(root/f'{name}_cycle{cycle}.npz',history=a)
  np.savez_compressed(checkpoint,u=s.u,v=s.v,p=s.p,t=t,cycle=cycle)
  print(row,flush=True)
  path=root/f'v26_{amp:g}mm_{h*1e6:g}um.csv'; header=['pressure_pa','eta_us','dx_um','cycle','reaction_work_uJ_m','momentum_corrected_work_uJ_m','mean_slip_m_s','mean_inflow_m2_s','steps','elapsed_s']
  existing=[]
  if path.exists():
   with path.open() as f: existing=list(csv.reader(f))[1:]
  existing=[r for r in existing if not np.allclose([float(x) for x in r[:4]],row[:4],rtol=1e-10,atol=1e-10)]
  with path.open('w') as f:
   cw=csv.writer(f);cw.writerow(header);cw.writerows(existing);cw.writerow(row)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--amp',type=float,default=.25);p.add_argument('--compare',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--dp',type=float,default=500);p.add_argument('--eta',type=float,default=.0125);p.add_argument('--dx',type=float,default=50);p.add_argument('--cycles',type=int,default=2);a=p.parse_args()
 if a.compare:compare()
 else:run(a.dp,a.eta*1e-6,a.dx*1e-6,a.cycles,a.resume,a.amp)
