"""Full-width transverse immersed-boundary diagnostic. Prescribed twist, not FSI.
Small-angle vertical motion only, local strip per unit span; no root or tip.
Reuses v26 two-projection MAC scheme, with no centerline symmetry.
"""
import sys,os,time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.linalg import solveh_banded
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT))
from bandoneon_v22_projection import Solver,RHO,NU
OUT=Path(os.environ['V70_OUT'])
class Full(Solver):
 def __init__(self,h,dp):
  self.width=.003;self.thick=.00022;self.gap=.0001;self.half=self.width/2;self.eta=.0125e-6
  nx=round(.0044/h);ny=round(.005/h);x0=-nx*h/2;y0=-.0015
  self.x=x0+(np.arange(nx)+.5)*h;self.y=y0+(np.arange(ny)+.5)*h
  X,Y=np.meshgrid(self.x,self.y);fluid=~((abs(X)>=self.half+self.gap-1e-12)&(Y>=0)&(Y<.0025));fluid[:,[0,-1]]=False
  super().__init__(fluid,h,dp)
  self.Xv,self.Yv=np.meshgrid(self.x,y0+np.arange(ny+1)*h);self.Xu,self.Yu=np.meshgrid(x0+np.arange(nx+1)*h,self.y)
  self.edges=[];idx=self.idx;self.n=int(fluid.sum())
  for a,b,sl in [(idx[:,:-1],idx[:,1:],0),(idx[:-1,:],idx[1:,:],1)]:
   good=(a>=0)&(b>=0);self.edges.append((a[good],b[good],good,sl))
  self.bw=max(int(np.max(b-a)) for a,b,g,sl in self.edges);self.ab=np.zeros((self.bw+1,self.n))
 def masks(self,e):
  def fraction(X,Y):
   h=self.h;fx=np.clip((self.half-abs(X)+h/2)/h,0,1);z=.0001+e*X/self.half
   return fx*np.maximum(0,np.minimum(Y+h/2,-z)-np.maximum(Y-h/2,-z-self.thick))/h
  return fraction(self.Xu,self.Yu)*self.iu,fraction(self.Xv,self.Yv)*self.iv
 def advance(self,dt,e,edot):
  super().step(dt);h=self.h;u=self.u;v=self.v;cu,cv=self.masks(e);target=-edot*self.Xv/self.half;eta=self.eta
  au=1/(1+dt*cu/eta);av=1/(1+dt*cv/eta);us=u*au;vs=av*v+(1-av)*target
  ab=self.ab;ab.fill(0);diag=ab[0]
  for a,b,g,sl in self.edges:
   w=(au[:,1:-1] if sl==0 else av[1:-1])[g];ab[b-a,a]=-w;diag[a]+=w;diag[b]+=w
  for idx,w in [(self.idx[0],av[0]),(self.idx[-1],av[-1])]:
   g=idx>=0;diag[idx[g]]+=2*w[g]
  div=(us[:,1:]-us[:,:-1]+vs[1:]-vs[:-1])/h;p=np.zeros_like(self.p);p[self.fluid]=solveh_banded(ab,-RHO*h*h/dt*div[self.fluid],lower=True,check_finite=False);self.p+=p
  us[:,1:-1]-=dt/RHO/h*(p[:,1:]-p[:,:-1])*self.iu[:,1:-1]*au[:,1:-1];vs[1:-1]-=dt/RHO/h*(p[1:]-p[:-1])*self.iv[1:-1]*av[1:-1];vs[0]-=2*dt/RHO/h*p[0]*self.iv[0]*av[0];vs[-1]+=2*dt/RHO/h*p[-1]*self.iv[-1]*av[-1];self.u=us;self.v=vs
  # z is opposite vertical grid direction. Forces on solid, per unit axial span.
  rf=RHO*h*h*cv*(target-vs)/eta; mom=-RHO*h*h*cv*vs; lever=self.Xv/self.half
  F=rf.sum(); G=(rf*lever).sum(); M=mom.sum(); J=(mom*lever).sum()
  slip=np.sqrt(np.sum(cv*(target-vs)**2)/max(cv.sum(),1));div=(us[:,1:]-us[:,:-1]+vs[1:]-vs[:-1])/h
  return F,G,M,J,slip,h*vs[0].sum(),abs(div[self.fluid]).max()

def run(case):
 dx,dp,amp,cycles,*extra=case;scale=extra[0] if extra else 1.;h=dx*1e-6;s=Full(h,dp);A=amp*1e-6;freq=6407.3;T=1/freq;w=2*np.pi*freq;t=0.;rows=[];name=f'dx{dx}_p{dp}_a{amp}_dt{scale:g}';start=time.monotonic()
 for c in range(1,cycles+1):
  hist=[];end=c*T
  while t<end-1e-14:
   dt=min(scale*min(.25*h/max(abs(s.u).max(),abs(s.v).max(),1),.14*h*h/NU,T/256),end-t);tm=t+dt/2;e=A*np.sin(w*tm);v=A*w*np.cos(w*tm)
   res=s.advance(dt,e,v);hist.append([tm,dt,e,v,*res]);t+=dt
  a=np.array(hist);G=a[:,5];J=a[:,7];corrected=G+np.gradient(J,a[:,0]);work=np.sum(G*a[:,3]*a[:,1]);workc=np.sum(corrected*a[:,3]*a[:,1]);row=dict(dx_um=dx,pressure_Pa=dp,edge_peak_um=amp,dt_scale=scale,cycle=c,cells=s.n,steps=len(a),work_uJ_per_m=work*1e6,corrected_work_uJ_per_m=workc*1e6,torque_coordinate_rms_N_per_m=np.std(G),slip_m_s=np.average(a[:,8],weights=a[:,1]),inflow_m2_s=np.average(a[:,9],weights=a[:,1]),max_div_per_s=a[:,10].max(),elapsed_s=time.monotonic()-start)
  rows.append(row);pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False);np.savez_compressed(OUT/f'{name}_last.npz',history=a,x=s.x,y=s.y,p=s.p,u=s.u,v=s.v,fluid=s.fluid);print(row,flush=True)
 return rows
if __name__=='__main__':
 cases=[(100,0,20,4),(100,500,20,4),(100,800,20,4),(100,800,0,4),(50,0,20,4),(50,500,20,4),(50,800,20,4),(50,800,20,4,.5),(25,800,20,2),(25,0,20,2)]
 with ProcessPoolExecutor(max_workers=4) as pool:
  rows=sum(pool.map(run,cases),[])
 pd.DataFrame(rows).to_csv(OUT/'full_width_results.csv',index=False)
