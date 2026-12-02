"""Symmetric half-width cross-section; startup test only."""
from pathlib import Path
import numpy as np
import csv,time
from bandoneon_v26 import Banded
from bandoneon_v22_projection import Solver,RHO,NU
ROOT=Path(__file__).parent
class Wide(Banded):
 def __init__(self,h,dp):
  x0=-.0023;nx=round((.0006-x0)/h);ny=round(.006/h)
  self.x=x0+(np.arange(nx)+.5)*h;self.y=(np.arange(ny)+.5)*h-.002
  X,Y=np.meshgrid(self.x,self.y);fluid=~((X>=50e-6-1e-12)&(Y>=0)&(Y<.0025));fluid[:,-1]=False
  Solver.__init__(self,fluid,h,dp)
  self.Xv,self.Yv=np.meshgrid(self.x,np.arange(ny+1)*h-.002)
  self.Xu,self.Yu=np.meshgrid(x0+np.arange(nx+1)*h,self.y)
  idx=self.idx;self.edges=[]
  for a,b,sl in [(idx[:,:-1],idx[:,1:],0),(idx[:-1,:],idx[1:,:],1)]:
   good=(a>=0)&(b>=0);self.edges.append((a[good],b[good],good,sl))
  self.n=self.fluid.sum();self.ids=np.arange(self.n);self.bw=max(int(np.max(b-a)) for a,b,g,sl in self.edges);self.ab=np.zeros((self.bw+1,self.n))
 @staticmethod
 def neighbor(a,mask,axis,direction,tangential=False,reservoir=False):
  b=Solver.neighbor(a,mask,axis,direction,tangential,reservoir)
  if axis==1 and direction==-1 and tangential:b[:,0]=a[:,0]
  return b

def main():
 rows=[]
 for cls in [Banded,Wide]:
  h=50e-6;s=cls(h,500);t=0;end=.0005;w=2*np.pi*147;A=.00025;hist=[];start=time.time()
  while t<end:
   dt=min(.32*h/max(abs(s.u).max(),abs(s.v).max(),1),.18*h*h/NU,end-t);tm=t+dt/2;z=A*np.sin(w*tm);v=A*w*np.cos(w*tm)
   r,m,slip=s.advance(dt,z,v,.0125e-6);hist.append([tm,dt,z,v,r,m,slip,h*s.v[0].sum()]);t+=dt
  a=np.array(hist);force=a[:,4]+np.gradient(a[:,5],a[:,0]);sl=a[:,0]>.00025
  row=[cls.__name__,s.n,len(a),np.average(force[sl],weights=a[sl,1]),np.average(a[sl,6],weights=a[sl,1]),np.average(a[sl,7],weights=a[sl,1]),time.time()-start];rows.append(row);print(row,flush=True)
  np.savez_compressed(ROOT/f'v27_{cls.__name__}_startup.npz',history=a,u=s.u,v=s.v,p=s.p,x=s.x,y=s.y)
 with open(ROOT/'bandoneon_v27_width.csv','w') as f:
  c=csv.writer(f);c.writerow(['case','fluid_cells','steps','mean_force_N_m','mean_slip_m_s','mean_inflow_m2_s','elapsed_s']);c.writerows(rows)
if __name__=='__main__':main()
