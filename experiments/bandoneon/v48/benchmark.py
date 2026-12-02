"""Compare interchangeable pressure solves at the actual 43k cell grid."""
from pathlib import Path
import sys,time,csv
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'v47'))
import refine as r
from scipy.linalg import solveh_banded
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
class DirectSparse:
 def __init__(self,s):
  self.a=np.concatenate([a for a,b,g,sl in s.edges]);self.b=np.concatenate([b for a,b,g,sl in s.edges]);self.d=self.b-self.a
  self.rows=np.r_[np.arange(s.n),self.a,self.b];self.cols=np.r_[np.arange(s.n),self.b,self.a];self.n=s.n;self.maxres=0.
 def __call__(self,ab,rhs,**kw):
  w=ab[self.d,self.a];mat=coo_matrix((np.r_[ab[0],w,w],(self.rows,self.cols)),shape=(self.n,self.n)).tocsc();x=splu(mat).solve(rhs)
  self.maxres=max(self.maxres,np.linalg.norm(mat@x-rhs)/max(np.linalg.norm(rhs),1e-30));return x

def main():
 state=ROOT.parent/'v47/dx12.5_dt1_p500_banded_state.npz';st=np.load(state);steps=40;ref=None;rows=[]
 for strategy in ['banded','sparse_lagged','sparse_direct']:
  s=r.init(12.5,500);s.u=st['u'].copy();s.v=st['v'].copy();s.p=st['p'].copy();t=float(st['t']);solver={'banded':lambda:solveh_banded,'sparse_lagged':lambda:r.SparsePressure(s,refresh=30),'sparse_direct':lambda:DirectSparse(s)}[strategy]();r.base.solveh_banded=solver;forces=[];start=time.perf_counter()
  for i in range(steps):
   dt=min(.32*s.h/max(abs(s.u).max(),abs(s.v).max(),1),.18*s.h*s.h/r.NU,1/3520/256);tm=t+dt/2;z=75e-6+20e-6*np.sin(2*np.pi*3520*tm);v=20e-6*2*np.pi*3520*np.cos(2*np.pi*3520*tm);forces.append(s.advance(dt,z,v,.0125e-6)[0]);t+=dt
  elapsed=time.perf_counter()-start
  if ref is None:ref=(np.array(forces),s.u.copy(),s.v.copy(),elapsed)
  row=dict(strategy=strategy,steps=steps,cells=s.n,elapsed_s=elapsed,speedup=ref[3]/elapsed,max_force_error_N_m=np.max(abs(np.array(forces)-ref[0])),max_u_error_m_s=np.max(abs(s.u-ref[1])),max_v_error_m_s=np.max(abs(s.v-ref[2])),max_relative_residual=getattr(solver,'maxres',float('nan')),fallbacks=getattr(solver,'fallback',0));rows.append(row);print(row,flush=True)
 with (ROOT/'benchmark.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 r.base.solveh_banded=solveh_banded
if __name__=='__main__':main()
