"""v47: same CFD discretization, selectable banded or lagged sparse pressure solve.
Refinement starts from interpolated periodic v46 flow; this is a warm start only.
"""
import sys,time,csv,argparse
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu,cg,LinearOperator
from scipy.linalg import solveh_banded
from scipy.interpolate import RegularGridInterpolator
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parent/'v46'),str(ROOT.parent)]
import section
import bandoneon_v26 as base
from bandoneon_v22_projection import NU
from bandoneon_v28 import atomic_npz,measure

class SparsePressure:
 def __init__(self,s,refresh=30):
  self.a=np.concatenate([a for a,b,g,sl in s.edges]);self.b=np.concatenate([b for a,b,g,sl in s.edges]);self.d=self.b-self.a
  self.rows=np.r_[np.arange(s.n),self.a,self.b];self.cols=np.r_[np.arange(s.n),self.b,self.a];self.n=s.n;self.refresh=refresh;self.count=0;self.factor=None;self.maxres=0.;self.iters=0;self.fallback=0
 def __call__(self,ab,rhs,**kwargs):
  w=ab[self.d,self.a];mat=coo_matrix((np.r_[ab[0],w,w],(self.rows,self.cols)),shape=(self.n,self.n)).tocsc()
  if self.factor is None or self.count%self.refresh==0:self.factor=splu(mat)
  self.count+=1;k=[0]
  def cb(x):k[0]+=1
  x,info=cg(mat,rhs,M=LinearOperator(mat.shape,matvec=self.factor.solve),rtol=1e-10,atol=1e-13,maxiter=40,callback=cb)
  res=np.linalg.norm(mat@x-rhs)/max(np.linalg.norm(rhs),1e-30)
  if info or res>1e-8:
   self.factor=splu(mat);x=self.factor.solve(rhs);res=np.linalg.norm(mat@x-rhs)/max(np.linalg.norm(rhs),1e-30);self.fallback+=1
  self.maxres=max(self.maxres,res);self.iters+=k[0];return x

def init(dx,dp,gap=100):return section.Section(dx*1e-6,dp,.002,gap*1e-6,.00022,.0025)
def warm(s,source):
 st=np.load(source);old=init(float(source.name.split('_dx')[1].split('_')[0]),s.dp,s.gap*1e6)
 for name,X,Y,ox,oy,mask in [('u',s.Xu,s.Yu,old.Xu,old.Yu,s.iu),('v',s.Xv,s.Yv,old.Xv,old.Yv,s.iv)]:
  interp=RegularGridInterpolator((oy[:,0],ox[0]),st[name],bounds_error=False,fill_value=None)
  setattr(s,name,interp((Y,X))*mask)
 X,Y=np.meshgrid(s.x,s.y);s.p=RegularGridInterpolator((old.y,old.x),st['p'],bounds_error=False,fill_value=None)((Y,X))*s.fluid
 return float(st['t'])

def bench():
 source=ROOT.parent/'v46/f3520_dx25_g100_w2_t0.22_o75_a20_p500_state.npz';a=init(25,500);b=init(25,500);t=warm(a,source);warm(b,source);p=SparsePressure(b);tim=[0.,0.];err=0
 for i in range(60):
  dt=min(.32*a.h/max(abs(a.u).max(),abs(a.v).max(),1),.18*a.h*a.h/NU,1/3520/256);tm=t+dt/2;z=75e-6+20e-6*np.sin(2*np.pi*3520*tm);v=20e-6*2*np.pi*3520*np.cos(2*np.pi*3520*tm)
  for j,s in enumerate([a,b]):
   base.solveh_banded=solveh_banded if j==0 else p;start=time.perf_counter();r=s.advance(dt,z,v,.0125e-6);tim[j]+=time.perf_counter()-start
   if j==0:ra=r
  err=max(err,abs(ra[0]-r[0]));t+=dt
 row=dict(steps=60,banded_s=tim[0],sparse_s=tim[1],speedup=tim[0]/tim[1],max_force_error=err,max_u_error=abs(a.u-b.u).max(),max_v_error=abs(a.v-b.v).max(),max_relative_residual=p.maxres,mean_cg_iterations=p.iters/p.count,fallbacks=p.fallback)
 print(row,flush=True)
 with (ROOT/'benchmark.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=row);w.writeheader();w.writerow(row)
 base.solveh_banded=solveh_banded

def run(dx,scale,seconds,cycles,solver,dp):
 s=init(dx,dp);p=SparsePressure(s) if solver=='sparse' else None;base.solveh_banded=p or solveh_banded
 name=f'dx{dx:g}_dt{scale:g}_p{dp:g}_{solver}';state=ROOT/(name+'_state.npz');path=ROOT/(name+'.csv');hist=[];c=1;T=1/3520;w=2*np.pi/T
 if state.exists():
  with np.load(state) as st:s.u=st['u'];s.v=st['v'];s.p=st['p'];t=float(st['t']);c=int(st['cycle']);hist=st['history'].tolist()
 else:
  source=ROOT.parent/f'v46/f3520_dx25_g100_w2_t0.22_o75_a20_p{dp:g}_state.npz';t=warm(s,source);t=0. # prior run ended on integer phase
 start=time.monotonic();steps=0
 while c<=cycles and time.monotonic()-start<seconds:
  end=c*T;dt=min(scale*min(.32*s.h/max(abs(s.u).max(),abs(s.v).max(),1),.18*s.h*s.h/NU,T/256),end-t);tm=t+dt/2;z=75e-6+20e-6*np.sin(w*tm);v=20e-6*w*np.cos(w*tm)
  r,m,slip=s.advance(dt,z,v,.0125e-6);hist.append([tm,dt,z,v,r,m,slip,s.h*s.v[0].sum()]);t+=dt;steps+=1
  if not np.isfinite(r):raise RuntimeError('nonfinite force')
  if t>=end-1e-14:
   a=np.array(hist);q=measure(a,.02,dp,dx,.0125,c);row=[dx,scale,dp,s.n,*q[4:]]
   atomic_npz(ROOT/(name+f'_cycle{c}.npz'),history=a)
   with path.open('a') as f:
    cw=csv.writer(f)
    if f.tell()==0:cw.writerow(['dx_um','dt_scale','pressure_pa','cells','cycle','reaction_work_uJ_m','corrected_work_uJ_m','mean_flow_m2_s','alternating_flow_rms_m2_s','slip_m_s','steps'])
    cw.writerow(row)
   print('cycle',row,flush=True);c+=1;hist=[]
 atomic_npz(state,u=s.u,v=s.v,p=s.p,t=t,cycle=c,history=np.array(hist).reshape(-1,8))
 print(name,'cycles',c-1,'time_ms',t*1e3,'steps',steps,'elapsed',time.monotonic()-start,'residual',p.maxres if p else None,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--bench',action='store_true');a.add_argument('--dx',type=float,default=12.5);a.add_argument('--scale',type=float,default=1);a.add_argument('--seconds',type=float,default=12);a.add_argument('--cycles',type=int,default=3);a.add_argument('--solver',choices=['banded','sparse'],default='sparse');a.add_argument('--dp',type=float,default=500);v=vars(a.parse_args());benchmark=v.pop('bench');bench() if benchmark else run(**v)
