"""Common transverse CFD diagnostic: same MAC/Brinkman method as v28.
All coordinates SI. Prescribed motion, no acoustic synthesis or whole-reed claim.
"""
from pathlib import Path
import sys, argparse, csv, time
import numpy as np
ROOT=Path(__file__).resolve().parent
for p in (ROOT.parent, ROOT.parent/'v44/repo/experiments/bandoneon'):
    sys.path.insert(0,str(p))
from bandoneon_v27_wide import Wide
from bandoneon_v22_projection import Solver, NU
from bandoneon_v28 import atomic_npz, measure

class Section(Wide):
    def __init__(self,h,dp,width,gap,thickness,plate):
        self.gap=gap;self.thickness=thickness
        x0=-gap/2-width/2; y0=-.0015
        nx=round((gap+width/2+.0005)/h);ny=round((plate+.0025)/h)
        self.x=x0+(np.arange(nx)+.5)*h;self.y=y0+(np.arange(ny)+.5)*h
        X,Y=np.meshgrid(self.x,self.y)
        fluid=~((X>=gap/2-1e-12)&(Y>=0)&(Y<plate));fluid[:,-1]=False
        Solver.__init__(self,fluid,h,dp)
        self.Xv,self.Yv=np.meshgrid(self.x,y0+np.arange(ny+1)*h)
        self.Xu,self.Yu=np.meshgrid(x0+np.arange(nx+1)*h,self.y)
        idx=self.idx;self.edges=[]
        for a,b,sl in [(idx[:,:-1],idx[:,1:],0),(idx[:-1,:],idx[1:,:],1)]:
            good=(a>=0)&(b>=0);self.edges.append((a[good],b[good],good,sl))
        self.n=int(self.fluid.sum());self.ids=np.arange(self.n)
        self.bw=max(int(np.max(b-a)) for a,b,g,sl in self.edges);self.ab=np.zeros((self.bw+1,self.n))
    def masks(self,z):
        def frac(X,Y):
            h=self.h;fx=np.clip((-self.gap/2-X+h/2)/h,0,1)
            fy=np.maximum(0,np.minimum(Y+h/2,-z)-np.maximum(Y-h/2,-z-self.thickness))/h
            return fx*fy
        return frac(self.Xu,self.Yu)*self.iu,frac(self.Xv,self.Yv)*self.iv

def run(f,dx,gap,width,thick,offset,amp,dp,cycles,seconds):
    h=dx*1e-6;s=Section(h,dp,width*1e-3,gap*1e-6,thick*1e-3,.0025)
    name=f'f{f:g}_dx{dx:g}_g{gap:g}_w{width:g}_t{thick:g}_o{offset:g}_a{amp:g}_p{dp:g}'
    state=ROOT/(name+'_state.npz'); rows=ROOT/(name+'.csv');t=0.;c=1;hist=[]
    if state.exists():
        with np.load(state) as st:s.u=st['u'];s.v=st['v'];s.p=st['p'];t=float(st['t']);c=int(st['cycle']);hist=st['history'].tolist()
    if rows.exists():
        with rows.open() as inp: old=list(csv.reader(inp))
        with rows.open('w') as out: csv.writer(out).writerows(old[:1]+[r for r in old[1:] if int(r[9])<c])
    A=amp*1e-6;z0=offset*1e-6;w=2*np.pi*f;T=1/f;start=time.monotonic();steps=0
    while c<=cycles and time.monotonic()-start<seconds:
        end=c*T;dt=min(.32*h/max(abs(s.u).max(),abs(s.v).max(),1),.18*h*h/NU,end-t,T/256);tm=t+dt/2;z=z0+A*np.sin(w*tm);v=A*w*np.cos(w*tm)
        r,m,slip=s.advance(dt,z,v,.0125e-6);hist.append([tm,dt,z,v,r,m,slip,h*s.v[0].sum()]);t+=dt;steps+=1
        if not np.isfinite(r):raise RuntimeError('nonfinite force')
        if t>=end-1e-14:
            a=np.array(hist);q=measure(a,amp/1000,dp,dx,.0125,c);row=[f,dx,gap,width,thick,offset,amp,dp,s.n,*q[4:]]
            atomic_npz(ROOT/(name+f'_cycle{c}.npz'),history=a)
            with rows.open('a') as out:
                cw=csv.writer(out)
                if out.tell()==0:cw.writerow(['frequency_hz','dx_um','gap_um','width_mm','thickness_mm','offset_um','amplitude_um','pressure_pa','fluid_cells','cycle','reaction_work_uJ_m','corrected_work_uJ_m','mean_flow_m2_s','alternating_flow_rms_m2_s','slip_m_s','steps'])
                cw.writerow(row)
            print('cycle',row,flush=True);c+=1;hist=[]
            atomic_npz(state,u=s.u,v=s.v,p=s.p,t=t,cycle=c,history=np.empty((0,8)))
    atomic_npz(state,u=s.u,v=s.v,p=s.p,t=t,cycle=c,history=np.array(hist).reshape(-1,8))
    print(name,'cycles',c-1,'time_ms',t*1000,'steps',steps,'elapsed',time.monotonic()-start,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key,default in [('f',1760.),('dx',50.),('gap',100.),('width',2.),('thick',.22),('offset',75.),('amp',20.),('dp',500.),('seconds',12.)]:p.add_argument('--'+key,type=float,default=default)
    p.add_argument('--cycles',type=int,default=3);run(**vars(p.parse_args()))
