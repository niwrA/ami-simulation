"""CPU sparse preconditioned pressure solve for the v71 banded projection.
Patch only during a serial Full.advance call; not thread-safe. No physics changes.
"""
import argparse, csv, json, os, sys, time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import cg, splu, LinearOperator
ROOT=Path(__file__).resolve().parent.parent
os.environ.setdefault('V71_OUT','.')
sys.path.insert(0,str(ROOT/'v71'))
import combined as c
B=148.5018008733691e-6

class Fast(c.Full):
    def __init__(self,h,dp,refresh=64,rtol=1e-10):
        super().__init__(h,dp)
        self.refresh=refresh; self.rtol=rtol; self.lu=None; self.age=0
        self.refactors=0; self.iters=[]; self.residuals=[]
        self.a=np.concatenate([x[0] for x in self.edges]); self.b=np.concatenate([x[1] for x in self.edges]); d=np.arange(self.n)
        self.rows=np.r_[d,self.a,self.b]; self.cols=np.r_[d,self.b,self.a]
    def solve(self,ab,rhs,**kwargs):
        v=ab[self.b-self.a,self.a]
        A=coo_matrix((np.r_[ab[0],v,v],(self.rows,self.cols)),shape=(self.n,self.n)).tocsr()
        if self.lu is None or self.age>=self.refresh:
            self.lu=splu(A.tocsc()); self.age=0; self.refactors+=1
        count=0
        def tick(x):
            nonlocal count
            count+=1
        x,info=cg(A,rhs,rtol=self.rtol,atol=0.,M=LinearOperator(A.shape,matvec=self.lu.solve,dtype=float),maxiter=15,callback=tick)
        if info!=0 or count>12:
            self.lu=splu(A.tocsc());self.refactors+=1;self.age=0;x=self.lu.solve(rhs)
        res=np.linalg.norm(A@x-rhs)/max(np.linalg.norm(rhs),1e-300)
        if not np.isfinite(res) or res>5*self.rtol: raise RuntimeError(f'pressure residual {res}')
        self.age+=1;self.iters.append(count);self.residuals.append(res)
        return x
    def advance(self,*args):
        original=c.solveh_banded
        try:
            c.solveh_banded=self.solve
            return super().advance(*args)
        finally: c.solveh_banded=original

def dt(s):
    h=s.h
    return min(.25*h/max(abs(s.u).max(),abs(s.v).max(),1),.14*h*h/c.NU,1/c.FT/256)
def motion(t): return (0.,0.,B*np.sin(c.WB*t),B*c.WB*np.cos(c.WB*t))
def state(s): return np.r_[s.u.ravel(),s.v.ravel()]
def benchmark(dx,steps):
    s=c.Full(dx*1e-6,800); f=Fast(dx*1e-6,800); t=ta=tb=0.; a=[];b=[]
    for i in range(steps):
        d=dt(s); args=motion(t+d/2)
        clock=time.perf_counter();a.append(s.advance(d,*args));ta+=time.perf_counter()-clock
        clock=time.perf_counter();b.append(f.advance(d,*args));tb+=time.perf_counter()-clock;t+=d
    a=np.array(a);b=np.array(b); err=np.linalg.norm(a-b,axis=0)/np.maximum(np.linalg.norm(a,axis=0),1e-30)
    return dict(dx=dx,steps=steps,cells=s.n,direct_ms=ta/steps*1000,fast_ms=tb/steps*1000,speedup=ta/tb,time_us=t*1e6,force_rel_L2=err[0],momentum_rel_L2=err[2],flow_rel_L2=err[5],max_div_direct=float(a[:,6].max()),max_div_fast=float(b[:,6].max()),velocity_rel_L2=np.linalg.norm(state(s)-state(f))/np.linalg.norm(state(s)),cg_mean=np.mean(f.iters),cg_max=max(f.iters),refactors=f.refactors,residual_max=max(f.residuals))
def run(dx,periods,out,method='fast'):
    if method=='schur':
        from schur import Schur
        s=Schur(dx*1e-6,800)
    else: s=(Fast if method=='fast' else c.Full)(dx*1e-6,800)
    T=1/c.FB; H=np.arange(25);t=M=0.;start=time.monotonic()
    with open(out,'w') as stream:
        w=csv.writer(stream);w.writerow(['dx_um','method','period','drift','steps','harmonic','force_real_N_m','force_imag_N_m','flow_real_m2_s','flow_imag_m2_s','max_div_per_s','elapsed_s','residual_max','refactors'])
        for i in range(periods):
            v0=state(s);end=(i+1)*T;z=np.zeros(25,complex);q=z.copy();steps=0;maxdiv=0.
            while t<end-1e-14:
                d=min(dt(s),end-t);tm=t+d/2; F,G,Mnew,J,slip,flow,div=s.advance(d,*motion(tm));ph=np.exp(-1j*H*c.WB*tm);z+=(F*d+Mnew-M)*ph;q+=flow*d*ph;M=Mnew;t+=d;steps+=1;maxdiv=max(maxdiv,div)
            v=state(s);drift=np.linalg.norm(v-v0)/max(np.linalg.norm(v),1e-30);z*=np.r_[1,np.full(24,2)]/T;q*=np.r_[1,np.full(24,2)]/T
            for n in H:w.writerow([dx,method,i+1,drift,steps,n,z[n].real,z[n].imag,q[n].real,q[n].imag,maxdiv,time.monotonic()-start,max(s.residuals) if method!='direct' else '',s.refactors if method!='direct' else ''])
            stream.flush();print(dx,method,i+1,steps,drift,time.monotonic()-start,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--bench',action='store_true');p.add_argument('--steps',type=int,default=100);p.add_argument('--dx',type=int,default=25);p.add_argument('--periods',type=int,default=5);p.add_argument('--method',choices=['fast','direct','schur'],default='fast');a=p.parse_args()
    if a.bench:
        rows=[]
        for dx in (100,50,25):
            r=benchmark(dx,a.steps);rows.append(r);print(r,flush=True)
        Path(a.out).write_text(json.dumps(rows,indent=2)+'\n')
    else:run(a.dx,a.periods,a.out,a.method)
