"""Exact static exterior elimination for the v71 pressure projection.
Valid only for a fixed pressure topology and a motion envelope with constant
exterior coefficients. Checks that envelope on every step. CPU only.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.linalg import solveh_banded
from accelerated import c, B, dt, motion, state, Fast

class Schur(Fast):
    def __init__(self,h,dp):
        super().__init__(h,dp)
        # B=148.5 um and mean top of reed -100 um, thickness 220 um.
        # Keep a generous variable strip; include enough cells to cover mask support.
        inner=(self.y>=-.00047-2*h)&(self.y<=.00005+2*h)
        self.lo=int(self.idx[inner][self.idx[inner]>=0].min());self.hi=int(self.idx[inner].max()+1)
        self.outer=np.r_[np.arange(self.lo),np.arange(self.hi,self.n)]
        self.inside=np.arange(self.lo,self.hi)
        self.static=None
        self.dynamic=(self.a>=self.lo)&(self.b<self.hi)
        self.diag_static=np.ones(self.n,bool);self.diag_static[self.lo:self.hi]=False
    def solve(self,ab,rhs,**kwargs):
        v=ab[self.b-self.a,self.a]; st=~self.dynamic
        static=np.r_[ab[0,self.diag_static],v[st]]
        if self.static is None:
            self.static=static.copy()
            A=coo_matrix((np.r_[ab[0],v,v],(self.rows,self.cols)),shape=(self.n,self.n)).tocsr()
            Aoo=A[self.outer,:][:,self.outer].tocsc(); C=A[self.outer,:][:,self.inside].tocsc()
            self.lu=splu(Aoo); self.C=C
            j=np.unique(C.nonzero()[1]); self.j=j
            E=C[:,j].toarray(); correction=E.T@self.lu.solve(E)
            row,col=np.tril_indices(len(j)); rr=j[row];cc=j[col];val=correction[row,col]
            # Entries connecting the two disjoint exterior components are zero.
            outside=(rr-cc)>self.bw
            if np.max(np.abs(val[outside]),initial=0)>1e-12: raise RuntimeError('Schur fill exceeds band')
            good=~outside;self.cr=rr[good]-cc[good];self.cc=cc[good];self.cv=val[good]
        elif not np.array_equal(static,self.static):
            raise RuntimeError('moving mask outside validated Schur envelope')
        z=self.lu.solve(rhs[self.outer]); reduced=rhs[self.inside]-self.C.T@z
        band=ab[:,self.lo:self.hi].copy();band[self.cr,self.cc]-=self.cv
        y=solveh_banded(band,reduced,lower=True,check_finite=False)
        x=np.empty(self.n);x[self.inside]=y;x[self.outer]=self.lu.solve(rhs[self.outer]-self.C@y)
        # Algebraic residual using the original matrix, without reconstructing CSR.
        r=ab[0]*x-np.bincount(self.a,weights=-v*x[self.b],minlength=self.n)-np.bincount(self.b,weights=-v*x[self.a],minlength=self.n)-rhs
        res=np.linalg.norm(r)/max(np.linalg.norm(rhs),1e-300)
        if not np.isfinite(res) or res>1e-10: raise RuntimeError(f'pressure residual {res}')
        self.residuals.append(res)
        return x

def benchmark(dx,steps):
    s=c.Full(dx*1e-6,800); f=Schur(dx*1e-6,800);t=ta=tb=0.;a=[];b=[]
    for i in range(steps):
        d=dt(s);args=motion(t+d/2)
        start=time.perf_counter();a.append(s.advance(d,*args));ta+=time.perf_counter()-start
        start=time.perf_counter();b.append(f.advance(d,*args));tb+=time.perf_counter()-start;t+=d
    a=np.array(a);b=np.array(b);err=np.linalg.norm(a-b,axis=0)/np.maximum(np.linalg.norm(a,axis=0),1e-30)
    return dict(dx=dx,steps=steps,cells=s.n,inner_cells=f.hi-f.lo,direct_ms=ta/steps*1000,schur_ms=tb/steps*1000,speedup=ta/tb,time_us=t*1e6,force_rel_L2=err[0],flow_rel_L2=err[5],momentum_rel_L2=err[2],max_div_direct=float(a[:,6].max()),max_div_schur=float(b[:,6].max()),velocity_rel_L2=np.linalg.norm(state(s)-state(f))/np.linalg.norm(state(s)),residual_max=max(f.residuals))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--steps',type=int,default=100);a=p.parse_args();rows=[]
    for dx in (100,50,25):
        r=benchmark(dx,a.steps);rows.append(r);print(r,flush=True)
    Path(a.out).write_text(json.dumps(rows,indent=2)+'\n')
