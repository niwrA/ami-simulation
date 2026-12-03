"""Compact Schur pressure assembly, retaining the v71 discrete equations."""
import os, sys
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.linalg import solveh_banded
os.environ.setdefault('V71_OUT','.')
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'v71'))
import combined as c
B=148.5018008733691e-6

class Compact(c.Full):
    def __init__(self,h,dp):
        super().__init__(h,dp); del self.ab
        ids=self.idx[(self.y>=-.00047-2*h)&(self.y<=.00005+2*h)]; ids=ids[ids>=0]
        self.lo,self.hi=int(ids.min()),int(ids.max()+1)
        self.inside=np.arange(self.lo,self.hi); self.outer=np.r_[np.arange(self.lo),np.arange(self.hi,self.n)]
        self.a=np.concatenate([e[0] for e in self.edges]); self.b=np.concatenate([e[1] for e in self.edges])
        self.dynamic=(self.a>=self.lo)&(self.b<self.hi)
        self.di=self.b[self.dynamic]-self.a[self.dynamic]; self.dj=self.a[self.dynamic]-self.lo
        self.band=np.zeros((self.bw+1,len(self.inside))); self.static=None; self.residual_max=0.

    def pressure(self,au,av,rhs):
        diag=np.zeros(self.n); weights=[]
        for a,b,g,sl in self.edges:
            w=(au[:,1:-1] if sl==0 else av[1:-1])[g]; weights.append(w); diag[a]+=w; diag[b]+=w
        for idx,w in [(self.idx[0],av[0]),(self.idx[-1],av[-1])]:
            g=idx>=0; diag[idx[g]]+=2*w[g]
        w=np.concatenate(weights); static=np.r_[diag[self.outer],w[~self.dynamic]]
        if self.static is None:
            self.static=static.copy(); d=np.arange(self.n)
            A=coo_matrix((np.r_[diag,-w,-w],(np.r_[d,self.a,self.b],np.r_[d,self.b,self.a])),shape=(self.n,self.n)).tocsr()
            self.lu=splu(A[self.outer,:][:,self.outer].tocsc()); self.C=A[self.outer,:][:,self.inside].tocsc()
            j=np.unique(self.C.nonzero()[1]); E=self.C[:,j].toarray(); correction=E.T@self.lu.solve(E)
            r,k=np.tril_indices(len(j)); rr,cc=j[r],j[k]; val=correction[r,k]; keep=rr-cc<=self.bw
            if np.max(abs(val[~keep]),initial=0)>1e-12: raise RuntimeError('Schur fill exceeds band')
            self.cr,self.cc,self.cv=rr[keep]-cc[keep],cc[keep],val[keep]
        elif not np.array_equal(static,self.static): raise RuntimeError('moving mask outside validated envelope')
        band=self.band; band.fill(0); band[0]=diag[self.inside]; band[self.di,self.dj]=-w[self.dynamic]; band[self.cr,self.cc]-=self.cv
        z=self.lu.solve(rhs[self.outer]); y=solveh_banded(band,rhs[self.inside]-self.C.T@z,lower=True,check_finite=False)
        x=np.empty(self.n); x[self.inside]=y; x[self.outer]=self.lu.solve(rhs[self.outer]-self.C@y)
        r=diag*x-np.bincount(self.a,weights=w*x[self.b],minlength=self.n)-np.bincount(self.b,weights=w*x[self.a],minlength=self.n)-rhs
        res=np.linalg.norm(r)/max(np.linalg.norm(rhs),1e-300)
        if not np.isfinite(res) or res>1e-10: raise RuntimeError(f'pressure residual {res}')
        self.residual_max=max(self.residual_max,res); return x

    def advance(self,dt,e,edot,b=0.,bdot=0.):
        self.step(dt); h=self.h; u=self.u; v=self.v
        cu,cv=self.masks(e,b); target=-bdot-edot*self.Xv/self.half; eta=self.eta
        au=1/(1+dt*cu/eta); av=1/(1+dt*cv/eta); us=u*au; vs=av*v+(1-av)*target
        div=(us[:,1:]-us[:,:-1]+vs[1:]-vs[:-1])/h
        p=np.zeros_like(self.p); p[self.fluid]=self.pressure(au,av,-c.RHO*h*h/dt*div[self.fluid]); self.p+=p
        us[:,1:-1]-=dt/c.RHO/h*(p[:,1:]-p[:,:-1])*self.iu[:,1:-1]*au[:,1:-1]
        vs[1:-1]-=dt/c.RHO/h*(p[1:]-p[:-1])*self.iv[1:-1]*av[1:-1]
        vs[0]-=2*dt/c.RHO/h*p[0]*self.iv[0]*av[0]; vs[-1]+=2*dt/c.RHO/h*p[-1]*self.iv[-1]*av[-1]
        self.u=us; self.v=vs
        rf=c.RHO*h*h*cv*(target-vs)/eta; mom=-c.RHO*h*h*cv*vs; lever=self.Xv/self.half
        slip=np.sqrt(np.sum(cv*(target-vs)**2)/max(cv.sum(),1)); div=(us[:,1:]-us[:,:-1]+vs[1:]-vs[:-1])/h
        return rf.sum(),(rf*lever).sum(),mom.sum(),(mom*lever).sum(),slip,h*vs[0].sum(),abs(div[self.fluid]).max()

def dt(s):
    h=s.h; return min(.25*h/max(abs(s.u).max(),abs(s.v).max(),1),.14*h*h/c.NU,1/c.FT/256)
def motion(t): return (0.,0.,B*np.sin(c.WB*t),B*c.WB*np.cos(c.WB*t))
def state(s): return np.r_[s.u.ravel(),s.v.ravel()]
