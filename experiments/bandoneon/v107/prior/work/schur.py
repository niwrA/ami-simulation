"""Static exterior elimination, adapted from the archived v78 algorithm."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.linalg import solveh_banded,cholesky_banded,cho_solve_banded
class Schur:
    def __init__(self,s):
        self.s=s;h=s.h
        ids=s.idx[(s.y>=-.00047-2*h)&(s.y<=.00005+2*h)];ids=ids[ids>=0]
        self.lo,self.hi=int(ids.min()),int(ids.max()+1)
        self.inside=np.arange(self.lo,self.hi); self.outer=np.r_[np.arange(self.lo),np.arange(self.hi,s.n)]
        self.a=np.concatenate([e[0] for e in s.edges]);self.b=np.concatenate([e[1] for e in s.edges])
        self.dynamic=(self.a>=self.lo)&(self.b<self.hi)
        self.di=self.b[self.dynamic]-self.a[self.dynamic];self.dj=self.a[self.dynamic]-self.lo
        self.band=np.zeros((s.bw+1,len(self.inside))); self.static=None; self.residual_max=0.; self.chol=None; self.cache_age=0; self.iters=0; self.refactors=0
    def pressure(self,au,av,rhs):
        s=self.s;diag=np.zeros(s.n);weights=[]
        for a,b,g,sl in s.edges:
            w=(au[:,1:-1] if sl==0 else av[1:-1])[g];weights.append(w);diag[a]+=w;diag[b]+=w
        for idx,w in [(s.idx[0],av[0]),(s.idx[-1],av[-1])]:
            g=idx>=0;diag[idx[g]]+=2*w[g]
        w=np.concatenate(weights);static=np.r_[diag[self.outer],w[~self.dynamic]]
        if self.static is None:
            self.static=static.copy();d=np.arange(s.n)
            A=coo_matrix((np.r_[diag,-w,-w],(np.r_[d,self.a,self.b],np.r_[d,self.b,self.a])),shape=(s.n,s.n)).tocsr()
            self.lu=splu(A[self.outer,:][:,self.outer].tocsc());self.C=A[self.outer,:][:,self.inside].tocsc()
            j=np.unique(self.C.nonzero()[1]);E=self.C[:,j].toarray();correction=E.T@self.lu.solve(E)
            r,k=np.tril_indices(len(j));rr,cc=j[r],j[k];val=correction[r,k];keep=rr-cc<=s.bw
            if np.max(abs(val[~keep]),initial=0)>1e-12:raise RuntimeError('Schur fill exceeds band')
            self.cr,self.cc,self.cv=rr[keep]-cc[keep],cc[keep],val[keep]
        elif not np.array_equal(static,self.static):raise RuntimeError('moving mask outside validated envelope')
        band=self.band;band.fill(0);band[0]=diag[self.inside];band[self.di,self.dj]=-w[self.dynamic];band[self.cr,self.cc]-=self.cv
        z=self.lu.solve(rhs[self.outer]);b0=rhs[self.inside]-self.C.T@z
        if not getattr(s,'cached',True):
            y=solveh_banded(band,b0,lower=True,check_finite=False)
        else:
            # Reuse an exact Cholesky preconditioner; converge to the current
            # Schur matrix, not the previous one. Residuals are independently
            # checked below against the full assembled pressure operator.
            a0=self.dj; a1=self.dj+self.di; ww=w[self.dynamic]
            c0=self.cc; c1=self.cc+self.cr; off=c0!=c1
            c0=c0[off];c1=c1[off];cv=self.cv[off]; nn=len(self.inside)
            def mat(v):
                return (band[0]*v-np.bincount(a0,weights=ww*v[a1],minlength=nn)-np.bincount(a1,weights=ww*v[a0],minlength=nn)-np.bincount(c0,weights=cv*v[c1],minlength=nn)-np.bincount(c1,weights=cv*v[c0],minlength=nn))
            if self.chol is None or self.cache_age>=128:
                self.chol=cholesky_banded(band,lower=True,check_finite=False);self.cache_age=0;self.refactors+=1
            self.cache_age+=1
            def pre(r):return cho_solve_banded((self.chol,True),r,check_finite=False)
            y=pre(b0);r=b0-mat(y);target=1e-12*max(np.linalg.norm(b0),1e-30);it=0
            if np.linalg.norm(r)>target:
                a=pre(r);direction=a.copy();rr=np.dot(r,a)
                for it in range(1,13):
                    ad=mat(direction);alpha=rr/np.dot(direction,ad);y+=alpha*direction;r-=alpha*ad
                    if np.linalg.norm(r)<=target:break
                    a=pre(r);rrnew=np.dot(r,a);direction=a+(rrnew/rr)*direction;rr=rrnew
            self.iters+=it
            if np.linalg.norm(b0-mat(y))>target or it>=10:
                self.chol=cholesky_banded(band,lower=True,check_finite=False);self.cache_age=0;self.refactors+=1;y=pre(b0)
        x=np.empty(s.n);x[self.inside]=y;x[self.outer]=self.lu.solve(rhs[self.outer]-self.C@y)
        r=diag*x-np.bincount(self.a,weights=w*x[self.b],minlength=s.n)-np.bincount(self.b,weights=w*x[self.a],minlength=s.n)-rhs
        res=np.linalg.norm(r)/max(np.linalg.norm(rhs),1e-300)
        if not np.isfinite(res) or res>1e-10:raise RuntimeError(f'pressure residual {res}')
        self.residual_max=max(self.residual_max,res);return x
