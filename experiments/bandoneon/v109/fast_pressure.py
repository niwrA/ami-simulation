"""Optional full-graph cached pressure preconditioner, independently residual checked."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

class SparsePressure:
    def __init__(self,s):
        self.s=s;self.a=np.concatenate([e[0] for e in s.edges]);self.b=np.concatenate([e[1] for e in s.edges]);self.d=np.arange(s.n);self.lu=None;self.age=0;self.refactors=0;self.iters=0;self.residual_max=0.
    def pressure(self,au,av,rhs):
        s=self.s;n=s.n;diag=np.zeros(n);weights=[]
        for a,b,g,sl in s.edges:
            w=(au[:,1:-1] if sl==0 else av[1:-1])[g];weights.append(w);diag[a]+=w;diag[b]+=w
        for idx,w in [(s.idx[0],av[0]),(s.idx[-1],av[-1])]:
            g=idx>=0;diag[idx[g]]+=2*w[g]
        w=np.concatenate(weights);a,b=self.a,self.b
        A=coo_matrix((np.r_[diag,-w,-w],(np.r_[self.d,a,b],np.r_[self.d,b,a])),shape=(n,n)).tocsr()
        def factor():
            self.lu=splu(A.tocsc());self.age=0;self.refactors+=1
        if self.lu is None or self.age>=128:factor()
        self.age+=1
        x=self.lu.solve(rhs);r=rhs-A@x;target=1e-12*max(np.linalg.norm(rhs),1e-30)
        if np.linalg.norm(r)>target:
            z=self.lu.solve(r);direction=z.copy();rz=np.dot(r,z)
            for i in range(12):
                ad=A@direction;alpha=rz/np.dot(direction,ad);x+=alpha*direction;r-=alpha*ad;self.iters+=1
                if np.linalg.norm(r)<=target:break
                z=self.lu.solve(r);rznew=np.dot(r,z);direction=z+(rznew/rz)*direction;rz=rznew
        res=np.linalg.norm(rhs-A@x)/max(np.linalg.norm(rhs),1e-30)
        if not np.isfinite(res) or res>1e-12:
            factor();x=self.lu.solve(rhs);res=np.linalg.norm(rhs-A@x)/max(np.linalg.norm(rhs),1e-30)
        if not np.isfinite(res) or res>1e-10:raise RuntimeError(f'pressure residual {res}')
        self.residual_max=max(self.residual_max,res);return x
