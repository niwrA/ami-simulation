"""Implicit common reservoir for independent note-chamber inlet branches.
Each branch satisfies q_old + beta*(p - pu + a*total) = lin*q + quad*q*abs(q).
The common pressure satisfies p=pfree-lambda*sum(q). SI units.
"""
import numpy as np
from numba import njit

@njit
def inlet_at_pressure(p,offset,beta,lin,quad,opened):
    q=np.zeros(len(offset)); dq=np.zeros(len(offset))
    for j in range(len(q)):
        if opened[j]:
            rhs=offset[j]+beta[j]*p
            q[j]=2*rhs/(lin[j]+np.sqrt(lin[j]**2+4*quad[j]*abs(rhs)))
            dq[j]=beta[j]/(lin[j]+2*quad[j]*abs(q[j]))
    return q,dq

@njit
def solve_shared(pfree,lam,offset,beta,lin,quad,opened):
    if lam==0:
        q,_=inlet_at_pressure(pfree,offset,beta,lin,quad,opened)
        return pfree,q
    q,dq=inlet_at_pressure(pfree,offset,beta,lin,quad,opened)
    # F'=1+lambda*sum(dq/dp)>=1, so a valid bracket follows from F(pfree).
    F=lam*np.sum(q)
    lo=min(pfree,pfree-F); hi=max(pfree,pfree-F); p=pfree
    for _ in range(50):
        q,dq=inlet_at_pressure(p,offset,beta,lin,quad,opened)
        F=p-pfree+lam*np.sum(q)
        if abs(F)<1e-10:return p,q
        if F>0:hi=p
        else:lo=p
        new=p-F/(1+lam*np.sum(dq))
        p=new if lo<new<hi else (lo+hi)*.5
    raise ValueError('common pressure did not converge')
