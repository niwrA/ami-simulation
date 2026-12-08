"""Finite-volume bellows pressure integrator (reduced-order, SI units).
No reed or recording model is embedded. Couple signed volume flow externally.
"""
import numpy as np
from scipy.integrate import solve_ivp


def simulate(t, command, opening, *, volume=0.005, tau=0.04,
             p_atm=101325., gamma=1.4, rho=1.2, area=1e-6,
             initial=0., flow=None, max_step=0.001):
    """Signed gauge pressure; command is no-load pressure of a relaxation actuator.
    flow(t, p, opening) returns signed outward volume flow (m^3/s).
    Constant reference volume, small gauge pressure, polytropic compliance.
    """
    t=np.asarray(t,dtype=float); command=np.asarray(command,dtype=float)
    opening=np.asarray(opening,dtype=float)
    if t.ndim!=1 or len(t)<2 or command.shape!=t.shape or opening.shape!=t.shape:
        raise ValueError('equal 1D time, command and opening arrays required')
    if not all(np.all(np.isfinite(x)) for x in (t,command,opening)) or np.any(np.diff(t)<=0) or np.any((opening<0)|(opening>1)):
        raise ValueError('invalid time or opening')
    if min(volume,tau,p_atm,gamma,rho,max_step)<=0 or area<0:
        raise ValueError('invalid physical parameters')
    C=volume/(gamma*p_atm)
    def inputs(s): return np.interp(s,t,command),np.interp(s,t,opening)
    if flow is None:
        def flow(s,p,u): return area*u*np.sign(p)*np.sqrt(2*abs(p)/rho)
    def rhs(s,y):
        p=y[0]; target,u=inputs(s); q=flow(s,p,u)
        qin=C*(target-p)/tau
        return [(qin-q)/C,p*qin,p*q]
    result=solve_ivp(rhs,(t[0],t[-1]),[initial,0.,0.],t_eval=t,rtol=1e-8,atol=[1e-7,1e-10,1e-10],max_step=max_step)
    if not result.success: raise RuntimeError(result.message)
    p,work,loss=result.y
    stored=0.5*C*(p*p-initial*initial)
    return dict(p=p,work=work,loss=loss,stored=stored,residual=work-loss-stored)
