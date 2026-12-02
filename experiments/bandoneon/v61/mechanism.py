"""Selectable rigid lever / hinged pallet approximation. SI units throughout."""
from dataclasses import dataclass
import numpy as np
from numba import njit

@dataclass(frozen=True)
class Keyboard:
    travel: float=.004
    button_arm: float=.032
    pallet_arm: float=.024
    port_length: float=.012
    port_width: float=.010
    seal_lost_lift: float=.00015
    mass: float=.002
    stiffness: float=100.
    preload: float=.55
    damping: float=.3
    @property
    def area(self): return self.port_length*self.port_width
    @property
    def ratio(self): return self.pallet_arm/self.button_arm


def area_fraction(x,k=Keyboard(),strategy='curtain'):
    """Four rectangular perimeter edges, hinged lift along lever axis.
    x is button travel, effective seal take-up is a provisional dead zone.
    Uses either the narrower opening or a series quadratic-loss approximation.
    """
    x=np.clip(np.asarray(x),0,k.travel)
    if strategy=='linear':return x/k.travel
    slope=x/k.button_arm
    h0=(k.pallet_arm-k.port_length/2)*slope-k.seal_lost_lift
    h1=(k.pallet_arm+k.port_length/2)*slope-k.seal_lost_lift
    # integral of positive part of line across long sides, exact
    a=np.maximum(h0,0);b=np.maximum(h1,0)
    frac=np.divide(b*b-a*a,2*(h1-h0),out=np.zeros_like(x),where=(h1>h0))
    curtain=k.port_width*(a+b)+2*k.port_length*frac
    u=curtain/k.area
    if strategy=='curtain':return np.minimum(1,u)
    if strategy=='series':return u/np.sqrt(1+u*u)
    raise ValueError(strategy)

@njit
def _force(f,dp,dt,m,c,k,pre,travel,area,ratio,sign):
    x=0.;v=0.;xx=np.zeros(len(f)); vv=np.zeros(len(f));
    for i in range(len(f)):
        v=(v+dt*(f[i]+sign*ratio*area*dp[i]-pre-k*x)/m)/(1+dt*c/m)
        x+=dt*v
        if x<=0.:x=0.;v=max(0.,v)
        if x>=travel:x=travel;v=min(0.,v)
        xx[i]=x;vv[i]=v
    return xx,vv

def force_motion(f,dp,fs,k=Keyboard(),pressure_sign=0):
    """dp is imposed pressure across pallet, NOT actual chamber feedback.
    sign=0 neglects load; +/-1 gives opposing/assisting sensitivity.
    Inelastic travel stops; equivalent reflected lever mass and damping.
    """
    return _force(f,dp,1/fs,k.mass,k.damping,k.stiffness,k.preload,k.travel,k.area,k.ratio,pressure_sign)
