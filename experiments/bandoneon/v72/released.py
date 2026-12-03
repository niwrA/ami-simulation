"""Exploratory released torsion on prescribed periodic bending, v71 fluid solver."""
import os, sys, json
from pathlib import Path
import numpy as np
os.environ.setdefault("V71_OUT", ".")
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"v71"))
from combined import Full, FT, FB, WT, WB, NU

def probe(dp=800,dx=100,Q=100,amp=1e-6,warm=2,periods=2,scale=1):
    h=dx*1e-6; s=Full(h,dp); T=1/FB; B=200e-6
    m=7800*.003*.00022/3
    k=m*WT**2; c=m*WT/Q
    t=0.; e=0.; v=0.; J=0.; rows=[]
    for n in range(warm+periods):
        if n==warm: e=amp
        start=np.hypot(e,v/WT)
        end=(n+1)*T
        u0=s.u.copy(); v0=s.v.copy()
        while t<end-1e-14:
            dt=min(scale*min(.25*h/max(abs(s.u).max(),abs(s.v).max(),1),.14*h*h/NU,1/FT/256),end-t)
            tm=t+dt/2
            ep=e+.5*dt*v
            F,G,M,Jnew,*_=s.advance(dt,ep,v,B*np.sin(WB*tm),B*WB*np.cos(WB*tm))
            if n>=warm:
                vn=v+(dt*(G-k*ep-c*v)+Jnew-J)/m
                e+=dt*(v+vn)/2; v=vn
            J=Jnew;t+=dt
        finish=np.hypot(e,v/WT)
        drift=np.sqrt(np.sum((s.u-u0)**2)+np.sum((s.v-v0)**2))/max(np.sqrt(np.sum(s.u**2)+np.sum(s.v**2)),1e-30)
        rows.append((n+1,float(start),float(finish),float(finish/start) if start else None,float(drift)))
    return rows

if __name__=="__main__":
    cases=[dict(dp=0),dict(dp=800),dict(dp=800,scale=.5),dict(dp=800,Q=500)]
    for args in cases:
        print(json.dumps(dict(parameters=args,rows=probe(**args))),flush=True)
