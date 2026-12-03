"""v73: paired torsion perturbations and bending-force harmonics on v71 CFD."""
import argparse, os, sys, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
os.environ.setdefault('V71_OUT', '.')
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'v71'))
from combined import Full, FT, FB, WT, WB, NU

T=1/FB
B=200e-6
MASS=7800*.003*.00022/3

def period(s, t, e, v, J, M, Q=None, scale=1):
    start=np.r_[s.u.ravel(),s.v.ravel()]
    h=s.h; end=t+T; sums=np.zeros(12,complex); torque=0.; steps=0
    while t<end-1e-14:
        dt=min(scale*min(.25*h/max(abs(s.u).max(),abs(s.v).max(),1),.14*h*h/NU,1/FT/256),end-t)
        tm=t+dt/2; ep=e+.5*dt*v
        F,G,Mnew,Jnew,*_=s.advance(dt,ep,v,B*np.sin(WB*tm),B*WB*np.cos(WB*tm))
        sums+=(F*dt+Mnew-M)*np.exp(-1j*np.arange(12)*WB*tm)
        torque=max(torque,abs(G))
        if Q is not None:
            vn=v+(dt*(G-MASS*WT**2*ep-MASS*WT/Q*v)+Jnew-J)/MASS
            e+=dt*(v+vn)/2; v=vn
        J,M=Jnew,Mnew; t+=dt; steps+=1
    finish=np.r_[s.u.ravel(),s.v.ravel()]
    drift=np.linalg.norm(finish-start)/max(np.linalg.norm(finish),1e-30)
    return t,e,v,J,M,dict(drift=float(drift),steps=steps,raw_torque_max=float(torque),force_peak_N_per_m=(abs(sums)*np.r_[1,np.full(11,2)]/T).tolist())

def branch(args):
    dp,dx,scale,state,Q,amplitude,axis,sign=args
    s=Full(dx*1e-6,dp); t,J,M,u,w,p=state
    s.u=u.copy();s.v=w.copy();s.p=p.copy()
    e=sign*amplitude if axis==0 else 0.
    v=sign*amplitude*WT if axis==1 else 0.
    rows=[]
    for i in range(2):
        t,e,v,J,M,diag=period(s,t,e,v,J,M,Q,scale)
        rows.append([float(e/amplitude),float(v/(WT*amplitude)),diag['drift']])
    return dict(Q=Q,amplitude_um=amplitude*1e6,axis=axis,sign=sign,rows=rows)

def run(dp=800,dx=100,scale=1,warm=5,workers=4):
    s=Full(dx*1e-6,dp); t=J=M=0.; base=[]
    for i in range(warm):
        t,_,_,J,M,d=period(s,t,0.,0.,J,M,scale=scale);base.append(d)
        print('base',i+1,d['drift'],flush=True)
    state=(t,J,M,s.u,s.v,s.p)
    cases=[(dp,dx,scale,state,Q,a,axis,sign) for Q,a in [(100,1e-6),(500,1e-6),(100,.5e-6)] for axis in (0,1) for sign in (-1,1)]
    with ProcessPoolExecutor(max_workers=workers) as pool: branches=list(pool.map(branch,cases))
    maps=[]
    for Q,a in [(100,1.),(500,1.),(100,.5)]:
        group={(x['axis'],x['sign']):np.array(x['rows']) for x in branches if x['Q']==Q and x['amplitude_um']==a}
        for i in range(2):
            mat=np.column_stack([(group[j,1][i,:2]-group[j,-1][i,:2])/2 for j in (0,1)])
            maps.append(dict(Q=Q,amplitude_um=a,period=i+1,matrix=mat.tolist(),singular_values=np.linalg.svd(mat,compute_uv=False).tolist(),eig_abs=np.abs(np.linalg.eigvals(mat)).tolist(),odd_residual=float(max(np.linalg.norm(group[j,1][i,:2]+group[j,-1][i,:2]) for j in (0,1)))))
    return dict(dp=dp,dx=dx,scale=scale,base=base,branches=branches,maps=maps)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--warm',type=int,default=5);p.add_argument('--workers',type=int,default=4);p.add_argument('--dx',type=float,default=100);p.add_argument('--scale',type=float,default=1);p.add_argument('--dp',type=float,default=800);a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(a.dp,a.dx,a.scale,a.warm,a.workers),indent=2)+'\n')
