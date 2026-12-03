"""Verification of transient nonuniform staggered momentum operators."""
import argparse,json,os,sys,time
from pathlib import Path
import numpy as np
from transient import Grid,reed_grid,Solver,Momentum,dual_flux,NU,RHO,MU,B,WB
from nonuniform import slit

def slit_test(n):
    g=Grid(np.linspace(0,100e-6,n+1),np.linspace(0,1e-3,11),np.ones((10,n),bool)); s=Solver(g,320.)
    h=g.dx; x=g.xc; d=np.r_[h[0]/2,np.diff(x),h[-1]/2]; k=MU/d
    A=np.diag(k[:-1]+k[1:])-np.diag(k[1:-1],1)-np.diag(k[1:-1],-1)
    exact_discrete=np.linalg.solve(A,320000*h); s.v[:]=exact_discrete
    ux,uy,vx,vy=dual_flux(g,s.u,s.v); rhs=s.mv.rhs(s.v,vx,vy)
    err=float(np.max(abs(rhs+320000/RHO)))
    flux=float(np.dot(s.v[0],h)); analytic=320000*(100e-6)**3/(12*MU)
    assert err<1e-6
    return dict(n=n,flux=flux,analytic=analytic,relative_error=flux/analytic-1,max_acceleration_residual=err)

def dual_test(g):
    rng=np.random.default_rng(80);u=rng.normal(size=g.iu.shape)*g.iu;v=rng.normal(size=g.iv.shape)*g.iv
    u,v,*_=g.project(u,v,np.ones_like(u),np.ones_like(v),1e-7)
    ux,uy,vx,vy=dual_flux(g,u,v)
    a=ux[:,1:]-ux[:,:-1]+uy[1:]-uy[:-1];b=vx[:,1:]-vx[:,:-1]+vy[1:]-vy[:-1]
    err=max(np.max(abs(a[g.iu])),np.max(abs(b[g.iv])))
    assert err<1e-12
    return float(err)

def short(g,end=20e-6):
    s=Solver(g);t=0.;n=0;maxdiv=maxres=mismatch=0.;clock=time.monotonic(); F=M=qi=0.; impulse=0.
    while t<end-1e-14:
        d=min(s.timestep(),end-t);tm=t+d/2; F,J,qi,qo,res,div=s.advance(d,B*np.sin(WB*tm),B*WB*np.cos(WB*tm));impulse+=F*d+J-M;M=J;t+=d;n+=1;maxdiv=max(maxdiv,div);maxres=max(maxres,res);mismatch=max(mismatch,abs(qi-qo))
    return dict(cells=g.n,steps=n,time_s=float(t),elapsed_s=time.monotonic()-clock,final_raw_force=float(F),mean_corrected_force=float(impulse/t),final_flow=float(qi),max_div=maxdiv,max_residual=maxres,max_flux_mismatch=float(mismatch))

def uniform_test(root,dx=100,steps=50):
    os.environ.setdefault('V71_OUT','.');sys.path.insert(0,str(root/'experiments/bandoneon/v71'));import combined as c
    h=dx*1e-6; r=c.Full(h,800);g=Grid(np.r_[r.x-h/2,r.x[-1]+h/2],np.r_[r.y-h/2,r.y[-1]+h/2],r.fluid);s=Solver(g);t=0.;f=[];q=[]
    for _ in range(steps):
        d=min(s.timestep(),.25*h/max(abs(r.u).max(),abs(r.v).max(),1),.14*h*h/c.NU);tm=t+d/2;b=B*np.sin(WB*tm);bd=B*WB*np.cos(WB*tm)
        F,M,qi,*_=s.advance(d,b,bd);v=r.advance(d,0.,0.,b,bd);f.append([F,v[0]]);q.append([qi,v[5]]);t+=d
    def rel(a):
        a=np.array(a);return float(np.linalg.norm(a[:,0]-a[:,1])/max(np.linalg.norm(a[:,1]),1e-30))
    vel=lambda a,b:float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))
    return dict(dx=dx,steps=steps,time_s=float(t),force_rel_L2=rel(f),flow_rel_L2=rel(q),velocity_rel_L2=vel(np.r_[s.u.ravel(),s.v.ravel()],np.r_[r.u.ravel(),r.v.ravel()]))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    r=dict(slit=[slit_test(n) for n in (4,8,16,32)],dual=[dict(fine=dx,error=dual_test(reed_grid(dx))) for dx in (25,12.5,6.25)],uniform=[uniform_test(a.repo,dx) for dx in (100,50)],startup=[])
    for dx in (25,12.5,6.25):
        v=short(reed_grid(dx));r['startup'].append(dict(fine=dx,**v));print(v,flush=True)
    a.out.write_text(json.dumps(r,indent=2)+'\n')
