"""Projection, slit-flow and v71 second-projection equivalence tests."""
import argparse,json,os,sys,time
from pathlib import Path
import numpy as np
from nonuniform import Grid,reed_grid,slit,RHO

def graded_test(fine):
    g=reed_grid(fine); rng=np.random.default_rng(79); dt=1e-7
    # Prescribed moving mask at one representative position, arbitrary provisional velocity.
    cu,cv=g.mask(148.5e-6); au=1/(1+dt*cu/12.5e-9); av=1/(1+dt*cv/12.5e-9)
    u=rng.normal(size=g.iu.shape)*g.iu;v=rng.normal(size=g.iv.shape)*g.iv
    start=time.perf_counter(); un,vn,p,res,div=g.project(u,v,au,av,dt); elapsed=time.perf_counter()-start
    qin=np.dot(vn[0],g.dx);qout=np.dot(vn[-1],g.dx)
    # Recover a known discrete gradient field; proves sign and algebra, not PDE accuracy.
    p0=rng.normal(size=g.n); w=dt/RHO*g.pack(au,av)*g.gradient(p0); u,v=g.unpack(w)
    un,vn,p,rr,dd=g.project(u,v,au,av,dt)
    rec=np.linalg.norm(p-p0)/np.linalg.norm(p0)
    assert res<1e-10 and rec<1e-9 and div<1e-6 and abs(qin-qout)<1e-12
    return dict(fine_um=fine,nx=len(g.dx),ny=len(g.dy),cells=g.n,all_cells=len(g.dx)*len(g.dy),gap_cells=int(np.sum((g.xc>.0015)&(g.xc<.0016))),projection_seconds=elapsed,residual=res,max_div_per_s=div,flux_mismatch_m2_s=float(abs(qin-qout)),gradient_recovery_error=float(rec))

def uniform_test(root,dx,steps=8):
    os.environ.setdefault('V71_OUT','.');sys.path.insert(0,str(root/'experiments/bandoneon/v71'))
    import combined as c
    h=dx*1e-6;s=c.Full(h,800);r=c.Full(h,800)
    g=Grid(np.r_[s.x-h/2,s.x[-1]+h/2],np.r_[s.y-h/2,s.y[-1]+h/2],s.fluid)
    t=0.; errors=[]
    for _ in range(steps):
        dt=min(.25*h/max(abs(s.u).max(),abs(s.v).max(),1),.14*h*h/c.NU,1/c.FT/256);tm=t+dt/2;B=148.5018008733691e-6;b=B*np.sin(c.WB*tm);bd=B*c.WB*np.cos(c.WB*tm)
        s.step(dt);cu,cv=g.mask(b);cr,vr=s.masks(0,b);au=1/(1+dt*cu/s.eta);av=1/(1+dt*cv/s.eta)
        u=s.u*au;v=s.v*av+(1-av)*(-bd);un,vn,p,res,div=g.project(u,v,au,av,dt)
        s.p[s.fluid]+=p;s.u=un;s.v=vn
        r.advance(dt,0.,0.,b,bd);t+=dt
        rel=lambda a,b:float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))
        errors.append([max(abs(cu-cr).max(),abs(cv-vr).max()),rel(np.r_[s.u.ravel(),s.v.ravel()],np.r_[r.u.ravel(),r.v.ravel()]),rel(s.p,r.p),res,div])
    e=np.max(errors,axis=0);assert max(e[:4])<1e-9 and e[4]<1e-6
    return dict(dx_um=dx,steps=steps,mask_max_abs=float(e[0]),velocity_rel_L2=float(e[1]),pressure_rel_L2=float(e[2]),residual=float(e[3]),max_div_per_s=float(e[4]))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=dict(slit=[slit(np.linspace(0,100e-6,n+1)) for n in (4,8,16,32)]+[slit(np.r_[0,np.cumsum([6.25,12.5,31.25,31.25,12.5,6.25])]*1e-6)],graded=[graded_test(h) for h in (25,12.5,6.25)],uniform=[uniform_test(a.repo,h) for h in (100,50,25)])
    a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
