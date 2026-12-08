"""Experimental 2D fixed-geometry incompressible MAC-grid pressure projection.
First-order donor-cell convection; no-slip voxel walls; pressure reservoirs.
Not moving-boundary CFD; no force/work prediction is claimed.
"""
from pathlib import Path
import argparse, csv, time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

ROOT=Path(__file__).parent
RHO=1.2; NU=1.81e-5/RHO

class Solver:
    def __init__(self, fluid, h, dp):
        self.h=h; self.fluid=fluid; self.dp=dp
        ny,nx=fluid.shape; self.ny=ny; self.nx=nx
        iu=np.zeros((ny,nx+1),bool); iu[:,1:-1]=fluid[:,:-1]&fluid[:,1:]
        iv=np.zeros((ny+1,nx),bool); iv[1:-1]=fluid[:-1]&fluid[1:]; iv[0]=fluid[0];iv[-1]=fluid[-1]
        self.iu=iu; self.iv=iv
        self.u=np.zeros(iu.shape);self.v=np.zeros(iv.shape)
        idx=np.full(fluid.shape,-1); idx[fluid]=np.arange(fluid.sum()); self.idx=idx
        rows=[];cols=[];vals=[]; diag=np.zeros(fluid.sum()); bc=np.zeros(fluid.sum())
        for a,b in [(idx[:,:-1],idx[:,1:]),(idx[:-1,:],idx[1:,:])]:
            good=(a>=0)&(b>=0); a=a[good];b=b[good]
            rows.extend([a,b]); cols.extend([b,a]); vals.extend([-np.ones(len(a)),-np.ones(len(b))]);np.add.at(diag,a,1);np.add.at(diag,b,1)
        for a,pressure in [(idx[0],dp),(idx[-1],0.)]:
            a=a[a>=0];np.add.at(diag,a,2);np.add.at(bc,a,2*pressure)
        a=np.arange(len(diag));rows.append(a);cols.append(a);vals.append(diag)
        self.factor=splu(coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(len(a),len(a))).tocsc());self.bc=bc
        self.p=np.zeros(fluid.shape)

    @staticmethod
    def neighbor(a,mask,axis,direction,tangential=False,reservoir=False):
        # For a tangential face adjacent to solid, reflect velocity in the wall.
        # For a normal face, adjacent solid face is itself zero.
        b=np.roll(a,-direction,axis=axis); m=np.roll(mask,-direction,axis=axis)
        end=[slice(None)]*2;end[axis]=-1 if direction==1 else 0;end=tuple(end)
        m[end]=reservoir
        if reservoir: b[end]=a[end]
        return np.where(m,b,-a if tangential else 0.)

    def transport(self,a,mask,axis,c,component):
        tangent=(component=='v' if axis==1 else component=='u');reservoir=axis==0
        lo=self.neighbor(a,mask,axis,-1,tangent,reservoir);hi=self.neighbor(a,mask,axis,1,tangent,reservoir)
        d0=a-lo;d1=hi-a
        donor=np.where(c>=0,d0,d1)
        scheme=getattr(self,'scheme','donor')
        if scheme=='donor':return c*donor/self.h
        if scheme=='blend':return c*(.5*donor+.25*(d0+d1))/self.h
        sl=np.where(d0*d1>0,np.sign(d0)*np.minimum(abs(d0),abs(d1)),0.)*mask
        ml=np.roll(mask,1,axis=axis);mh=np.roll(mask,-1,axis=axis)
        ix=[slice(None)]*2;ix[axis]=0;ml[tuple(ix)]=False;ix[axis]=-1;mh[tuple(ix)]=False
        sl*=ml&mh
        corr=np.where(c>=0,.5*(sl-np.roll(sl,1,axis=axis))*ml,-.5*(np.roll(sl,-1,axis=axis)-sl)*mh)
        return c*(donor+corr)/self.h

    def step(self,dt):
        u,v=self.u,self.v; h=self.h;iu,iv=self.iu,self.iv
        # Interpolate advecting transverse velocity at each staggered face.
        vu=np.zeros_like(u);vu[:,1:-1]=.25*(v[:-1,:-1]+v[1:,:-1]+v[:-1,1:]+v[1:,1:])
        uv=np.zeros_like(v);uv[1:-1]=.25*(u[:-1,:-1]+u[:-1,1:]+u[1:,:-1]+u[1:,1:]);uv[0]=.5*(u[0,:-1]+u[0,1:]);uv[-1]=.5*(u[-1,:-1]+u[-1,1:])
        def advance(a,mask,advx,advy,component):
            e=self.neighbor(a,mask,1,1,component=='v'); w=self.neighbor(a,mask,1,-1,component=='v')
            s=self.neighbor(a,mask,0,1,component=='u',True);n=self.neighbor(a,mask,0,-1,component=='u',True)
            adv=self.transport(a,mask,1,advx,component)+self.transport(a,mask,0,advy,component)
            lap=(e+w+s+n-4*a)/h**2
            return np.where(mask,a+dt*(NU*lap-adv),0.)
        us=advance(u,iu,u,vu,'u'); vs=advance(v,iv,uv,v,'v')
        div=(us[:,1:]-us[:,:-1]+vs[1:]-vs[:-1])/h
        p=self.p;p[self.fluid]=self.factor.solve(self.bc-RHO*h*h/dt*div[self.fluid])
        us[:,1:-1]-=dt/RHO/h*(p[:,1:]-p[:,:-1])*iu[:,1:-1]
        vs[1:-1]-=dt/RHO/h*(p[1:]-p[:-1])*iv[1:-1]
        vs[0]-=2*dt/RHO/h*(p[0]-self.dp)*iv[0];vs[-1]-=2*dt/RHO/h*(0-p[-1])*iv[-1]
        self.u=us;self.v=vs

    def diagnostics(self):
        h=self.h;u=self.u;v=self.v
        uc=(u[:,1:]+u[:,:-1])/2;vc=(v[1:]+v[:-1])/2
        speed=np.hypot(uc,vc);div=(u[:,1:]-u[:,:-1]+v[1:]-v[:-1])/h
        return h*v[0].sum(),h*v[-1].sum(),speed.max(),abs(div[self.fluid]).max(),speed


def run(case,dx,z=0.,duration=.0005,dp=500.):
    if case=='slit':
        nx=round(.0001/dx);ny=round(.001/dx);x=(np.arange(nx)+.5-nx/2)*dx;y=(np.arange(ny)+.5)*dx
        fluid=np.ones((ny,nx),bool)
    else:
        nx=round(.0012/dx);ny=round(.005/dx);x=(np.arange(nx)+.5-nx/2)*dx;y=(np.arange(ny)+.5)*dx-.0015
        X,Y=np.meshgrid(x,y);fluid=~(((X>=50e-6)&(Y>=0)&(Y<.0025))|((X<=-50e-6)&(Y>=-z-.0004)&(Y< -z)))
        fluid[:,[0,-1]]=False # same lateral wall location as v22 LBM, to voxel accuracy
    s=Solver(fluid,dx,dp);t=0;steps=0;last=0; hist=[];start=time.time()
    while t<duration:
        umax=max(abs(s.u).max(),abs(s.v).max(),1.)
        dt=min(.22*dx/umax,.15*dx*dx/NU,duration-t)
        s.step(dt);t+=dt;steps+=1
        if not (np.isfinite(s.u).all() and np.isfinite(s.v).all()):raise RuntimeError('nonfinite velocity')
        if t>=last or t>=duration:
            qin,qout,vmax,div,speed=s.diagnostics();hist.append((t,qin,qout,vmax,div));last+=duration/20
    h=np.array(hist);qin,qout,vmax,div,speed=s.diagnostics();drift=abs(h[-1,1]-h[-2,1])/max(abs(qin),1e-30)
    exact=dp*(nx*dx)**3/(12*RHO*NU*(ny*dx)) if case=='slit' else np.nan
    row=[case,dx*1e6,z*1e3,dp,steps,t*1e3,qin,qout,abs(qin-qout)/max(abs(qin),1e-30),drift,vmax,div,exact,(qin/exact-1)*100 if case=='slit' else np.nan,time.time()-start]
    print(row,flush=True)
    return row,(x,y,fluid,speed,s.p.copy(),h)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--case',choices=['slit','edge']);ap.add_argument('--dx',type=float,default=25.);ap.add_argument('--offset',type=float,default=0.);ap.add_argument('--ms',type=float,default=.5);ap.add_argument('--pressure',type=float,default=500.);a=ap.parse_args()
    row,field=run(a.case,a.dx*1e-6,a.offset*1e-3,a.ms*1e-3,a.pressure)
    f=ROOT/'bandoneon_v22_projection.csv';new=not f.exists()
    with f.open('a') as o:
        w=csv.writer(o)
        if new:w.writerow(['case','dx_um','offset_mm','dp_pa','steps','time_ms','qin_m2_s','qout_m2_s','flux_mismatch','late_flow_drift','max_speed_ms','max_div_per_s','poiseuille_flow_m2_s','poiseuille_error_percent','elapsed_s'])
        w.writerow(row)
    x,y,fluid,speed,p,h=field
    np.savez_compressed(ROOT/f'v22_projection_{a.case}_{a.dx:g}_{a.offset:g}.npz',x=x,y=y,fluid=fluid,speed=speed,p=p,history=h)
