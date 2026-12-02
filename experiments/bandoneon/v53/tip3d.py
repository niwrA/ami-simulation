"""Static 3D MAC pressure projection. SI. No moving boundary or work prediction."""
import argparse,csv,time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu,cg,LinearOperator
from scipy.fft import dctn,idctn,dst,idst
ROOT=Path(__file__).resolve().parent
RHO=1.2; NU=1.81e-5/RHO

def slice_at(ax,s):
    return tuple(s if j==ax else slice(None) for j in range(3))

def shifted(a,mask,ax,d,comp,extruded):
    b=np.roll(a,-d,axis=ax);m=np.roll(mask,-d,axis=ax)
    sl=slice_at(ax,-1 if d==1 else 0);tang=ax!=comp
    mirror=tang and (d==-1 and ax in (1,2) or ax==1 and extruded)
    if ax==0 or mirror:b[sl]=a[sl];m[sl]=True
    else:m[sl]=False
    return np.where(m,b,-a if tang else 0.)

class Solver:
    def __init__(self,h,tip,dp,pressure="direct",include_reed=True,extruded_span_cells=None):
        self.h=h;self.dp=dp;self.tip=tip
        z=(np.arange(round(.005/h))+.5)*h-.0015
        y=(np.arange(extruded_span_cells if not tip and extruded_span_cells is not None else round((.0013 if tip else .0008)/h))+.5)*h
        x=(np.arange(round(.0015/h))+.5)*h
        Z,Y,X=np.meshgrid(z,y,x,indexing='ij');self.coords=(z,y,x)
        slot=(X<.0011-1e-12)&((Y<.0009-1e-12) if tip else True)
        plate=(Z>=0)&(Z<.0025)&~slot
        reed=(Z>=-.0003)&(Z<-.0001)&(X<.001-1e-12)&(Y<.0008-1e-12)
        self.fluid=~(plate|(reed if include_reed else False));f=self.fluid;self.n=int(f.sum());self.idx=np.full(f.shape,-1);self.idx[f]=np.arange(self.n)
        self.masks=[];self.vel=[];rows=[];cols=[];vals=[];diag=np.zeros(self.n);bc=np.zeros(self.n);self.edges=[]
        for ax in range(3):
            lo=slice_at(ax,slice(None,-1));hi=slice_at(ax,slice(1,None));mid=slice_at(ax,slice(1,-1))
            shape=list(f.shape);shape[ax]+=1;mask=np.zeros(shape,bool);mask[mid]=f[lo]&f[hi]
            if ax==0:mask[0]=f[0];mask[-1]=f[-1]
            self.masks.append(mask);self.vel.append(np.zeros(shape));self.edges.append((lo,hi,mid))
            a=self.idx[lo];b=self.idx[hi];g=(a>=0)&(b>=0);a=a[g];b=b[g]
            rows.extend([a,b]);cols.extend([b,a]);vals.extend([-np.ones(len(a)),-np.ones(len(a))]);np.add.at(diag,a,1);np.add.at(diag,b,1)
        for a,p in [(self.idx[0],dp),(self.idx[-1],0)]:
            a=a[a>=0];np.add.at(diag,a,2);np.add.at(bc,a,2*p)
        a=np.arange(self.n);rows.append(a);cols.append(a);vals.append(diag)
        self.matrix=coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(self.n,self.n)).tocsr();self.bc=bc;self.p=np.zeros(f.shape)
        self.pressure=pressure;self.iters=0;self.solves=0;self.residual=0.
        if pressure=="direct":self.factor=splu(self.matrix.tocsc())
        else:
            nz,ny,nx=f.shape;self.eig=4*(np.sin(np.pi*np.arange(1,nz+1)/(2*nz))[:,None,None]**2+np.sin(np.pi*np.arange(ny)/(2*ny))[None,:,None]**2+np.sin(np.pi*np.arange(nx)/(2*nx))[None,None,:]**2)
            self.preconditioner=LinearOperator(self.matrix.shape,matvec=self.precondition)
    def precondition(self,r):
        full=np.zeros(self.fluid.shape);full[self.fluid]=r
        z=dst(dctn(full,axes=(1,2),norm="ortho"),axis=0,norm="ortho")/self.eig
        return idctn(idst(z,axis=0,norm="ortho"),axes=(1,2),norm="ortho")[self.fluid]
    def solve_pressure(self,rhs):
        if self.pressure=="direct":return self.factor.solve(rhs)
        count=[0]
        def cb(x):count[0]+=1
        x,info=cg(self.matrix,rhs,x0=self.p[self.fluid],M=self.preconditioner,rtol=1e-10,atol=1e-12,maxiter=500,callback=cb)
        res=np.linalg.norm(self.matrix@x-rhs)/max(np.linalg.norm(rhs),1e-30);self.residual=max(self.residual,res);self.iters+=count[0];self.solves+=1
        if info or res>2e-10:raise RuntimeError(f"pressure solver failed {info} {res}")
        return x
    def predict(self,dt):
        h=self.h;u=self.vel
        center=[.5*(a[slice_at(ax,slice(None,-1))]+a[slice_at(ax,slice(1,None))]) for ax,a in enumerate(u)]
        pred=[]
        for comp,(a,mask) in enumerate(zip(u,self.masks)):
            lo,hi,mid=self.edges[comp];adv=0.;lap=0.
            for ax in range(3):
                if comp==ax:v=a
                else:
                    v=np.zeros_like(a);v[mid]=.5*(center[ax][lo]+center[ax][hi]);l=slice_at(comp,0);r=slice_at(comp,-1);v[l]=center[ax][l];v[r]=center[ax][r]
                plus=shifted(a,mask,ax,1,comp,not self.tip);minus=shifted(a,mask,ax,-1,comp,not self.tip)
                adv+=v*np.where(v>=0,a-minus,plus-a)/h;lap+=(plus+minus-2*a)/h**2
            pred.append(np.where(mask,a+dt*(NU*lap-adv),0.))
        return pred
    def step(self,dt):
        h=self.h;pred=self.predict(dt)
        div=sum(np.diff(a,axis=ax) for ax,a in enumerate(pred))/h
        p=self.p;p[self.fluid]=self.solve_pressure(self.bc-RHO*h*h/dt*div[self.fluid]);coef=dt/RHO/h
        for ax,(lo,hi,mid) in enumerate(self.edges):pred[ax][mid]-=coef*(p[hi]-p[lo])*self.masks[ax][mid]
        pred[0][0]-=2*coef*(p[0]-self.dp)*self.masks[0][0];pred[0][-1]+=2*coef*p[-1]*self.masks[0][-1];self.vel=pred
    def diagnostics(self):
        h=self.h;w=self.vel[0];y,x=self.coords[1:];Y,X=np.meshgrid(y,x,indexing='ij');k=round(.0015/h)
        plane=w[k];side=(X>=.001)&(Y<.0008);end=(Y>=.0008);main=~(side|end)
        q=lambda a:2*h*h*np.sum(a)
        div=sum(np.diff(a,axis=ax) for ax,a in enumerate(self.vel))/h
        return dict(qin_m3_s=q(w[0]),qout_m3_s=q(w[-1]),mouth_total_m3_s=q(plane),mouth_side_m3_s=q(plane[side]),mouth_end_m3_s=q(plane[end]),mouth_main_m3_s=q(plane[main]),max_div_s=float(np.max(abs(div[self.fluid]))),max_speed_m_s=max(float(np.max(abs(a))) for a in self.vel))

def run(dx,tip,dp,ms,seconds,pressure="direct"):
    h=dx*1e-6;start=time.monotonic();s=Solver(h,tip,dp,pressure);name=f'dx{dx:g}_{"tip" if tip else "extruded"}_p{dp:g}';state=ROOT/(name+'.npz');t=0.;steps=0
    if state.exists():
        with np.load(state) as f:s.vel=[f[f'v{i}'] for i in range(3)];s.p=f['p'];t=float(f['t']);steps=int(f['steps'])
    target=ms*1e-3
    while t<target-1e-15 and time.monotonic()-start<seconds:
        vmax=max(max(float(np.max(abs(a))) for a in s.vel),1.);dt=min(.25*h/vmax,.14*h*h/NU,target-t);s.step(dt);t+=dt;steps+=1
        if not np.isfinite(s.p).all():raise RuntimeError('nonfinite pressure')
    row=dict(dx_um=dx,tip=int(tip),pressure_pa=dp,fluid_cells=s.n,time_ms=t*1e3,steps=steps,**s.diagnostics(),elapsed_s=time.monotonic()-start)
    print("pressure",pressure,"solves",s.solves,"mean_iters",s.iters/max(s.solves,1),"max_res",s.residual,flush=True)
    np.savez_compressed(state,**{f'v{i}':v for i,v in enumerate(s.vel)},p=s.p,t=t,steps=steps)
    with (ROOT/(name+'.csv')).open('a') as f:
        w=csv.DictWriter(f,fieldnames=row)
        if f.tell()==0:w.writeheader()
        w.writerow(row)
    print(row,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dx',type=float,default=100);p.add_argument('--tip',action='store_true');p.add_argument('--dp',type=float,default=500);p.add_argument('--ms',type=float,default=.3);p.add_argument('--seconds',type=float,default=12);p.add_argument("--pressure",choices=["direct","fft"],default="direct");run(**vars(p.parse_args()))
