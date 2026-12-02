"""Prescribed 3D moving reed patch, implicit Brinkman mobility projection.
Diagnostic only: voxel plate, diffuse reed, artificial root symmetry, no FSI.
"""
import argparse,csv,time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu,cg,LinearOperator
from tip3d import Solver,RHO,NU,ROOT,slice_at

class Moving(Solver):
    def __init__(self,h,tip,dp,refresh=25,pressure="lagged",extruded_span_cells=None):
        super().__init__(h,tip,dp,'fft',include_reed=False,extruded_span_cells=extruded_span_cells)
        self.pressure_strategy=pressure;self.refresh=refresh;self.calls=0;self.its=0;self.maxres=0.;self.refactors=0;self.factor=None
        self.active=[];self.facecoords=[]
        for ax,(lo,hi,mid) in enumerate(self.edges):
            a=self.idx[lo];b=self.idx[hi];g=(a>=0)&(b>=0);self.active.append((a[g],b[g],g,mid))
            co=list(self.coords);co[ax]=co[ax][0]-h/2+np.arange(len(co[ax])+1)*h
            self.facecoords.append(np.meshgrid(*co,indexing='ij',sparse=True))
        self.ai=np.concatenate([a for a,b,g,mid in self.active]);self.bi=np.concatenate([b for a,b,g,mid in self.active])
        self.rows=np.r_[np.arange(self.n),self.ai,self.bi];self.cols=np.r_[np.arange(self.n),self.bi,self.ai]
        self.inids=self.idx[0].ravel();self.outids=self.idx[-1].ravel()
    def fractions(self,z):
        h=self.h;out=[]
        # z is elevation, physical vertical coordinate is negative z.
        for (Z,Y,X),mask in zip(self.facecoords,self.masks):
            fx=np.clip((.001-X+h/2)/h,0,1)
            fy=np.clip((.0008-Y+h/2)/h,0,1) if self.tip else 1.
            fz=np.maximum(0,np.minimum(Z+h/2,-z)-np.maximum(Z-h/2,-z-.0002))/h
            out.append(fx*fy*fz*mask)
        return out
    def advance(self,dt,z,v,eta):
        h=self.h;target=-v;chi=self.fractions(z);a=[1/(1+dt*c/eta) for c in chi]
        u=self.predict(dt);u=[aa*uu for aa,uu in zip(a,u)];u[0]+=(1-a[0])*target
        w=np.concatenate([a[ax][mid][g] for ax,(aa,bb,g,mid) in enumerate(self.active)])
        diag=np.bincount(self.ai,weights=w,minlength=self.n)+np.bincount(self.bi,weights=w,minlength=self.n)
        diag[self.inids]+=2*a[0][0].ravel();diag[self.outids]+=2*a[0][-1].ravel()
        mat=coo_matrix((np.r_[diag,-w,-w],(self.rows,self.cols)),shape=(self.n,self.n)).tocsr()
        div=sum(np.diff(uu,axis=ax) for ax,uu in enumerate(u))/h
        rhs=-RHO*h*h/dt*div[self.fluid];rhs[self.inids]+=2*self.dp*a[0][0].ravel()
        if self.pressure_strategy=="lagged":
            if self.factor is None or self.calls%self.refresh==0:
                self.factor=splu(mat.tocsc());self.refactors+=1
            pre=LinearOperator(mat.shape,matvec=self.factor.solve)
        else:
            scale=np.sqrt(self.matrix.diagonal()/diag)
            pre=LinearOperator(mat.shape,matvec=lambda r:scale*self.precondition(scale*r))
        count=[0]
        def cb(x):count[0]+=1
        p,info=cg(mat,rhs,x0=self.p[self.fluid],M=pre,rtol=1e-10,atol=1e-12,maxiter=60 if self.pressure_strategy=="lagged" else 500,callback=cb)
        res=np.linalg.norm(mat@p-rhs)/max(np.linalg.norm(rhs),1e-30)
        if info or res>2e-10:
            if self.pressure_strategy=="fft":raise RuntimeError(f"scaled FFT pressure solver failed: {info}, {res}")
            self.factor=splu(mat.tocsc());self.refactors+=1;p=self.factor.solve(rhs);res=np.linalg.norm(mat@p-rhs)/max(np.linalg.norm(rhs),1e-30)
        self.calls+=1;self.its+=count[0];self.maxres=max(self.maxres,res);self.p[self.fluid]=p;p=self.p
        coef=dt/RHO/h
        for ax,(lo,hi,mid) in enumerate(self.edges):u[ax][mid]-=coef*(p[hi]-p[lo])*self.masks[ax][mid]*a[ax][mid]
        u[0][0]-=2*coef*(p[0]-self.dp)*self.masks[0][0]*a[0][0];u[0][-1]+=2*coef*p[-1]*self.masks[0][-1]*a[0][-1];self.vel=u
        reaction=-2*RHO*h**3*np.sum(chi[0]*(target-u[0]))/eta
        mom=2*RHO*h**3*np.sum(chi[0]*u[0])
        slip=np.sqrt(np.sum(chi[0]*(target-u[0])**2)/max(chi[0].sum(),1e-30))
        return reaction,mom,slip

def run(dx,tip,dp,cycles,seconds,eta,pressure="lagged"):
    h=dx*1e-6;s=Moving(h,tip,dp,pressure=pressure);A=20e-6;offset=100e-6;freq=3520.;T=1/freq;omega=2*np.pi*freq
    name=f'moving_dx{dx:g}_{"tip" if tip else "extruded"}_p{dp:g}';path=ROOT/(name+'.npz');csvpath=ROOT/(name+'.csv');t=0.;c=1;hist=[];steps=0
    if path.exists():
        with np.load(path) as f:s.vel=[f[f'v{i}'] for i in range(3)];s.p=f['p'];t=float(f['t']);c=int(f['cycle']);hist=f['history'].tolist()
    start=time.monotonic()
    while c<=cycles and time.monotonic()-start<seconds:
        vmax=max(max(float(np.max(abs(a))) for a in s.vel),1.);dt=min(.25*h/vmax,.14*h*h/NU,T/256,c*T-t);tm=t+dt/2;z=offset+A*np.sin(omega*tm);v=A*omega*np.cos(omega*tm)
        r,m,slip=s.advance(dt,z,v,eta*1e-6);hist.append([tm,dt,v,r,m,slip,2*h*h*s.vel[0][0].sum()]);t+=dt;steps+=1
        if not np.isfinite(r):raise RuntimeError('nonfinite force')
        if t>=c*T-1e-14:
            a=np.array(hist);w=np.sum(-a[:,2]*a[:,3]*a[:,1]);corr=np.sum(-a[:,2]*np.gradient(a[:,4],a[:,0])*a[:,1]);q=np.average(a[:,6],weights=a[:,1]);row=dict(dx_um=dx,tip=int(tip),pressure_pa=dp,cycle=c,frequency_hz=freq,offset_um=100,amplitude_um=20,eta_us=eta,fluid_cells=s.n,reaction_work_nJ=w*1e9,corrected_work_nJ=(w+corr)*1e9,mean_slip_m_s=np.average(a[:,5],weights=a[:,1]),mean_flow_mL_s=q*1e6,alternating_flow_mL_s=1e6*np.sqrt(np.average((a[:,6]-q)**2,weights=a[:,1])),steps=len(a))
            with csvpath.open('a') as f:
                writer=csv.DictWriter(f,fieldnames=row)
                if f.tell()==0:writer.writeheader()
                writer.writerow(row)
            np.savez_compressed(ROOT/(name+f'_cycle{c}.npz'),history=a);print(row,flush=True);c+=1;hist=[]
    np.savez_compressed(path,**{f'v{i}':v for i,v in enumerate(s.vel)},p=s.p,t=t,cycle=c,history=np.array(hist).reshape(-1,7))
    print(name,'cycles',c-1,'time_ms',t*1e3,'steps',steps,'mean_iterations',s.its/max(s.calls,1),'max_residual',s.maxres,'refactors',s.refactors,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dx',type=float,default=100);p.add_argument('--tip',action='store_true');p.add_argument('--dp',type=float,default=500);p.add_argument('--cycles',type=int,default=3);p.add_argument('--seconds',type=float,default=12);p.add_argument('--eta',type=float,default=.0125);p.add_argument("--pressure",choices=["lagged","fft"],default="lagged");run(**vars(p.parse_args()))
