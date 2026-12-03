"""Experimental finite-volume staggered momentum predictor for v79 Grid.
First-order donor-cell momentum fluxes; explicit viscosity; two pressure projections.
No torsion, acoustic coupling or claim of converged reed forces.
"""
import argparse,json,time,sys
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import splu
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'v79'))
from nonuniform import Grid,reed_grid,RHO,MU
NU=MU/RHO; FB=6407.3/11; WB=2*np.pi*FB; B=148.5018008733691e-6; ETA=12.5e-9

def dual_flux(g,u,v):
    # Integrated primal fluxes; dual interfaces split each primal cell in half.
    U=u*g.dy[:,None]; V=v*g.dx[None,:]
    ux=np.zeros((len(g.dy),len(g.dx)+2)); ux[:,1:-1]=(U[:,:-1]+U[:,1:])/2
    uy=np.zeros((len(g.dy)+1,len(g.dx)+1)); uy[:,1:-1]=(V[:,:-1]+V[:,1:])/2; uy[:,0]=V[:,0]/2; uy[:,-1]=V[:,-1]/2
    vx=np.zeros((len(g.dy)+1,len(g.dx)+1)); vx[1:-1]=(U[:-1]+U[1:])/2; vx[0]=U[0]/2; vx[-1]=U[-1]/2
    vy=np.empty((len(g.dy)+2,len(g.dx))); vy[1:-1]=(V[:-1]+V[1:])/2; vy[0]=V[0]; vy[-1]=V[-1]
    return ux,uy,vx,vy

class Momentum:
    def __init__(self,x,y,xe,ye,mask,component):
        self.mask=mask; self.vol=np.diff(ye)[:,None]*np.diff(xe)[None,:]; self.component=component
        self.sides=[]
        for axis,centers,edges,tangent in [(1,x,xe,component=='v'),(0,y,ye,component=='u')]:
            for sign in (-1,1):
                nb=np.roll(mask,-sign,axis=axis); end=[slice(None)]*2;end[axis]=0 if sign==-1 else -1;end=tuple(end);nb[end]=False
                distance=np.ones_like(centers)
                if sign==-1: distance[1:]=np.diff(centers)
                else: distance[:-1]=np.diff(centers)
                distance[0 if sign==-1 else -1]=1.
                wall=centers-edges[:-1] if sign==-1 else edges[1:]-centers
                # Tangential no-slip at dual interface; normal no-slip at blocked face node.
                dist=distance.reshape((1,-1) if axis==1 else (-1,1)); wall=wall.reshape((1,-1) if axis==1 else (-1,1))
                d=np.where(nb,dist,wall if tangent else dist); area=np.diff(ye)[:,None] if axis==1 else np.diff(xe)[None,:]
                k=np.divide(area,d,out=np.zeros(mask.shape),where=d>0); k[~mask]=0
                # Open y reservoir: zero diffusive gradient, not a no-slip wall.
                if axis==0: k[end]=0
                self.sides.append((axis,sign,nb,k,end))
        self.rate=sum(k for _,_,_,k,_ in self.sides)/self.vol
    def rhs(self,a,fx,fy):
        # Shared face fluxes: donor from either adjacent active node, zero at solid nodes.
        # External y reservoir extrapolates the nearest transported velocity.
        px=np.pad(a,((0,0),(1,1))); py=np.pad(a,((1,1),(0,0)),mode='edge')
        X=fx*np.where(fx>=0,px[:,:-1],px[:,1:]); Y=fy*np.where(fy>=0,py[:-1],py[1:]); adv=X[:,1:]-X[:,:-1]+Y[1:]-Y[:-1]
        visc=np.zeros_like(a)
        for axis,sign,nb,k,end in self.sides:
            neighbor=np.where(nb,np.roll(a,-sign,axis=axis),0.); visc+=k*(neighbor-a)
        return np.where(self.mask,(NU*visc-adv)/self.vol,0.)

class Solver:
    def __init__(self,g,dp=800.):
        self.g=g; self.dp=dp; self.u,self.v=g.unpack(np.zeros(len(g.a))); self.p=np.zeros(g.n)
        self.mu=Momentum(g.x,g.yc,g.xdual,g.y,g.iu,'u'); self.mv=Momentum(g.xc,g.y,g.x,g.ydual,g.iv,'v')
        self.one=np.ones(len(g.a)); self.lu=splu(g.matrix(self.one)); self.bc=np.zeros(len(g.a)); self.bc[g.a<0]=dp/g.dist[g.a<0]
        self.diff_dt=.56/(NU*max(self.mu.rate.max(),self.mv.rate.max()))
    def timestep(self):
        g=self.g; ux,uy,vx,vy=dual_flux(g,self.u,self.v)
        def rate(x,y,m): return np.max(((abs(x[:,:-1])+abs(x[:,1:])+abs(y[:-1])+abs(y[1:]))/m.vol)[m.mask])
        return min(self.diff_dt,.5/max(rate(ux,uy,self.mu),rate(vx,vy,self.mv),1.),1/6407.3/256)
    def advance(self,dt,b,bd):
        g=self.g; ux,uy,vx,vy=dual_flux(g,self.u,self.v)
        u=self.u+dt*self.mu.rhs(self.u,ux,uy); v=self.v+dt*self.mv.rhs(self.v,vx,vy)
        w=g.pack(u,v)+dt/RHO*self.bc
        p=self.lu.solve(-RHO/dt*g.divergence_integral(w*g.area)); w-=dt/RHO*g.gradient(p); u,v=g.unpack(w)
        cu,cv=g.mask(b); au=1/(1+dt*cu/ETA); av=1/(1+dt*cv/ETA); target=-bd
        self.u,self.v,pc,res,div=g.project(u*au,v*av+(1-av)*target,av=av,au=au,dt=dt); self.p=p+pc
        F=np.sum(RHO*self.mv.vol*cv*(target-self.v)/ETA); M=-np.sum(RHO*self.mv.vol*cv*self.v)
        qin=np.dot(self.v[0],g.dx); qout=np.dot(self.v[-1],g.dx)
        if not np.isfinite([F,M,qin,qout,res,div]).all() or res>1e-9 or div>1e-5: raise RuntimeError('invalid projection')
        return F,M,qin,qout,res,div

def run(g,steps=0):
    periods=1
    s=Solver(g); t=M=0.; H=np.arange(25); T=1/FB; z=np.zeros(25,complex); q=z.copy(); n=0; maxdiv=maxres=mismatch=0.; peak=0.; begin=time.monotonic(); dtmin=float('inf'); dtmax=0.
    while t<T*periods-1e-14 and (not steps or n<steps):
        d=min(s.timestep(),T*periods-t); tm=t+d/2; F,Mnew,qi,qo,res,div=s.advance(d,B*np.sin(WB*tm),B*WB*np.cos(WB*tm)); ph=np.exp(-1j*H*WB*tm);z+=(F*d+Mnew-M)*ph;q+=qi*d*ph;M=Mnew;t+=d;n+=1
        maxdiv=max(maxdiv,div);maxres=max(maxres,res);mismatch=max(mismatch,abs(qi-qo));peak=max(peak,abs(F));dtmin=min(dtmin,d);dtmax=max(dtmax,d)
        if n%500==0: print('steps',n,'time',t,'elapsed',time.monotonic()-begin,flush=True)
    full=abs(t-T*periods)<1e-12; f=np.r_[1,np.full(24,2)]/t
    return dict(cells=g.n,steps=n,time_s=t,complete=bool(full),elapsed_s=time.monotonic()-begin,dt_min=dtmin,dt_max=dtmax,max_div=maxdiv,max_residual=maxres,max_flux_mismatch=mismatch,force_peak=peak,force=np.column_stack([(z*f).real,(z*f).imag]).tolist() if full else None,flow=np.column_stack([(q*f).real,(q*f).imag]).tolist() if full else None)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fine',type=float,default=25);p.add_argument('--steps',type=int,default=0);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=run(reed_grid(a.fine),a.steps);a.out.write_text(json.dumps(r,indent=2)+'\n');print({k:v for k,v in r.items() if k not in ('force','flow')})
