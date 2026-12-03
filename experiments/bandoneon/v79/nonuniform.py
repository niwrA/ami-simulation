"""Conservative nonuniform Cartesian pressure projection; no time evolution.
SI units, unit axial span. Cell-centered pressure, face-normal velocities.
Zero Dirichlet pressure correction on y boundaries, impermeable other faces.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

RHO=1.2
MU=1.81e-5

def segments(spec):
    out=[spec[0][0]]
    for a,b,h in spec:
        assert abs(a-out[-1])<1e-8
        out.extend(np.linspace(a,b,int(np.ceil((b-a)/h))+1)[1:])
    return np.array(out)*1e-6

def reed_grid(fine=12.5):
    # Fix the physical side walls at the v71 25 um inner wall locations.
    xp=segments([(0,1200,100),(1200,1400,50),(1400,1700,fine),
                 (1700,1900,50),(1900,2175,100)])
    x=np.r_[-xp[:0:-1],xp]
    y=segments([(-1500,-800,100),(-800,-550,50),(-550,200,fine),
                (200,2300,50),(2300,2700,25),(2700,3500,100)])
    X,Y=np.meshgrid((x[:-1]+x[1:])/2,(y[:-1]+y[1:])/2)
    fluid=~((abs(X)>=.0016)&(Y>=0)&(Y<.0025))
    return Grid(x,y,fluid)

class Grid:
    def __init__(self,x,y,fluid):
        self.x=np.asarray(x); self.y=np.asarray(y); self.fluid=np.asarray(fluid,bool)
        self.dx=np.diff(x); self.dy=np.diff(y); self.xc=(x[1:]+x[:-1])/2; self.yc=(y[1:]+y[:-1])/2
        ny,nx=self.fluid.shape
        assert (ny,nx)==(len(self.dy),len(self.dx)) and min(self.dx.min(),self.dy.min())>0
        idx=np.full((ny,nx),-1); idx[self.fluid]=np.arange(self.fluid.sum()); self.idx=idx; self.n=int(self.fluid.sum())
        self.iu=np.zeros((ny,nx+1),bool); self.iv=np.zeros((ny+1,nx),bool)
        self.iu[:,1:-1]=self.fluid[:,:-1]&self.fluid[:,1:]
        self.iv[1:-1]=self.fluid[:-1]&self.fluid[1:]; self.iv[0]=self.fluid[0]; self.iv[-1]=self.fluid[-1]
        ax=np.full(self.iu.shape,-1); bx=ax.copy(); ax[:,1:]=idx; bx[:,:-1]=idx
        ay=np.full(self.iv.shape,-1); by=ay.copy(); ay[1:]=idx; by[:-1]=idx
        du=np.r_[self.dx[0]/2,np.diff(self.xc),self.dx[-1]/2]
        dv=np.r_[self.dy[0]/2,np.diff(self.yc),self.dy[-1]/2]
        self.a=np.r_[ax[self.iu],ay[self.iv]]; self.b=np.r_[bx[self.iu],by[self.iv]]
        self.area=np.r_[np.broadcast_to(self.dy[:,None],self.iu.shape)[self.iu],np.broadcast_to(self.dx[None,:],self.iv.shape)[self.iv]]
        self.dist=np.r_[np.broadcast_to(du[None,:],self.iu.shape)[self.iu],np.broadcast_to(dv[:,None],self.iv.shape)[self.iv]]
        self.vol=(self.dy[:,None]*self.dx[None,:])[self.fluid]
        self.aa=self.a>=0; self.bb=self.b>=0; self.inner=self.aa&self.bb
        self.boundary=~self.inner
        self.xdual=np.r_[x[0],self.xc,x[-1]]; self.ydual=np.r_[y[0],self.yc,y[-1]]
    def pack(self,u,v): return np.r_[u[self.iu],v[self.iv]]
    def unpack(self,w):
        u=np.zeros(self.iu.shape);v=np.zeros(self.iv.shape); k=int(self.iu.sum());u[self.iu]=w[:k];v[self.iv]=w[k:];return u,v
    def divergence_integral(self,q):
        return np.bincount(self.a[self.aa],weights=q[self.aa],minlength=self.n)-np.bincount(self.b[self.bb],weights=q[self.bb],minlength=self.n)
    def gradient(self,p):
        pa=np.zeros(len(self.a)); pb=pa.copy(); pa[self.aa]=p[self.a[self.aa]];pb[self.bb]=p[self.b[self.bb]]
        return (pb-pa)/self.dist
    def matrix(self,mob):
        w=mob*self.area/self.dist; a=self.a[self.inner]; b=self.b[self.inner]; v=w[self.inner]; i=np.arange(self.n)
        d=np.bincount(self.a[self.aa],weights=w[self.aa],minlength=self.n)+np.bincount(self.b[self.bb],weights=w[self.bb],minlength=self.n)
        return coo_matrix((np.r_[d,-v,-v],(np.r_[i,a,b],np.r_[i,b,a])),shape=(self.n,self.n)).tocsc()
    def project(self,u,v,au,av,dt):
        vel=self.pack(u,v); mob=self.pack(au,av); assert dt>0 and np.all(mob>0)
        A=self.matrix(mob); rhs=-RHO/dt*self.divergence_integral(vel*self.area); p=spsolve(A,rhs)
        new=vel-dt/RHO*mob*self.gradient(p); un,vn=self.unpack(new)
        residual=np.linalg.norm(A@p-rhs)/max(np.linalg.norm(rhs),1e-300)
        div=np.max(abs(self.divergence_integral(new*self.area)/self.vol))
        return un,vn,p,float(residual),float(div)
    def mask(self,b,mean=.0001,width=.003,thickness=.00022):
        # Exact rectangle overlap with staggered dual control volumes, no twist.
        def frac(x,y):
            fx=np.maximum(0,np.minimum(x[1:],width/2)-np.maximum(x[:-1],-width/2))/np.diff(x)
            fy=np.maximum(0,np.minimum(y[1:],-mean-b)-np.maximum(y[:-1],-mean-b-thickness))/np.diff(y)
            return fy[:,None]*fx[None,:]
        return frac(self.xdual,self.y)*self.iu,frac(self.x,self.ydual)*self.iv


def slit(edges,gradient=800/.0025):
    """Steady fully developed planar Poiseuille velocity, no-slip walls."""
    h=np.diff(edges); x=(edges[:-1]+edges[1:])/2; d=np.r_[h[0]/2,np.diff(x),h[-1]/2]; k=MU/d
    A=np.diag(k[:-1]+k[1:])-np.diag(k[1:-1],1)-np.diag(k[1:-1],-1)
    u=np.linalg.solve(A,gradient*h); exact=gradient*(x-edges[0])*(edges[-1]-x)/(2*MU)
    q=np.dot(u,h); qe=gradient*(edges[-1]-edges[0])**3/(12*MU)
    return dict(cells=len(h),min_um=float(h.min()*1e6),max_um=float(h.max()*1e6),flow=float(q),exact_flow=float(qe),flow_error_percent=float(100*(q/qe-1)),velocity_rel_L2=float(np.linalg.norm((u-exact)*np.sqrt(h))/np.linalg.norm(exact*np.sqrt(h))))
