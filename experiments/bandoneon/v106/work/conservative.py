"""Conservative staggered momentum fluxes, with shared flux on each dual face.
Interior fluid and wall-adjacent fluxes use the same zero-wall velocity
extension as the inherited MAC grid. Reservoir-normal dual cells have half
volume. This does not resolve the immersed-boundary geometry itself.
"""
import numpy as np
from scipy.linalg import solveh_banded
from schur import Schur
from combined import Full,RHO,NU

def minmod(a,b):
    return np.where(a*b>0,np.sign(a)*np.minimum(abs(a),abs(b)),0.)

def flux_div(a,mask,cx,cy,h,limited,half_y=False):
    # cx,cy are velocities on the dual control-volume interfaces.
    a=np.where(mask,a,0.)
    sx=np.zeros_like(a);sy=np.zeros_like(a)
    if limited:
        sx[:,1:-1]=minmod(a[:,1:-1]-a[:,:-2],a[:,2:]-a[:,1:-1])*(mask[:,:-2]&mask[:,1:-1]&mask[:,2:])
        sy[1:-1]=minmod(a[1:-1]-a[:-2],a[2:]-a[1:-1])*(mask[:-2]&mask[1:-1]&mask[2:])
    fx=np.zeros_like(cx);fy=np.zeros_like(cy)
    fx[:,1:-1]=cx[:,1:-1]*np.where(cx[:,1:-1]>=0,a[:,:-1]+.5*sx[:,:-1],a[:,1:]-.5*sx[:,1:])
    fy[1:-1]=cy[1:-1]*np.where(cy[1:-1]>=0,a[:-1]+.5*sy[:-1],a[1:]-.5*sy[1:])
    # zero gradient reservoir extension; lateral external flux is zero
    fy[0]=cy[0]*a[0];fy[-1]=cy[-1]*a[-1]
    dy=fy[1:]-fy[:-1]
    if half_y:dy[[0,-1]]*=2
    return (fx[:,1:]-fx[:,:-1]+dy)/h,fx,fy

def speeds(u,v,component):
    ny,nxp=u.shape;nx=nxp-1
    if component=='u':
        cx=np.zeros((ny,nxp+1));cx[:,1:-1]=.5*(u[:,1:]+u[:,:-1])
        cy=np.zeros((ny+1,nxp));cy[:,1:-1]=.5*(v[:,1:]+v[:,:-1])
    else:
        cx=np.zeros((ny+1,nx+1));cx[1:-1]=.5*(u[1:]+u[:-1]);cx[0]=u[0];cx[-1]=u[-1]
        cy=np.empty((ny+2,nx));cy[1:-1]=.5*(v[1:]+v[:-1]);cy[0]=v[0];cy[-1]=v[-1]
    return cx,cy

class Conservative(Full):
    def adv(self,component):
        a,mask=(self.u,self.iu) if component=='u' else (self.v,self.iv)
        cx,cy=speeds(self.u,self.v,component)
        return flux_div(a,mask,cx,cy,self.h,self.scheme=='fluxlimited',component=='v')[0]*mask
    def step(self,dt):
        u,v=self.u,self.v;h=self.h;iu,iv=self.iu,self.iv
        def advance(a,mask,component):
            e=self.neighbor(a,mask,1,1,component=='v');w=self.neighbor(a,mask,1,-1,component=='v')
            ss=self.neighbor(a,mask,0,1,component=='u',True);nn=self.neighbor(a,mask,0,-1,component=='u',True)
            return np.where(mask,a+dt*(NU*(e+w+ss+nn-4*a)/h**2-self.adv(component)),0.)
        us=advance(u,iu,'u');vs=advance(v,iv,'v')
        div=(us[:,1:]-us[:,:-1]+vs[1:]-vs[:-1])/h
        p=self.p;p[self.fluid]=self.factor.solve(self.bc-RHO*h*h/dt*div[self.fluid])
        us[:,1:-1]-=dt/RHO/h*(p[:,1:]-p[:,:-1])*iu[:,1:-1]
        vs[1:-1]-=dt/RHO/h*(p[1:]-p[:-1])*iv[1:-1]
        vs[0]-=2*dt/RHO/h*(p[0]-self.dp)*iv[0];vs[-1]-=2*dt/RHO/h*(0-p[-1])*iv[-1]
        self.u=us;self.v=vs

    def advance(self,dt,e,edot,b=0.,bdot=0.):
     self.step(dt);h=self.h;u=self.u;v=self.v;cu,cv=self.masks(e,b);target=-bdot-edot*self.Xv/self.half;eta=self.eta
     au=1/(1+dt*cu/eta);av=1/(1+dt*cv/eta);us=u*au;vs=av*v+(1-av)*target
     div=(us[:,1:]-us[:,:-1]+vs[1:]-vs[:-1])/h
     rhs=-RHO*h*h/dt*div[self.fluid];p=np.zeros_like(self.p)
     if getattr(self,'fast',True):
      if not hasattr(self,'schur'):self.schur=Schur(self)
      p[self.fluid]=self.schur.pressure(au,av,rhs)
     else:
      ab=self.ab;ab.fill(0);diag=ab[0]
      for aa,bb,g,sl in self.edges:
       w=(au[:,1:-1] if sl==0 else av[1:-1])[g];ab[bb-aa,aa]=-w;diag[aa]+=w;diag[bb]+=w
      for idx,w in [(self.idx[0],av[0]),(self.idx[-1],av[-1])]:
       g=idx>=0;diag[idx[g]]+=2*w[g]
      p[self.fluid]=solveh_banded(ab,rhs,lower=True,check_finite=False)
     self.p+=p
     us[:,1:-1]-=dt/RHO/h*(p[:,1:]-p[:,:-1])*self.iu[:,1:-1]*au[:,1:-1];vs[1:-1]-=dt/RHO/h*(p[1:]-p[:-1])*self.iv[1:-1]*av[1:-1];vs[0]-=2*dt/RHO/h*p[0]*self.iv[0]*av[0];vs[-1]+=2*dt/RHO/h*p[-1]*self.iv[-1]*av[-1];self.u=us;self.v=vs
     # z is opposite vertical grid direction. Forces on solid, per unit axial span.
     rf=RHO*h*h*cv*(target-vs)/eta; mom=-RHO*h*h*cv*vs; lever=self.Xv/self.half
     F=rf.sum(); G=(rf*lever).sum(); M=mom.sum(); J=(mom*lever).sum()
     slip=np.sqrt(np.sum(cv*(target-vs)**2)/max(cv.sum(),1));div=(us[:,1:]-us[:,:-1]+vs[1:]-vs[:-1])/h
     return F,G,M,J,slip,h*vs[0].sum(),abs(div[self.fluid]).max()
