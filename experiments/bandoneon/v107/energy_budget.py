"""Discrete reflection-odd kinetic-energy budget of the existing solver.
No changed physical equations. Includes fictitious fluid within the reed mask.
"""
from perturbation import *
from conservative import Conservative
import pandas as pd

class Audited(Conservative):
    def inner(self,u,v,x,y):
        u=.5*(u+u[:,::-1]);v=.5*(v-v[:,::-1]);x=.5*(x+x[:,::-1]);y=.5*(y-y[:,::-1]);w=self.w
        return RHO*self.h**2*(np.sum(u*x)+np.sum(w*v*y))
    def energy(self,u,v):return .5*self.inner(u,v,u,v)
    def step(self,dt):
        u,v=self.u,self.v;h=self.h;iu,iv=self.iu,self.iv
        def rhs(a,mask,component):
            e=self.neighbor(a,mask,1,1,component=='v');w=self.neighbor(a,mask,1,-1,component=='v')
            ss=self.neighbor(a,mask,0,1,component=='u',True);nn=self.neighbor(a,mask,0,-1,component=='u',True)
            return -self.adv(component),NU*(e+w+ss+nn-4*a)/h**2*mask
        au,du=rhs(u,iu,'u');av,dv=rhs(v,iv,'v')
        self.E0=self.energy(u,v)
        adv=dt*self.inner(u,v,au,av);visc=dt*self.inner(u,v,du,dv)
        temporal=dt**2*self.energy(au+du,av+dv)
        # Same forward update and projection as Conservative.step.
        us=np.where(iu,u+dt*(du+au),0.);vs=np.where(iv,v+dt*(dv+av),0.)
        Epre=self.energy(us,vs)
        div=(us[:,1:]-us[:,:-1]+vs[1:]-vs[:-1])/h
        p=self.p;p[self.fluid]=self.factor.solve(self.bc-RHO*h*h/dt*div[self.fluid])
        us[:,1:-1]-=dt/RHO/h*(p[:,1:]-p[:,:-1])*iu[:,1:-1]
        vs[1:-1]-=dt/RHO/h*(p[1:]-p[:-1])*iv[1:-1]
        vs[0]-=2*dt/RHO/h*(p[0]-self.dp)*iv[0];vs[-1]-=2*dt/RHO/h*(0-p[-1])*iv[-1]
        self.u=us;self.v=vs;self.Eproj=self.energy(us,vs)
        self.parts=(adv,visc,temporal,self.Eproj-Epre,Epre-self.E0-adv-visc-temporal)

def run(scheme,scale,name,seconds):
    s=Audited(50e-6,800.);s.scheme=scheme;s.w=np.ones_like(s.v);s.w[[0,-1]]=.5
    folder=ROOT/name;folder.mkdir(exist_ok=True)
    with np.load(WORK/'cycle7_checkpoint.npz') as z:
        s.u=.5*(z['u']-z['u'][:,::-1]);s.v=.5*(z['v']+z['v'][:,::-1]);s.p=.5*(z['p']+z['p'][:,::-1]);t0=float(z['t'])
    u,v=seed(s);s.u+=1e-4*u;s.v+=1e-4*v;t=t0
    file=folder/'energy.csv';chk=folder/'checkpoint.npz'
    if chk.exists():
        with np.load(chk) as z:s.u=z['u'];s.v=z['v'];s.p=z['p'];t=float(z['t'])
    cols=['period','dt','E_before_J_m','E_after_J_m','advection_J_m','viscous_J_m','explicit_time_J_m','first_projection_J_m','predictor_closure_J_m','mask_and_second_projection_J_m','total_closure_J_m','odd_rms_m_s']
    rows=[];start=time.monotonic();end=t0+T
    while t<end-1e-14 and time.monotonic()-start<seconds:
        dt=min(scale*min(.25*s.h/max(abs(s.u).max(),abs(s.v).max(),1),.14*s.h*s.h/NU,1/FT/256),end-t);tm=t+dt/2
        s.advance(dt,0.,0.,B*np.sin(WB*tm),B*WB*np.cos(WB*tm));t+=dt
        E=s.energy(s.u,s.v);mask=E-s.Eproj;closure=E-s.E0-sum(s.parts[:4])-mask
        rows.append([(t-t0)/T,dt,s.E0,E,*s.parts,mask,closure,odd(s)])
    pd.DataFrame(rows,columns=cols).to_csv(file,mode='a',header=not file.exists(),index=False)
    np.savez_compressed(chk,u=s.u,v=s.v,p=s.p,t=t)
    print(name,'end', (t-t0)/T,'steps',len(rows),flush=True)
if __name__=='__main__':run(sys.argv[1],float(sys.argv[2]),sys.argv[3],float(sys.argv[4]))
