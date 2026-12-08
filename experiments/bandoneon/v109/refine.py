"""Matched-state refinement and discrete fixed-slot momentum balance. SI units."""
import argparse, sys, os, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'prior/prior'))
from perturbation import Conservative,odd,B,T,WB,FT,RHO,NU
from conservative import flux_div,speeds

class Audited(Conservative):
    def adv(self,component):
        a,mask=(self.u,self.iu) if component=='u' else (self.v,self.iv)
        cx,cy=speeds(self.u,self.v,component)
        d,fx,fy=flux_div(a,mask,cx,cy,self.h,self.scheme=='fluxlimited',component=='v')
        if component=='v':
            self.adv_v=d*mask
            self.flux_y=fy
        return d*mask

def project(s):
    h=s.h;div=(s.u[:,1:]-s.u[:,:-1]+s.v[1:]-s.v[:-1])
    pp=np.zeros_like(s.p);pp[s.fluid]=s.factor.solve(-div[s.fluid])
    s.u[:,1:-1]-=(pp[:,1:]-pp[:,:-1])*s.iu[:,1:-1]
    s.v[1:-1]-=(pp[1:]-pp[:-1])*s.iv[1:-1];s.v[0]-=2*pp[0]*s.iv[0];s.v[-1]+=2*pp[-1]*s.iv[-1]

def load(s,label):
    folder=ROOT/'prior/p800_dx50_fluxlimited'
    with np.load(folder/f'{label}.npz') as cp:
        u,v,p,t=cp['u'],cp['v'],cp['p'],float(cp['t'])
    if label=='control':u=.5*(u-u[:,::-1]);v=.5*(v+v[:,::-1]);p=.5*(p+p[:,::-1])
    if s.h==50e-6:s.u=u.copy();s.v=v.copy();s.p=p.copy()
    else:
        # Prolongate velocity and pressure by bilinear interpolation; mask and
        # project to discrete divergence-free velocity. Not an equilibrated fine state.
        for name,a,X,Y,mask in [('u',u,s.Xu,s.Yu,s.iu),('v',v,s.Xv,s.Yv,s.iv),('p',p,*np.meshgrid(s.x,s.y),s.fluid)]:
            dx=50e-6; ny,nx=a.shape
            xx=(np.arange(nx)-(nx-1)/2)*dx;yy=-.0015+(np.arange(ny)+(0 if name=='v' else .5))*dx
            q=RegularGridInterpolator((yy,xx),a,bounds_error=False,fill_value=None)
            setattr(s,name,q(np.stack([np.clip(Y,yy[0],yy[-1]),np.clip(X,xx[0],xx[-1])],axis=-1))*mask)
        project(s)
    cv=s.masks(0,B*np.sin(WB*t))[1]
    M=-RHO*s.h*s.h*np.sum(cv*s.v);J=-RHO*s.h*s.h*np.sum(cv*s.v*s.Xv/s.half)
    return t,M,J

levels=(200,500,1000,2000,2600,3500)
slabs=((200,1000),(1000,2000))
def sample(s):
    idx=np.rint((np.array(levels)*1e-6+.0015)/s.h).astype(int);v=s.v[idx];m=RHO*s.h*v*v
    # pressure cell samples adjacent to plane (reservoir at 3500 um)
    prs=[]
    for i in idx:
        if i==s.ny:prs.append(0.)
        else:prs.append(.5*s.h*(s.p[i-1]+s.p[i])[s.iv[i]].sum())
    return np.r_[m.sum(axis=1),m[:,:s.nx//2].sum(axis=1)-m[:,s.nx//2:].sum(axis=1),prs]

def run(dx,label,periods,seconds,eta_scale):
    h=dx*1e-6;s=Audited(h,800.);s.scheme='fluxlimited';s.eta*=eta_scale
    t0,M,J=load(s,label);t=t0
    folder=ROOT/f'dx{dx}_{label}_eta{eta_scale:g}';folder.mkdir(exist_ok=True)
    if not (folder/'initial.npz').exists():np.savez_compressed(folder/'initial.npz',u=s.u,v=s.v,p=s.p,t=t,M=M,J=J,plane=sample(s))
    if (folder/'checkpoint.npz').exists():
        with np.load(folder/'checkpoint.npz') as z:s.u=z['u'];s.v=z['v'];s.p=z['p'];t=float(z['t']);M=float(z['M']);J=float(z['J'])
    inds=[tuple(np.rint((np.array(z)*1e-6+.0015)/h).astype(int)) for z in slabs]
    for a,b in inds:assert np.all(s.iv[a:b+1]==s.iv[a]) and np.all(s.masks(0,-B)[1][a:b+1]==0)
    end=t0+periods*T;start=time.monotonic();rows=[];maxres=0.
    cols=['t','dt','period','odd_rms_m_s','force_N_m','torsion_generalized_N_m','bend_velocity_m_s','inlet_m2_s','div_per_s','slip_m_s']+[f'{v}_{y}um_N_m' for v in ['momentum','left_minus_right','pressure'] for y in levels]+[f'{a}_{b}_{k}_N_m' for a,b in slabs for k in ['storage','convection','viscosity','pressure','residual','flux_in','flux_out']]
    while t<end-1e-14 and time.monotonic()-start<seconds:
        dt=min(.25*h/max(abs(s.u).max(),abs(s.v).max(),1),.14*h*h/NU,1/FT/256,end-t);tm=t+dt/2;vel=B*WB*np.cos(WB*tm)
        v0=s.v.copy();vis=[]
        for a,b in inds:
            vv=v0[a:b+1];mask=s.iv[a:b+1]
            e=np.roll(vv,-1,axis=1);w=np.roll(vv,1,axis=1)
            e=np.where(np.roll(mask,-1,axis=1),e,-vv);w=np.where(np.roll(mask,1,axis=1),w,-vv)
            lap=(e+w+v0[a-1:b]+v0[a+1:b+2]-4*vv)*mask/h**2
            vis.append(RHO*NU*h*h*lap.sum())
        F,G,M1,J1,slip,q,div=s.advance(dt,0.,0.,B*np.sin(WB*tm),vel)
        budget=[]
        for (a,b),visc in zip(inds,vis):
            mask=s.iv[a];storage=RHO*h*h*(s.v[a:b+1]-v0[a:b+1]).sum()/dt
            convection=-RHO*h*h*s.adv_v[a:b+1].sum();pressure=h*((s.p[a-1]-s.p[b])*mask).sum()
            res=storage-convection-visc-pressure;maxres=max(maxres,abs(res))
            fi=RHO*h*s.flux_y[a,mask].sum();fo=RHO*h*s.flux_y[b+1,mask].sum()
            assert abs(convection-(fi-fo))<1e-9,(convection,fi-fo)
            budget.extend([storage,convection,visc,pressure,res,fi,fo])
        rows.append([tm,dt,(t+dt-t0)/T,odd(s),F+(M1-M)/dt,G+(J1-J)/dt,vel,q,div,slip,*sample(s),*budget]);M,J=M1,J1;t+=dt
    path=folder/'history.csv';pd.DataFrame(rows,columns=cols).to_csv(path,index=False,mode='a',header=not path.exists());np.savez_compressed(folder/'checkpoint.npz',u=s.u,v=s.v,p=s.p,t=t,M=M,J=J)
    print(dx,label,eta_scale,'period',(t-t0)/T,'steps',len(rows),'maxbudgetres',maxres,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('dx',type=int);a.add_argument('label');a.add_argument('--periods',type=float,default=1);a.add_argument('--seconds',type=float,default=40);a.add_argument('--eta-scale',type=float,default=1);b=a.parse_args();run(b.dx,b.label,b.periods,b.seconds,b.eta_scale)
