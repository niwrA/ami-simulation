"""Reflection-odd, divergence-free perturbations of prescribed D5 strip."""
import argparse, os, sys, time, csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent; WORK=ROOT/'prior/work'
os.environ.setdefault('V71_OUT',str(ROOT));sys.path[:0]=[str(WORK),str(WORK/'cfd/solver/v71')]
from conservative import Conservative
from combined import FB,FT,WB,RHO,NU
B=148.5018e-6;T=1/FB

def rms(u,v,s):return np.sqrt((np.sum(u[s.iu]**2)+np.sum(v[s.iv]**2))/(s.iu.sum()+s.iv.sum()))
def odd(s):return rms(.5*(s.u+s.u[:,::-1]),.5*(s.v-s.v[:,::-1]),s)
def seed(s):
    x=np.arange(s.nx+1)*s.h-s.nx*s.h/2;y=-.0015+np.arange(s.ny+1)*s.h;X,Y=np.meshgrid(x,y)
    def bump(r):return np.maximum(0,1-r*r)**3
    psi=(bump((X-.00105)/.00035)+bump((X+.00105)/.00035))*bump((Y-.00065)/.00035)
    u=np.diff(psi,axis=0)/s.h;v=-np.diff(psi,axis=1)/s.h
    assert np.max(abs(u[~s.iu]),initial=0)==0 and np.max(abs(v[~s.iv]),initial=0)==0
    z=rms(u,v,s);return u/z,v/z

def main():
    p=argparse.ArgumentParser();p.add_argument('--dx',type=int,default=50);p.add_argument('--scheme',default='fluxlimited');p.add_argument('--dt',type=float,default=1);p.add_argument('--amplitude',type=float,default=1e-4);p.add_argument('--cycles',type=float,default=1);p.add_argument('--seconds',type=float,default=12);p.add_argument('--name',required=True);p.add_argument('--matched-fine',action='store_true');a=p.parse_args()
    s=Conservative(a.dx*1e-6,800.);s.scheme=a.scheme
    source=WORK/('cycle7_checkpoint.npz' if a.dx==50 and not a.matched_fine else 'dx25_fluxlimited_s1/checkpoint.npz')
    with np.load(source) as z:
        s.u=.5*(z['u']-z['u'][:,::-1]);s.v=.5*(z['v']+z['v'][:,::-1]);s.p=.5*(z['p']+z['p'][:,::-1]);t0=float(z['t'])
    if a.matched_fine:
        assert a.dx==50
        # Average fine face fluxes across each coarse face, preserving interior
        # divergence. The outer wall is one coarse cell thick, so mask and
        # perform a homogeneous pressure projection to remove mismatch there.
        s.u=s.u[:,::2].reshape(s.ny,2,s.nx+1).mean(axis=1)*s.iu
        s.v=s.v[::2,:].reshape(s.ny+1,s.nx,2).mean(axis=2)*s.iv
        s.p=s.p.reshape(s.ny,2,s.nx,2).mean(axis=(1,3))*s.fluid
        div=s.u[:,1:]-s.u[:,:-1]+s.v[1:]-s.v[:-1]
        pp=np.zeros_like(s.p);pp[s.fluid]=s.factor.solve(-div[s.fluid])
        s.u[:,1:-1]-=(pp[:,1:]-pp[:,:-1])*s.iu[:,1:-1]
        s.v[1:-1]-=(pp[1:]-pp[:-1])*s.iv[1:-1]
        s.v[0]-=2*pp[0]*s.iv[0];s.v[-1]+=2*pp[-1]*s.iv[-1]
    assert np.array_equal(s.iu,s.iu[:,::-1]) and np.array_equal(s.iv,s.iv[:,::-1]);u,v=seed(s);s.u+=a.amplitude*u;s.v+=a.amplitude*v
    du=(s.u[:,1:]-s.u[:,:-1]+s.v[1:]-s.v[:-1])/s.h
    cu,cv=s.masks(0,B*np.sin(WB*t0));M=-RHO*s.h*s.h*np.sum(cv*s.v);J=-RHO*s.h*s.h*np.sum(cv*s.v*s.Xv/s.half)
    folder=ROOT/a.name;folder.mkdir(exist_ok=True);t=t0
    if (folder/'checkpoint.npz').exists():
        with np.load(folder/'checkpoint.npz') as z:s.u=z['u'];s.v=z['v'];s.p=z['p'];M=float(z['M']);J=float(z['J']);t=float(z['t'])
    print(a.name,'initial_div',abs(du[s.fluid]).max(),'start',t0,'odd_rms',odd(s),flush=True)
    stop=t0+a.cycles*T;start=time.monotonic();rows=[]
    while t<stop-1e-14 and time.monotonic()-start<a.seconds:
        dt=min(a.dt*min(.25*s.h/max(abs(s.u).max(),abs(s.v).max(),1),.14*s.h*s.h/NU,1/FT/256),stop-t)
        tm=t+.5*dt;vel=B*WB*np.cos(WB*tm);F,G,M1,J1,slip,q,div=s.advance(dt,0.,0.,B*np.sin(WB*tm),vel)
        rows.append((tm,dt,(t+dt-t0)/T,odd(s),rms(s.u,s.v,s),F+(M1-M)/dt,G+(J1-J)/dt,vel,q,div,slip));M,J=M1,J1;t+=dt
    file=folder/'history.csv';exists=file.exists()
    with file.open('a') as f:
        w=csv.writer(f)
        if not exists:w.writerow(['t','dt','period','odd_rms_m_s','total_rms_m_s','force_N_m','torsion_generalized_N_m','bend_velocity_m_s','flow_m2_s','div_per_s','slip_m_s'])
        w.writerows(rows)
    np.savez_compressed(folder/'checkpoint.npz',u=s.u,v=s.v,p=s.p,M=M,J=J,t=t)
    print(a.name,'DONE',round((t-t0)/T,6),'steps',len(rows),'odd',odd(s),flush=True)
if __name__=='__main__':main()
