"""Finite-time odd perturbation growth following pressure conditioning."""
import sys,argparse,time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'prior'))
from perturbation import Conservative,WORK,seed,odd,B,T,WB,FT,RHO,NU

def run(p,dx=50,scheme='fluxlimited',amp=1e-4,condition=1,periods=1,seconds=12):
    s=Conservative(dx*1e-6,float(p));s.scheme=scheme
    src=WORK/('cycle7_checkpoint.npz' if dx==50 else 'dx25_fluxlimited_s1/checkpoint.npz')
    with np.load(src) as z:
        scale=np.sqrt(p/800)
        s.u=.5*(z['u']-z['u'][:,::-1])*scale;s.v=.5*(z['v']+z['v'][:,::-1])*scale;s.p=.5*(z['p']+z['p'][:,::-1])*p/800
        t0=float(z['t'])
    name=f'p{p}_dx{dx}_{scheme}';folder=ROOT/name;folder.mkdir(exist_ok=True)
    t=t0
    if (folder/'conditioned.npz').exists():
        with np.load(folder/'conditioned.npz') as z:s.u=z['u'];s.v=z['v'];s.p=z['p'];t=float(z['t'])
    else:
        while t<t0+condition*T-1e-14:
            dt=min(.25*s.h/max(abs(s.u).max(),abs(s.v).max(),1),.14*s.h*s.h/NU,1/FT/256,t0+condition*T-t);tm=t+dt/2
            s.advance(dt,0.,0.,B*np.sin(WB*tm),B*WB*np.cos(WB*tm));t+=dt
        s.u=.5*(s.u-s.u[:,::-1]);s.v=.5*(s.v+s.v[:,::-1]);s.p=.5*(s.p+s.p[:,::-1]);np.savez_compressed(folder/'conditioned.npz',u=s.u,v=s.v,p=s.p,t=t)
    tstart=t;u0=s.u.copy();v0=s.v.copy();p0=s.p.copy();du,dv=seed(s)
    for a in [0.,amp]:
        label='control' if a==0 else 'seeded';s.u=u0.copy()+a*du;s.v=v0.copy()+a*dv;s.p=p0.copy();t=tstart;rows=[]
        cu,cv=s.masks(0,B*np.sin(WB*t));M=-RHO*s.h*s.h*np.sum(cv*s.v);J=-RHO*s.h*s.h*np.sum(cv*s.v*s.Xv/s.half)
        end=tstart+periods*T
        saved=folder/f'{label}.npz'
        if saved.exists():
            with np.load(saved) as z:s.u=z['u'];s.v=z['v'];s.p=z['p'];t=float(z['t']);M=float(z['M']);J=float(z['J'])
        start=time.monotonic()
        while t<end-1e-14 and time.monotonic()-start<seconds:
            dt=min(.25*s.h/max(abs(s.u).max(),abs(s.v).max(),1),.14*s.h*s.h/NU,1/FT/256,end-t);tm=t+.5*dt;vel=B*WB*np.cos(WB*tm)
            F,G,M1,J1,slip,q,div=s.advance(dt,0.,0.,B*np.sin(WB*tm),vel)
            rows.append((tm,dt,(t+dt-tstart)/T,odd(s),F+(M1-M)/dt,G+(J1-J)/dt,vel,q,s.h*s.v[-1].sum(),div,slip));M,J=M1,J1;t+=dt
        d=pd.DataFrame(rows,columns=['t','dt','period','odd_rms_m_s','force_N_m','torsion_generalized_N_m','bend_velocity_m_s','inlet_m2_s','outlet_m2_s','div_per_s','slip_m_s']);f=folder/f'{label}.csv';d.to_csv(f,index=False,mode='a',header=not f.exists())
        np.savez_compressed(folder/f'{label}.npz',u=s.u,v=s.v,p=s.p,t=t,M=M,J=J)
        print(name,label,'odd',odd(s),'power mW/m',np.average(d.force_N_m*d.bend_velocity_m_s,weights=d.dt)*1000 if len(d) else None,'period',(t-tstart)/T,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('p',type=int);ap.add_argument('--dx',type=int,default=50);ap.add_argument('--scheme',default='fluxlimited');ap.add_argument('--condition',type=int,default=1);ap.add_argument('--periods',type=float,default=1);ap.add_argument('--seconds',type=float,default=6);a=ap.parse_args();run(a.p,a.dx,a.scheme,condition=a.condition,periods=a.periods,seconds=a.seconds)
