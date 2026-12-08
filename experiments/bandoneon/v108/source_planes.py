"""Third-period diagnostic: record volume flow and vertical momentum flux at
fixed planes. Momentum flux is a local acoustic-source proxy, not far-field
sound. Control is symmetrized once at start to suppress amplified roundoff.
"""
import argparse,sys,time
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'prior'))
from perturbation import Conservative,odd,B,T,WB,FT,RHO,NU

def run(p,label,seconds):
    s=Conservative(50e-6,float(p));s.scheme='fluxlimited'
    folder=ROOT/f'p{p}_dx50_fluxlimited';out=ROOT/f'planes_p{p}_{label}';out.mkdir(exist_ok=True)
    with np.load(folder/f'{label}.npz') as z:s.u=z['u'];s.v=z['v'];s.p=z['p'];t0=float(z['t']);M=float(z['M']);J=float(z['J'])
    if label=='control':
        s.u=.5*(s.u-s.u[:,::-1]);s.v=.5*(s.v+s.v[:,::-1]);s.p=.5*(s.p+s.p[:,::-1]);cu,cv=s.masks(0,B*np.sin(WB*t0));M=-RHO*s.h*s.h*np.sum(cv*s.v);J=-RHO*s.h*s.h*np.sum(cv*s.v*s.Xv/s.half)
    t=t0
    if (out/'checkpoint.npz').exists():
        with np.load(out/'checkpoint.npz') as z:s.u=z['u'];s.v=z['v'];s.p=z['p'];t=float(z['t']);M=float(z['M']);J=float(z['J'])
    levels=np.array([.0002,.0005,.001,.002,.0026,.0035]);idx=np.rint((levels+.0015)/s.h).astype(int);end=t0+T;start=time.monotonic();rows=[]
    while t<end-1e-14 and time.monotonic()-start<seconds:
        dt=min(.25*s.h/max(abs(s.u).max(),abs(s.v).max(),1),.14*s.h*s.h/NU,1/FT/256,end-t);tm=t+dt/2;vel=B*WB*np.cos(WB*tm)
        F,G,M1,J1,slip,q,div=s.advance(dt,0.,0.,B*np.sin(WB*tm),vel)
        vf=s.v[idx];flux=RHO*s.h*vf**2;left=flux[:,:s.nx//2].sum(axis=1);right=flux[:,s.nx//2:].sum(axis=1)
        # Signed normal momentum proxy is retained separately from the tensor flux.
        signed=RHO*s.h*np.sum(vf*abs(vf),axis=1)
        rows.append([tm,dt,(t+dt-t0)/T,odd(s),F+(M1-M)/dt,G+(J1-J)/dt,vel,q,div,*list(left+right),*list(left-right),*list(signed)]);M,J=M1,J1;t+=dt
    cols=['t','dt','period','odd_rms_m_s','force_N_m','torsion_generalized_N_m','bend_velocity_m_s','inlet_m2_s','div_per_s']+[f'{v}_{round(y*1e6)}um_N_m' for v in ['momentum','left_minus_right','signed_momentum'] for y in levels]
    path=out/'history.csv';pd.DataFrame(rows,columns=cols).to_csv(path,index=False,mode='a',header=not path.exists());np.savez_compressed(out/'checkpoint.npz',u=s.u,v=s.v,p=s.p,t=t,M=M,J=J)
    print(p,label,'period',(t-t0)/T,'odd',odd(s),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('p',type=int);a.add_argument('label');a.add_argument('--seconds',type=float,default=10);b=a.parse_args();run(b.p,b.label,b.seconds)
