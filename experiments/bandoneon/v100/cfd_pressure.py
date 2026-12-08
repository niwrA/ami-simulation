"""Prescribed-moving-reed simulations using unchanged v71 CFD kernel."""
import argparse,os,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from reciprocal import OMEGA

def case(args):
    root,out,P,h,B,periods=args
    os.environ['V71_OUT']=str(out);sys.path.insert(0,str(root/'v71'))
    from combined import Full,FT,FB,NU
    h=h*1e-6;s=Full(h,P);T=1/FB;t=M=0.;rows=[]
    H=np.arange(25);factor=np.r_[1,np.full(24,2)]/T
    for p in range(periods):
        start=np.r_[s.u.ravel(),s.v.ravel()];end=(p+1)*T;z=np.zeros(25,complex);flow=z.copy();steps=0;work=0.;history=[]
        while t<end-1e-14:
            dt=min(.25*h/max(abs(s.u).max(),abs(s.v).max(),1),.14*h*h/NU,1/FT/256,end-t);tm=t+dt/2
            b=B*np.sin(OMEGA*tm);v=B*OMEGA*np.cos(OMEGA*tm)
            F,G,Mnew,J,slip,q,div=s.advance(dt,0.,0.,b,v)
            ph=np.exp(-1j*H*OMEGA*tm);impulse=F*dt+Mnew-M;z+=impulse*ph;flow+=q*dt*ph;work+=impulse*v;M=Mnew;t+=dt;steps+=1
            if p==periods-1:history.append([tm,b,v,F,impulse/dt,q,slip,div])
        finish=np.r_[s.u.ravel(),s.v.ravel()];drift=np.linalg.norm(finish-start)/max(np.linalg.norm(finish),1e-30)
        z*=factor;flow*=factor
        for j in H:rows.append(dict(pressure_Pa=P,dx_um=h*1e6,period=p+1,steps=steps,drift=drift,harmonic=j,force_real_N_m=z[j].real,force_imag_N_m=z[j].imag,flow_real_m2_s=flow[j].real,flow_imag_m2_s=flow[j].imag,work_W_m=work/T))
        pd.DataFrame(rows).to_csv(out/f'cfd_{P:g}Pa.csv',index=False)
        print(P,p+1,steps,drift,work/T,flush=True)
    np.savez_compressed(out/f'cfd_{P:g}Pa_history.npz',history=np.array(history),u=s.u,v=s.v,p=s.p,x=s.x,y=s.y)
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--pressures',type=float,nargs='+',default=[0,200,500,800]);p.add_argument('--dx',type=float,default=100);p.add_argument('--periods',type=int,default=5);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    B=200e-6*pd.read_csv(Path(__file__).parent/'cfd_reference.csv').B1.iloc[0]
    with ProcessPoolExecutor(max_workers=min(4,len(a.pressures))) as pool:rows=sum(pool.map(case,[(a.root,a.out,P,a.dx,B,a.periods) for P in a.pressures]),[])
    pd.DataFrame(rows).to_csv(a.out/'cfd_pressure_harmonics.csv',index=False)
