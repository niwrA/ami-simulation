"""Discrete force partition of unchanged v71 moving-reed solver.
Pressure/transport terms are mask-weighted momentum terms, not independently
resolved surface tractions. All forces are in +bend direction, per axial metre.
"""
import argparse, os, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

def run(case):
    root, out, dx, dp, periods, scale = case
    os.environ['V71_OUT']=str(out)
    sys.path.insert(0,str(root/'v71'))
    from combined import Full, Solver, RHO, NU, FB, FT, WB
    h=dx*1e-6; s=Full(h,dp); T=1/FB; B=148.5018e-6
    original=Solver.step
    def capture(self,dt):
        original(self,dt)
        self.pfirst=self.p.copy()
    Solver.step=capture
    def p_acc(p, lower, upper):
        a=np.zeros_like(s.v)
        a[1:-1]=-(p[1:]-p[:-1])*s.iv[1:-1]/(RHO*h)
        a[0]=-2*(p[0]-lower)*s.iv[0]/(RHO*h)
        a[-1]=-2*(upper-p[-1])*s.iv[-1]/(RHO*h)
        return a
    cvold=np.zeros_like(s.v); M=0.; t=0.; summary=[]
    names=['force','pressure','viscous','advection','mask_motion','fractional_penalty','closure','inflow','pressure_upstream','pressure_downstream','slip','div']
    probe_names=[f'{side}_{region}_{off}h' for off in (1,2,3,4,6) for region in ('center','edge') for side in ('up','down')]
    weights=np.clip((s.half-np.abs(s.x)+h/2)/h,0,1)*h
    regions=[weights*(np.abs(s.x)<s.half/2),weights*(np.abs(s.x)>=s.half/2)]
    case_name=f'dx{dx:g}_p{dp:g}_s{scale:g}'
    checkpoint=out/f'{case_name}_checkpoint.npz'
    first_cycle=1
    if checkpoint.exists():
        with np.load(checkpoint) as saved:
            s.u=saved['u']; s.v=saved['v']; s.p=saved['p']; cvold=saved['cvold']; M=float(saved['M']); t=float(saved['t']); first_cycle=int(saved['cycle'])+1
        summary=pd.read_csv(out/f'{case_name}_summary.csv').to_dict('records')
        assert len(summary)==first_cycle-1
    for cycle in range(first_cycle,periods+1):
        oldstate=np.r_[s.u.ravel(),s.v.ravel()]; end=cycle*T; hist=[]; start=time.monotonic()
        while t<end-1e-14:
            dt=min(scale*min(.25*h/max(abs(s.u).max(),abs(s.v).max(),1),.14*h*h/NU,1/FT/256),end-t)
            tm=t+dt/2; b=B*np.sin(WB*tm); vel=B*WB*np.cos(WB*tm)
            v0=s.v.copy(); u0=s.u; cv=s.masks(0.,b)[1]
            uv=np.zeros_like(v0);uv[1:-1]=.25*(u0[:-1,:-1]+u0[:-1,1:]+u0[1:,:-1]+u0[1:,1:]);uv[0]=.5*(u0[0,:-1]+u0[0,1:]);uv[-1]=.5*(u0[-1,:-1]+u0[-1,1:])
            e=s.neighbor(v0,s.iv,1,1,True);w=s.neighbor(v0,s.iv,1,-1,True);ss=s.neighbor(v0,s.iv,0,1,False,True);nn=s.neighbor(v0,s.iv,0,-1,False,True)
            adv=-(uv*np.where(uv>=0,v0-w,e-v0)+v0*np.where(v0>=0,v0-nn,ss-v0))/h*s.iv
            visc=NU*(e+w+ss+nn-4*v0)/h**2*s.iv
            F,G,Mnew,J,slip,q,div=s.advance(dt,0.,0.,b,vel)
            pa=p_acc(s.pfirst,dp,0)+p_acc(s.p-s.pfirst,0,0)
            pen=cv*(-vel-s.v)/s.eta
            # Exact discrete product rule: d(cv*v)=cv_new*dv + dcv*v_old.
            k=-RHO*h*h
            pressure=k*np.sum(cv*pa); viscous=k*np.sum(cv*visc); advection=k*np.sum(cv*adv)
            mask=k*np.sum((cv-cvold)*v0)/dt
            fractional=RHO*h*h*np.sum((1-cv)*pen)
            force=F+(Mnew-M)/dt
            closure=force-pressure-viscous-advection-mask-fractional
            xs=np.abs(s.x)<s.half-h/2
            pmean=s.p[:,xs].mean(axis=1)
            pu=np.interp(-.0001-b-s.thick-h,s.y,pmean);pdown=np.interp(-.0001-b+h,s.y,pmean)
            probes=[]
            for off in (1,2,3,4,6):
                for weight in regions:
                    profile=s.p@weight # span-integrated pressure [N/m]
                    probes.extend([-np.interp(-.0001-b-s.thick-off*h,s.y,profile),np.interp(-.0001-b+off*h,s.y,profile)])
            hist.append([tm,dt,b,vel,force,pressure,viscous,advection,mask,fractional,closure,q,pu,pdown,slip,div]+probes)
            cvold=cv;M=Mnew;t+=dt
        a=np.array(hist); drift=np.linalg.norm(np.r_[s.u.ravel(),s.v.ravel()]-oldstate)/max(np.linalg.norm(np.r_[s.u.ravel(),s.v.ravel()]),1e-30)
        row=dict(dx_um=dx,pressure_Pa=dp,dt_scale=scale,cycle=cycle,steps=len(a),drift=drift,elapsed_s=time.monotonic()-start)
        for j,name in enumerate(names):
            v=a[:,4+j]; row[name+'_mean']=np.sum(v*a[:,1])/T
            if j<7:
                row[name+'_power_mW_m']=1000*np.sum(v*a[:,3]*a[:,1])/T
                z=2*np.sum(v*a[:,1]*np.exp(-1j*WB*a[:,0]))/T
                row[name+'_H1_real']=z.real;row[name+'_H1_imag']=z.imag
        for j,name in enumerate(probe_names):
            row[name+'_power_mW_m']=1000*np.sum(a[:,4+len(names)+j]*a[:,3]*a[:,1])/T
        row['closure_rms']=np.sqrt(np.sum(a[:,10]**2*a[:,1])/T)
        summary.append(row); name=f'dx{dx:g}_p{dp:g}_s{scale:g}'
        pd.DataFrame(summary).to_csv(out/f'{name}_summary.csv',index=False)
        pd.DataFrame(a,columns=['t','dt','bend','velocity']+names+probe_names).to_csv(out/f'{name}_history.csv',index=False)
        print(name,cycle,len(a),'drift',drift,'power',row['force_power_mW_m'],'closure',row['closure_rms'], 'seconds',row['elapsed_s'],flush=True)
        np.savez_compressed(out/f'{name}_checkpoint.npz',u=s.u,v=s.v,p=s.p,cvold=cvold,M=M,t=t,cycle=cycle)
    Solver.step=original
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--fine-periods',type=int,default=3);p.add_argument('--coarse-periods',type=int,default=5);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    cases=[(a.root,a.out,dx,dp,a.coarse_periods if dx==100 else a.fine_periods,1.) for dx in (100,50) for dp in (0,800)]
    with ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(run,cases))
