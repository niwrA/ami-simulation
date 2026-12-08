"""Two-sided reciprocal inertia sensitivity. Not a resolved slot/jet model.
All quantities per unit axial length, SI. See README for approximations.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from reciprocal import geometry, integrate, RHO, W, FREQ, OMEGA, G0
from scipy.optimize import least_squares

HERE=Path(__file__).resolve().parent
BAMP=148.5018e-6


def downstream(b, topology, depth=0.0035, modes=256):
    # The slot is 3.2 mm across; full reservoir is 4.4 mm.
    # Projected slot: fixed outlet strips, not the changing effective entrance gap.
    b=np.asarray(b); D=.0044 if topology=='wide' else .0032
    g=np.full(len(b),G0) if topology!='wide' else (G0**8+np.maximum(.0001+b,0)**8)**(1/8)
    if topology=='none':return np.zeros((len(b),3)),np.zeros((2,2))
    k=2*np.pi*np.arange(1,modes+1)/D;fac=np.sqrt(2/D);a=W/2
    P=fac*np.cos(k[None,:]*(a+g[:,None]/2))*np.sinc(k[None,:]*g[:,None]/(2*np.pi))
    V=-fac*2*np.sin(k*a)/k
    # For projected topology, only constant transverse mode is continued
    # through the expanded 1mm outlet reservoir. Higher modes see a reservoir
    # at plate exit. This is a closure, not exact mode matching.
    if topology=='slot':
        zero_depth=.0025/D+.001/.0044; weights=np.tanh(k*.0025)/k
    else:
        zero_depth=depth/D;weights=np.tanh(k*depth)/k
    A=RHO*(zero_depth+(P*P)@weights)
    B=RHO*(-W*zero_depth+P@(weights*V))
    C=np.full(len(b),RHO*(W*W*zero_depth+np.sum(weights*V*V)))
    # Integrate pressure on center half and outer quarters (fixed aperture only).
    Vc=-fac*2*np.sin(k*a/2)/k; Ve=V-Vc
    coeff=np.array([[RHO*(-W/2*zero_depth+np.dot(P[0]*weights,vr)),
                     RHO*(W*W/2*zero_depth+np.dot(weights*V,vr))] for vr in [Vc,Ve]])
    return np.stack([A,B,C],axis=-1),coeff


def run(topology, pressure=800., n=2048, depth=.0035, modes=256):
    dt=1/FREQ/n;t=(np.arange(n)+.5)*dt;te=np.arange(n+1)*dt
    b=BAMP*np.sin(OMEGA*t);v=BAMP*OMEGA*np.cos(OMEGA*t);acc=-OMEGA**2*b
    be=BAMP*np.sin(OMEGA*te);ve=BAMP*OMEGA*np.cos(OMEGA*te)
    def terms(b):
        up=geometry(b,modes=modes);down,coeff=downstream(b,topology,depth,modes)
        mid=up.copy();mid[:,:3]+=down
        return mid,up,down,coeff
    mid,up,down,coeff=terms(b);end=terms(be)[0]
    eps=1e-9; plus=terms(b+eps);minus=terms(b-eps)
    der=(plus[0][:,:3]-minus[0][:,:3])/(2*eps)
    du=(plus[1][:,:3]-minus[1][:,:3])/(2*eps)
    dd=(plus[2]-minus[2])/(2*eps)
    A,B,C,R,K=mid.T;Ap,Bp,Cp=der.T
    assert np.min(A*C-B*B)>0
    data,drift=integrate(n,20,mid,end,der,v,acc,ve,dt,pressure)
    q=data[:,0];dq=(pressure-R*q-K*q*abs(q)-Ap*v*q-Bp*v*v-B*acc)/A
    def force(mat,der):return .5*der[:,0]*q*q-mat[:,1]*dq-mat[:,2]*acc-.5*der[:,2]*v*v
    fu=force(up,du);fd=force(down,dd)
    center=-coeff[0,0]*dq-coeff[0,1]*acc;edge=-coeff[1,0]*dq-coeff[1,1]*acc
    closure=np.max(abs(fu+fd-W*pressure-data[:,2]))
    if topology=='slot' or topology=='fixed':assert np.max(abs(center+edge-fd))<1e-10
    row=dict(topology=topology,pressure_Pa=pressure,n=n,modes=modes,depth_mm=depth*1000,
        force_mean_N_m=data[:,2].mean(),power_mW_m=1000*np.mean(data[:,2]*v),
        up_power_mW_m=1000*np.mean(fu*v),down_power_mW_m=1000*np.mean(fd*v),
        center_power_mW_m=1000*np.mean(center*v) if topology in ('slot','fixed') else np.nan,
        edge_power_mW_m=1000*np.mean(edge*v) if topology in ('slot','fixed') else np.nan,
        mean_inflow=data[:,1].mean(),mean_residual_mW_m=1000*data[:,5].mean(),rms_residual_mW_m=1000*np.sqrt(np.mean(data[:,5]**2)),
        drift=drift,closure_N_m=closure,min_det=np.min(A*C-B*B))
    traces=dict(t=t,velocity=v,bend=b,gap_flow=q,inflow=data[:,1],force=data[:,2],up=fu-W*pressure,down=fd,down_center=center,down_edge=edge)
    return row,traces


def harmonics(t,dt,a):
    a=a-np.average(a,weights=dt);return np.array([2*np.sum(a*dt*np.exp(-1j*OMEGA*t*k))/np.sum(dt) for k in range(1,13)])


def references(root):
    refs={}
    for folder,g in [('coarse',100),('fine',50)]:
        d=pd.read_csv(root/folder/f'dx{g}_p800_s1_history.csv');suffix=f'_{100//g}h'
        d['up']=d['up_center'+suffix]+d['up_edge'+suffix];d['down']=d['down_center'+suffix]+d['down_edge'+suffix]
        d['down_center']=d['down_center'+suffix];d['down_edge']=d['down_edge'+suffix]
        refs[g]=d
    return refs


def compare(traces,refs,topology):
    t=traces['t'];dt=np.ones(len(t))/FREQ/len(t);rows=[]
    for g,d in refs.items():
        for name in ['force','inflow','up','down','down_center','down_edge']:
            if name in ('down_center','down_edge') and topology not in ('slot','fixed'):continue
            z=harmonics(t,dt,traces[name]);ref=harmonics(d.t.to_numpy(),d.dt.to_numpy(),d[name].to_numpy())
            rows.append(dict(grid_um=g,topology=topology,component=name,H1_re=z[0].real,H1_im=z[0].imag,
                ref_H1_re=ref[0].real,ref_H1_im=ref[0].imag,H1_error_pct=100*abs(z[0]-ref[0])/abs(ref[0]),
                H1_phase_deg=np.angle(z[0],deg=True),ref_phase_deg=np.angle(ref[0],deg=True),
                H1_H12_error_pct=100*np.linalg.norm(z-ref)/np.linalg.norm(ref)))
    return rows


def probe_fit(refs):
    # Diagnostic only, using CFD-derived Q, not a closed coupled model.
    # F=-B*dQ/dt-C*dv/dt. Coarse grid fit, fine grid held out (same motion).
    # Use complex harmonics 1-12, no numerical differentiation of noisy traces.
    def arrays(d):
        t=d.t.to_numpy();dt=d.dt.to_numpy();q=d.inflow.to_numpy()+W*d.velocity.to_numpy()
        omega=1j*OMEGA*np.arange(1,13)
        return np.stack([omega*harmonics(t,dt,q),omega*harmonics(t,dt,d.velocity.to_numpy())],axis=1),t,dt
    x,t,dt=arrays(refs[100]);rows=[]
    for comp in ['down_center','down_edge','down']:
        y=harmonics(t,dt,refs[100][comp].to_numpy());xx=np.vstack([x.real,x.imag]);yy=np.r_[y.real,y.imag]
        # Condition with column norms; unconstrained is only an identifiability diagnostic.
        scales=np.linalg.norm(xx,axis=0);coef=np.linalg.lstsq(xx/scales,yy,rcond=None)[0]/scales
        for g,d in refs.items():
            xg,tg,dtg=arrays(d);ref=harmonics(tg,dtg,d[comp].to_numpy());z=xg@coef
            rows.append(dict(component=comp,grid_um=g,fit_dQ_coefficient=coef[0],fit_acc_coefficient=coef[1],
                condition_scaled=np.linalg.cond(xx/scales),H1_error_pct=100*abs(z[0]-ref[0])/abs(ref[0]),
                H1_H12_error_pct=100*np.linalg.norm(z-ref)/np.linalg.norm(ref),
                predicted_work_mW_m=1000*.5*BAMP*OMEGA*z[0].real,ref_work_mW_m=1000*.5*BAMP*OMEGA*ref[0].real))
    return rows

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);a=p.parse_args();refs=references(a.reference)
    rows=[];comparisons=[];traces_out=[]
    for top in ['none','wide','slot','fixed']:
        for pressure in [0,200,500,800]:
            r,tr=run(top,pressure);rows.append(r);print(top,pressure,r['power_mW_m'],r['down_power_mW_m'],flush=True)
            if pressure==800:
                comparisons.extend(compare(tr,refs,top));traces_out.append(pd.DataFrame(dict(topology=top,**tr)))
        r,tr=run(top,800,n=4096,modes=512);rows.append(r)
    pd.DataFrame(rows).to_csv(HERE/'metrics.csv',index=False)
    pd.DataFrame(comparisons).to_csv(HERE/'harmonic_comparison.csv',index=False)
    pd.DataFrame(probe_fit(refs)).to_csv(HERE/'probe_fit.csv',index=False)
    pd.concat(traces_out,ignore_index=True).to_csv(HERE/'traces.csv',index=False)
