"""Prescribed-motion reciprocal inertance experiment. SI quantities per axial metre.
Flat upstream potential-flow plenum; not a resolved moving-boundary CFD solution.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
RHO=1.2; MU=1.81e-5; W=.003; H=.00022; PLATE=.0025; G0=.0001; CD=.75
FREQ=6407.3/11; OMEGA=2*np.pi*FREQ; PRESSURE=800.

def geometry(b,modes=512,depth=.0015,domain=.0044,topology='plenum'):
    # Effective slot geometry from v99, sharp aperture p=8.
    b=np.asarray(b);z=.0001+b
    overlap=np.maximum(0,np.minimum(0,z+H)-np.maximum(-PLATE,z))
    sep=np.maximum(0,np.maximum(z,-PLATE-z-H));g=(G0**8+sep**8)**(1/8)
    # Normal velocity on flat upstream boundary: Q/(2g) on each side gap, -v on reed.
    # Orthonormal cosine basis on [-D/2,D/2]; even modes only by symmetry.
    # Potential zero at upstream reservoir, impermeable sidewalls.
    assert np.max(W/2+g)<domain/2
    k=2*np.pi*np.arange(1,modes+1)/domain
    fac=np.sqrt(2/domain);a=W/2
    # integral of cosine over both gaps divided by 2g; stable sinc form.
    P=fac*np.cos(k[None,:]*(a+g[:,None]/2))*np.sinc(k[None,:]*g[:,None]/(2*np.pi))
    V=-fac*2*np.sin(k*a)/k
    weight=np.tanh(k*depth)/k
    I=RHO*(depth/domain+(P*P)@weight+overlap/(2*g))
    B=RHO*(-W*depth/domain+P@(weight*V))
    C=np.full(len(b),RHO*(W*W*depth/domain+np.sum(weight*V*V)))
    if topology=='spread':
        I=RHO/2*(overlap/g+np.log1p(2*.004/g)/np.pi)
        B[:]=0;C[:]=0
    elif topology=='diagonal':B[:]=0;C[:]=0
    elif topology=='hybrid':I=RHO/2*(overlap/g+np.log1p(2*.004/g)/np.pi)
    # Loss coefficients for two identical paths with total Q=2q.
    R=6*MU*np.maximum(G0,overlap)/g**3;K=RHO/(8*(CD*g)**2)
    return np.stack([I,B,C,R,K],axis=-1)

@njit
def integrate(n,periods,mid,end,der,v,acc,ve,dt,pressure):
    p=0.;last=np.zeros((n,7));prev=last.copy();
    # initial reed is moving at t=0; initialize flow Q=0, canonical momentum=B*v
    p=end[0,1]*ve[0];E=.5*end[0,2]*ve[0]**2
    for j in range(periods*n):
        i=j%n;A,B,C,R,K=mid[i];Ap,Bp,Cp=der[i];vv=v[i];aa=acc[i]
        rhs=pressure+2*(p-B*vv)/dt;linear=2*A/dt+R
        q=2*rhs/(linear+np.sqrt(linear**2+4*K*abs(rhs)))
        pn=2*(A*q+B*vv)-p
        diss=R*q+K*q*abs(q)
        dq=(pressure-diss-Ap*vv*q-Bp*vv**2-B*aa)/A
        force=.5*Ap*q*q-B*dq-C*aa-.5*Cp*vv*vv
        A1,B1,C1,_,_=end[i+1];v1=ve[i+1];q1=(pn-B1*v1)/A1
        En=.5*A1*q1*q1+B1*q1*v1+.5*C1*v1*v1
        # Fluid power = reservoir pressure*Q - losses - reciprocal work on reed.
        residual=(En-E)/dt-(pressure*q-diss*q-force*vv)
        row=np.array([q,q-W*vv,-W*pressure+force,force*vv,diss*q,residual,En])
        if j>=(periods-2)*n and j<(periods-1)*n:prev[i]=row
        if j>=(periods-1)*n:last[i]=row
        p=pn;E=En
    return last,np.max(np.abs(last[:,:3]-prev[:,:3]))

def run(Bamp,n=2048,modes=256,depth=.0015,domain=.0044,topology='plenum',pressure=800.):
    dt=1/FREQ/n;t=(np.arange(n)+.5)*dt;te=np.arange(n+1)*dt
    b=Bamp*np.sin(OMEGA*t);v=Bamp*OMEGA*np.cos(OMEGA*t);acc=-OMEGA**2*b
    be=Bamp*np.sin(OMEGA*te);ve=Bamp*OMEGA*np.cos(OMEGA*te)
    mid=geometry(b,modes,depth,domain,topology);end=geometry(be,modes,depth,domain,topology)
    eps=1e-9;der=(geometry(b+eps,modes,depth,domain,topology)[:,:3]-geometry(b-eps,modes,depth,domain,topology)[:,:3])/(2*eps)
    if topology in ('plenum','hybrid'):
        assert np.min(mid[:,0]*mid[:,2]-mid[:,1]**2)>0,'nonpositive inertance'
    data,drift=integrate(n,20,mid,end,der,v,acc,ve,dt,pressure)
    phase=np.exp(-1j*OMEGA*t);F1=2*np.mean(data[:,2]*phase);Q1=2*np.mean(data[:,1]*phase)
    row=dict(topology=topology,pressure_Pa=pressure,n=n,modes=modes,depth_mm=depth*1000,domain_mm=domain*1000,B_um=Bamp*1e6,force_mean_N_m=data[:,2].mean(),F1_re=F1.real,F1_im=F1.imag,Q1_re=Q1.real,Q1_im=Q1.imag,work_W_m=data[:,3].mean(),loss_W_m=data[:,4].mean(),mean_residual_W_m=data[:,5].mean(),rms_residual_W_m=np.sqrt(np.mean(data[:,5]**2)),cycle_drift=drift,mean_Q_m2_s=data[:,0].mean(),max_reciprocal_power_W_m=np.max(abs(data[:,3])))
    return row,t,data

if __name__=='__main__':
    out=Path(__file__).parent
    ref=pd.read_csv(out/'cfd_reference.csv');Bamp=200e-6*ref.B1.iloc[0]
    rows=[]
    for topology in ['spread','diagonal','plenum','hybrid']:
        for n in [1024,2048,4096]:
            r,t,d=run(Bamp,n=n,topology=topology);rows.append(r);print(topology,n,r['work_W_m'],r['F1_re'],r['F1_im'],r['Q1_re'],r['Q1_im'],r['rms_residual_W_m'],flush=True)
    for modes in [64,128,512]:
        r,t,d=run(Bamp,n=2048,modes=modes);rows.append(r)
    for depth in [.00075,.003]:
        r,t,d=run(Bamp,n=2048,depth=depth);rows.append(r)
    pd.DataFrame(rows).to_csv(out/'local_results.csv',index=False)
