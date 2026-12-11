from numba import njit
import numpy as np
@njit(cache=True)
def run_geometry(p,u,fs,L,W,H,P,m,f,rest,shape,g0,g1,ge,split,port,chamber,coef,threshold,enabled,asym,load_center,modal_q,tip_exact,plate,path,edge_power,bellows_volume,actuator_tau,momentum_fraction,reciprocal,local_fraction,reference_gap):
    rho=1.2; mu=1.81e-5; dt=1/fs; n=H.shape[1]; dx=L/n; s=(np.arange(n)+.5)/n
    k=m*(2*np.pi*f)**2; c=m*2*np.pi*f/modal_q
    area=np.zeros((2,3))
    for r in range(2):
        for a in range(2):area[r,a]=W[r]*dx[r]*np.sum(P[r,a])*enabled[a]
    if split:raise ValueError("merged tip only")
    old_inert=np.zeros((2,n+1,2)); q=np.zeros((2,n+1,2)); x=np.zeros((2,3)); v=x.copy(); xx=np.zeros((2,3,len(p))); mom=np.zeros((2,len(p))); out=np.zeros(len(p)); dp=out.copy(); power=np.zeros((2,3,len(p)))
    C=chamber/(rho*343**2); I=rho*.008/port; R=1e5; a=dt/C; beta=dt/I; d=1+dt*R/I+a*beta
    pu=0.; pd=0.; qi=0.; qo=0.; flow=0.
    # bellows_volume=0 selects the exact legacy prescribed-pressure path.
    if bellows_volume<0 or actuator_tau<=0:
        raise ValueError('invalid bellows parameters')
    cb=bellows_volume/(rho*343**2)
    relax=dt/actuator_tau
    pb=0.
    traces=np.zeros((4,len(p))) # pressure, inlet flow, actuator flow, energy residual
    for i in range(len(p)):
        old_pb=pb
        pfree=p[i]
        lam=0.
        if cb>0:
            pfree=(pb+relax*p[i])/(1+relax)
            lam=dt/(cb*(1+relax))
        total=flow-np.sum(area*v)
        if u[i]<=0:qi=0.
        else:
            rhs=qi+beta*(pfree-pu+a*total); lin=1+dt*R/I+a*beta+beta*lam; quad=beta*rho/(2*(.75*port*u[i])**2)
            qi=2*rhs/(lin+np.sqrt(lin*lin+4*quad*abs(rhs)))
        pb=pfree-lam*qi
        traces[0,i]=pb
        traces[1,i]=qi
        if cb>0:
            qa=cb*(p[i]-pb)/actuator_tau
            delta=pb-old_pb
            traces[2,i]=qa
            # Backward Euler energy identity, including its numerical dissipation.
            traces[3,i]=dt*pb*(qa-qi)-cb*(old_pb*delta+delta*delta)
        qo=(qo+beta*(pd+a*total))/d;pu+=a*(qi-total);pd+=a*(total-qo);pressure=pu-pd;flow=0.
        for r in range(2):
            force=np.zeros(3);momentum=0.;fr=0.;w=W[r]
            for j in range(n):
                h=H[r,j];phi=P[r,0,j];z0=rest[r]*(phi if shape[r]==1. else s[j]**shape[r]);gap=g0+(g1-g0)*s[j];width=2*dx[r]
                if j==n-1 and not split:gap=(width*gap+w*ge)/(width+w);width+=w
                for side in range(2):
                    sign=2*side-1.; gbase=gap+sign*asym
                    z=z0+phi*x[r,0]+P[r,1,j]*x[r,1]+sign*P[r,2,j]*x[r,2]
                    overlap=max(0.,min(0.,z+h)-max(-plate,z)); sep=max(0.,z,-plate-z-h);g=(gbase**edge_power+sep**edge_power)**(1/edge_power);visc=max(gbase,overlap);A=width*.5*g;cd=.75
                    local_inert=local_fraction*rho*path/A; inert=local_inert+(1.-local_fraction)*rho*path/(width*.5*reference_gap); resistance=12*mu*visc/(width*.5*g**3);loss=rho/(2*(cd*A)**2)
                    # Lagrangian variable-inertance correction: d(I*q)/dt = dp - losses.
                    # At frozen geometry use backward Euler for signed dissipative losses.
                    prior=q[r,j,side]
                    if old_inert[r,j,side]>0. and momentum_fraction!=0.:
                        prior*=1.+momentum_fraction*(old_inert[r,j,side]/inert-1.)
                    old_inert[r,j,side]=inert
                    zz=prior+dt*pressure/inert;linear=1+dt*resistance/inert;quad=dt*loss/inert;q[r,j,side]=2*zz/(linear+np.sqrt(linear*linear+4*quad*abs(zz)))
                    jet=q[r,j,side]/(cd*A); jf=-.32*w*dx[r]*.5*.5*rho*jet*abs(jet)*(width/(width+w) if split and j==n-1 else 1.)
                    # dI/dz = -I/g * dg/dz, reciprocal generalized load from 1/2 I q^2.
                    # Staggered coupling: continuous identity, not discrete global conservation.
                    dz=0.
                    if sep>0. and reciprocal!=0.:
                        slope=1. if z>0. else -1.
                        dz=-.5*reciprocal*local_inert*q[r,j,side]**2/g*(sep/g)**(edge_power-1.)*slope
                    localv=phi*v[r,0]+P[r,1,j]*v[r,1]+sign*.5*P[r,2,j]*v[r,2]
                    drag=-np.sign(localv)*coef[r]*max(0.,abs(localv)-threshold[r])**2*dx[r]*.5
                    for mode in range(3):
                        force[mode]+=P[r,mode,j]*(jf*(sign*load_center if mode==2 else 1.)+drag*(sign*.5 if mode==2 else 1.))
                        if reciprocal!=0.:force[mode]+=P[r,mode,j]*dz*(sign if mode==2 else 1.)
                    momentum+=rho*q[r,j,side]*abs(jet);fr+=q[r,j,side]
                    if split and j==n-1:
                        ze=x[r,0]+x[r,1]+sign*.5*x[r,2]+rest[r];ov=max(0.,min(0.,ze+h)-max(-plate,ze));se=max(0.,ze,-plate-ze-h);gg=(ge**edge_power+se**edge_power)**(1/edge_power);ae=w*.5*gg;ie=rho*path/ae;re=12*mu*max(ge,ov)/(w*.5*gg**3);ke=rho/(2*(cd*ae)**2)
                        zz=q[r,n,side]+dt*pressure/ie;li=1+dt*re/ie;qu=dt*ke/ie;q[r,n,side]=2*zz/(li+np.sqrt(li*li+4*qu*abs(zz)))
                        je=q[r,n,side]/(cd*ae);ft=-.32*w*dx[r]*.5*.5*rho*je*abs(je)*w/(width+w)
                        for mode in range(3):force[mode]+=ft*(1. if tip_exact else P[r,mode,j])*(sign*.5 if mode==2 else 1.)
                        momentum+=rho*q[r,n,side]*abs(je);fr+=q[r,n,side]
            for mode in range(3):
                if enabled[mode]:
                    F=force[mode]-area[r,mode]*pressure
                    v[r,mode]=(v[r,mode]+dt*(F-k[r,mode]*x[r,mode])/m[r,mode])/(1+dt*c[r,mode]/m[r,mode]);x[r,mode]+=dt*v[r,mode];power[r,mode,i]=F*v[r,mode]
                xx[r,mode,i]=x[r,mode]
            mom[r,i]=momentum;flow+=fr
        out[i]=qo;dp[i]=pressure
    return mom,xx,out,dp,power,traces
