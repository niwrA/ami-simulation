from numba import njit
import numpy as np
@njit
def run_geometry(p,u,fs,L,W,H,P,m,f,rest,shape,g0,g1,ge,split,port,chamber,coef,threshold,enabled,asym,load_center,modal_q,tip_exact,plate,path,edge_power,bellows_volume,actuator_tau,exposed_cd,exposed_path_scale,force_rule,valve_mode,closing_pa,valve_hz,valve_Q,perimeter_factor,fixed_gap):
    if split:raise ValueError('parallel aperture merged tip only')
    if exposed_cd<=0 or exposed_path_scale<=0:raise ValueError('invalid parallel aperture parameters')
    rho=1.2; mu=1.81e-5; dt=1/fs; n=H.shape[1]; dx=L/n; s=(np.arange(n)+.5)/n
    k=m*(2*np.pi*f)**2; c=m*2*np.pi*f/modal_q
    area=np.zeros((2,3))
    for r in range(2):
        for a in range(2):area[r,a]=W[r]*dx[r]*np.sum(P[r,a])*enabled[a]
    q=np.zeros((2,n+1,2)); qex=q.copy(); x=np.zeros((2,3)); v=x.copy(); xx=np.zeros((2,3,len(p))); mom=np.zeros((2,len(p))); out=np.zeros(len(p)); dp=out.copy(); power=np.zeros((2,3,len(p)))
    C=chamber/(rho*343**2); I=rho*.008/port; R=1e5; a=dt/C; beta=dt/I; d=1+dt*R/I+a*beta
    pu=0.; pd=0.; qi=0.; qo=0.; flow=0.
    # bellows_volume=0 selects the exact legacy prescribed-pressure path.
    if bellows_volume<0 or actuator_tau<=0:
        raise ValueError('invalid bellows parameters')
    cb=bellows_volume/(rho*343**2)
    relax=dt/actuator_tau
    pb=0.
    traces=np.zeros((4,len(p))) # pressure, inlet flow, actuator flow, energy residual
    # Hypothetical inactive-reed valves in parallel with active reeds.
    hrest=.0002
    Av=.4*L*W
    kv=Av*closing_pa/hrest
    mv=kv/(2*np.pi*valve_hz)**2
    cv=mv*2*np.pi*valve_hz/valve_Q
    perimeter=perimeter_factor*(2*L+W)
    vg=np.full(2,hrest); vv=np.zeros(2); vq=np.zeros(2)
    if valve_mode==2: vg=fixed_gap[:,0,0].copy()
    vtrace=np.zeros((2,6,len(p))) # gap, velocity, flow, pressure work, reaction, residual
    for i in range(len(p)):
        old_pb=pb
        pfree=p[i]
        lam=0.
        if cb>0:
            pfree=(pb+relax*p[i])/(1+relax)
            lam=dt/(cb*(1+relax))
        total=flow-np.sum(area*v)
        if valve_mode!=0:total-=np.sum(Av*vv)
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
                    overlap=max(0.,min(0.,z+h)-max(-plate,z)); sep=max(0.,z,-plate-z-h)
                    # Side-clearance and exposed slit are independent parallel branches.
                    # Each has positive linear and quadratic losses and local flow inertia.
                    A=width*.5*gbase;cd=.75
                    inert=rho*path/A; resistance=12*mu*max(gbase,overlap)/(width*.5*gbase**3);loss=rho/(2*(cd*A)**2)
                    zz=q[r,j,side]+dt*pressure/inert;linear=1+dt*resistance/inert;quad=dt*loss/inert;q[r,j,side]=2*zz/(linear+np.sqrt(linear*linear+4*quad*abs(zz)))
                    jet=q[r,j,side]/(cd*A); jetex=0.; Ae=width*.5*sep
                    if sep>1e-10:
                        ie=rho*path*exposed_path_scale/Ae; re=12*mu*max(gbase,sep)/(width*.5*sep**3); ke=rho/(2*(exposed_cd*Ae)**2)
                        zz=qex[r,j,side]+dt*pressure/ie;li=1+dt*re/ie;qu=dt*ke/ie;qex[r,j,side]=2*zz/(li+np.sqrt(li*li+4*qu*abs(zz)))
                        jetex=qex[r,j,side]/(exposed_cd*Ae)
                    else:qex[r,j,side]=0.
                    if force_rule==0:
                        # Area-weighted mean signed dynamic pressure, not two copies of reed area.
                        jetload=(A*jet*abs(jet)+Ae*jetex*abs(jetex))/(A+Ae)
                    else:
                        # Aggregate velocity closure; tests sensitivity to load approximation.
                        je=(q[r,j,side]+qex[r,j,side])/(cd*A+exposed_cd*Ae);jetload=je*abs(je)
                    jf=-.32*w*dx[r]*.5*.5*rho*jetload
                    localv=phi*v[r,0]+P[r,1,j]*v[r,1]+sign*.5*P[r,2,j]*v[r,2]
                    drag=-np.sign(localv)*coef[r]*max(0.,abs(localv)-threshold[r])**2*dx[r]*.5
                    for mode in range(3):
                        force[mode]+=P[r,mode,j]*(jf*(sign*load_center if mode==2 else 1.)+drag*(sign*.5 if mode==2 else 1.))
                    momentum+=rho*(q[r,j,side]*abs(jet)+qex[r,j,side]*abs(jetex));fr+=q[r,j,side]+qex[r,j,side]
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
        if valve_mode!=0:
            for r in range(2):
                g=vg[r]; vel=vv[r]
                if valve_mode==1:
                    F=-Av[r]*pressure
                    newv=(mv[r]*vel+dt*(F-kv[r]*(g-hrest)))/(mv[r]+dt*cv[r]+dt*dt*kv[r])
                    newg=g+dt*newv
                    if newg<0.:
                        newg=0.; newv=-g/dt
                    reaction=mv[r]*(newv-vel)/dt+cv[r]*newv+kv[r]*(newg-hrest)-F
                    dE=.5*mv[r]*(newv**2-vel**2)+.5*kv[r]*((newg-hrest)**2-(g-hrest)**2)
                    loss=dt*cv[r]*newv**2+.5*mv[r]*(newv-vel)**2+.5*kv[r]*(newg-g)**2
                    vtrace[r,3,i]=dt*F*newv
                    vtrace[r,4,i]=reaction
                    vtrace[r,5,i]=dt*(F+reaction)*newv-dE-loss
                    vg[r]=newg; vv[r]=newv
                if valve_mode==2: vg[r]=fixed_gap[r,0,i]; vv[r]=fixed_gap[r,1,i]
                gap=vg[r]
                if gap>1e-10:
                    A=perimeter[r]*gap
                    inert=rho*.001/A; resistance=12*mu*.0005/(perimeter[r]*gap**3); loss=rho/(2*(.75*A)**2)
                    zz=vq[r]+dt*pressure/inert; lin=1+dt*resistance/inert; quad=dt*loss/inert
                    vq[r]=2*zz/(lin+np.sqrt(lin*lin+4*quad*abs(zz)))
                else:vq[r]=0.
                flow+=vq[r]
                vtrace[r,0,i]=vg[r];vtrace[r,1,i]=vv[r];vtrace[r,2,i]=vq[r]
        out[i]=qo;dp[i]=pressure
    return mom,xx,out,dp,power,traces,vtrace
