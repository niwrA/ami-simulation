"""Exploratory pressure-coupled first bending-mode leather flap; SI units.
Not measured geometry or resolved jet flutter. Active outlet topology is hypothetical.
"""
import numpy as np
from numba import njit

@njit
def run_valve(p,u,fs,L,W,H,P,m,f,rest,shape,g0,g1,ge,split,port,chamber,coef,threshold,enabled,asym,load_center,modal_q,tip_exact,valve_mode,fl,fw,fmass,fk,fc,fr0,vcavity,leak,rigid_lift):
    rho=1.2; mu=1.81e-5; dt=1/fs; n=H.shape[1]; dx=L/n; s=(np.arange(n)+.5)/n
    k=m*(2*np.pi*f)**2; c=m*2*np.pi*f/modal_q
    area=np.zeros((2,3))
    for r in range(2):
        for a in range(2):area[r,a]=W[r]*dx[r]*np.sum(P[r,a])*enabled[a]
    q=np.zeros((2,n+1,2)); x=np.zeros((2,3)); v=x.copy(); xx=np.zeros((2,3,len(p))); mom=np.zeros((2,len(p))); out=np.zeros(len(p)); dp=out.copy(); power=np.zeros((2,3,len(p)))
    C=chamber/(rho*343**2); I=rho*.008/port; R=1e5; a=dt/C; beta=dt/I; d=1+dt*R/I+a*beta
    pu=0.; pd=0.; qi=0.; qo=0.; flow=0.
    # Per-voice intermediate pressure, flap tip displacement, velocity, outlet flux.
    pm=np.zeros(2); lift=fr0.copy(); lv=np.zeros(2); vq=np.zeros(2); old_in=np.zeros(2)
    downflow=0.; lh=np.zeros((2,len(p))); vh=lh.copy(); vdp=lh.copy(); vflow=lh.copy(); contacts=lh.copy()
    va=.3915*fl*fw; Cm=vcavity/(rho*343**2)
    if valve_mode==1: lift[:]=rigid_lift
    for i in range(len(p)):
        total=flow-np.sum(area*v)
        if u[i]<=0:qi=0.
        else:
            rhs=qi+beta*(p[i]-pu+a*total); lin=1+dt*R/I+a*beta; quad=beta*rho/(2*(.75*port*u[i])**2)
            qi=2*rhs/(lin+np.sqrt(lin*lin+4*quad*abs(rhs)))
        down=total if valve_mode==0 else downflow
        qo=(qo+beta*(pd+a*down))/d;pu+=a*(qi-total);pd+=a*(down-qo);pressure=pu-pd;flow=0.;downflow=0.
        if valve_mode!=0:
            for r in range(2):
                # Old aperture, implicit fluid inertance/loss and pressure-loaded flap.
                # Curtain area from mean lift of first cantilever mode, capped by slot face.
                A=min(fl[r]*fw[r], (fw[r]+2*.3915*fl[r])*max(lift[r],0.)+leak[r])
                Iv=rho*.001/A; lin=1.; quad=dt*rho/(2*(.75*A)**2*Iv)
                tC=dt/Cm[r]; b=dt/Iv
                alpha=0.; mobility=0.
                if valve_mode==2:
                    den=fmass[r]+dt*fc[r]+dt*dt*fk[r]
                    alpha=(fmass[r]*lv[r]-dt*fk[r]*(lift[r]-fr0[r]))/den
                    mobility=dt*va[r]/den
                for attempt in range(2):
                    D=1+tC*va[r]*mobility
                    delta0=(pm[r]-pd+tC*(old_in[r]-va[r]*alpha))/D
                    rhs=vq[r]+b*delta0
                    ll=lin+b*tC/D
                    qnew=2*rhs/(ll+np.sqrt(ll*ll+4*quad*abs(rhs)))
                    delta=delta0-tC*qnew/D
                    vnew=alpha+mobility*delta
                    if valve_mode!=2 or lift[r]+dt*vnew>=0. or attempt==1: break
                    # Inelastic unilateral seat constraint; solve again at the constrained velocity.
                    alpha=-lift[r]/dt; mobility=0.;contacts[r,i]=1.
                pm[r]=pd+delta
                if valve_mode==2:
                    lift[r]=max(0.,lift[r]+dt*vnew);lv[r]=vnew
                vq[r]=qnew
                downflow+=qnew+va[r]*vnew
                lh[r,i]=lift[r];vh[r,i]=vnew;vdp[r,i]=delta;vflow[r,i]=qnew
        for r in range(2):
            force=np.zeros(3);momentum=0.;fr=0.;w=W[r]
            pressure=pu-pd if valve_mode==0 else pu-pm[r]
            for j in range(n):
                h=H[r,j];phi=P[r,0,j];z0=rest[r]*(phi if shape[r]==1. else s[j]**shape[r]);gap=g0+(g1-g0)*s[j];width=2*dx[r]
                if j==n-1 and not split:gap=(width*gap+w*ge)/(width+w);width+=w
                for side in range(2):
                    sign=2*side-1.; gbase=gap+sign*asym
                    z=z0+phi*x[r,0]+P[r,1,j]*x[r,1]+sign*P[r,2,j]*x[r,2]
                    overlap=max(0.,min(0.,z+h)-max(-.0025,z)); sep=max(0.,z,-.0025-z-h);g=np.sqrt(gbase**2+sep**2);visc=max(gbase,overlap);A=width*.5*g;cd=.75
                    inert=rho*.004/A; resistance=12*mu*visc/(width*.5*g**3);loss=rho/(2*(cd*A)**2)
                    zz=q[r,j,side]+dt*pressure/inert;linear=1+dt*resistance/inert;quad=dt*loss/inert;q[r,j,side]=2*zz/(linear+np.sqrt(linear*linear+4*quad*abs(zz)))
                    jet=q[r,j,side]/(cd*A); jf=-.32*w*dx[r]*.5*.5*rho*jet*abs(jet)*(width/(width+w) if split and j==n-1 else 1.)
                    localv=phi*v[r,0]+P[r,1,j]*v[r,1]+sign*.5*P[r,2,j]*v[r,2]
                    drag=-np.sign(localv)*coef[r]*max(0.,abs(localv)-threshold[r])**2*dx[r]*.5
                    for mode in range(3):
                        force[mode]+=P[r,mode,j]*(jf*(sign*load_center if mode==2 else 1.)+drag*(sign*.5 if mode==2 else 1.))
                    momentum+=rho*q[r,j,side]*abs(jet);fr+=q[r,j,side]
                    if split and j==n-1:
                        ze=x[r,0]+x[r,1]+sign*.5*x[r,2]+rest[r];ov=max(0.,min(0.,ze+h)-max(-.0025,ze));se=max(0.,ze,-.0025-ze-h);gg=np.sqrt(ge**2+se**2);ae=w*.5*gg;ie=rho*.004/ae;re=12*mu*max(ge,ov)/(w*.5*gg**3);ke=rho/(2*(cd*ae)**2)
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
            old_in[r]=fr-np.sum(area[r]*v[r])
        out[i]=qo;dp[i]=pu-pd
    return mom,xx,out,dp,power,lh,vh,vdp,vflow,contacts
