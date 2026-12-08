from numba import njit
import numpy as np
@njit
def run_pressure(p,u,fs,L,W,H,P,m,f,rest,shape,g0,g1,ge,split,port,chamber,coef,threshold,enabled,asym,load_center,modal_q,tip_exact,plate,path,edge_power,model,outer,force_model,table,log_min,log_step):
    rho=1.2; mu=1.81e-5; dt=1/fs; n=H.shape[1]; dx=L/n; s=(np.arange(n)+.5)/n
    k=m*(2*np.pi*f)**2; c=m*2*np.pi*f/modal_q
    area=np.zeros((2,3))
    for r in range(2):
        for a in range(2):area[r,a]=W[r]*dx[r]*np.sum(P[r,a])*enabled[a]
    q=np.zeros((2,n+1,2)); x=np.zeros((2,3)); v=x.copy(); xx=np.zeros((2,3,len(p))); mom=np.zeros((2,len(p))); out=np.zeros(len(p)); dp=out.copy(); power=np.zeros((2,3,len(p)))
    C=chamber/(rho*343**2); I=rho*.008/port; R=1e5; a=dt/C; beta=dt/I; d=1+dt*R/I+a*beta
    pu=0.; pd=0.; qi=0.; qo=0.; flow=0.
    lastV=np.zeros((2,n,2)); work=np.zeros((2,3,4,len(p))); forces=np.zeros((2,3,4,len(p)))
    for i in range(len(p)):
        total=flow-np.sum(area*v)
        if u[i]<=0:qi=0.
        else:
            rhs=qi+beta*(p[i]-pu+a*total); lin=1+dt*R/I+a*beta; quad=beta*rho/(2*(.75*port*u[i])**2)
            qi=2*rhs/(lin+np.sqrt(lin*lin+4*quad*abs(rhs)))
        qo=(qo+beta*(pd+a*total))/d;pu+=a*(qi-total);pd+=a*(total-qo);pressure=pu-pd;flow=0.
        for r in range(2):
            force=np.zeros(3);parts=np.zeros((3,4));momentum=0.;fr=0.;w=W[r]
            for j in range(n):
                h=H[r,j];phi=P[r,0,j];z0=rest[r]*(phi if shape[r]==1. else s[j]**shape[r]);gap=g0+(g1-g0)*s[j];width=2*dx[r]
                if j==n-1 and not split:gap=(width*gap+w*ge)/(width+w);width+=w
                for side in range(2):
                    sign=2*side-1.; gbase=gap+sign*asym
                    z=z0+phi*x[r,0]+P[r,1,j]*x[r,1]+sign*P[r,2,j]*x[r,2]
                    overlap=max(0.,min(0.,z+h)-max(-plate,z)); sep=max(0.,z,-plate-z-h);g=(gbase**edge_power+sep**edge_power)**(1/edge_power);visc=max(gbase,overlap);A=width*.5*g;cd=.75
                    inert=rho*path/A if model==0 else rho/(width*.5)*(overlap/g+np.log1p(2*outer/g)/np.pi); resistance=12*mu*visc/(width*.5*g**3);loss=rho/(2*(cd*A)**2)
                    oldq=q[r,j,side];zz=q[r,j,side]+dt*pressure/inert;linear=1+dt*resistance/inert;quad=dt*loss/inert;q[r,j,side]=2*zz/(linear+np.sqrt(linear*linear+4*quad*abs(zz)))
                    jet=q[r,j,side]/(cd*A); jf=-.32*w*dx[r]*.5*.5*rho*jet*abs(jet)*(width/(width+w) if split and j==n-1 else 1.)
                    localv=phi*v[r,0]+P[r,1,j]*v[r,1]+sign*.5*P[r,2,j]*v[r,2]
                    drag=-np.sign(localv)*coef[r]*max(0.,abs(localv)-threshold[r])**2*dx[r]*.5
                    # Pressure relative to the upstream far-field node, inspired by
                    # Ricot et al. Eq. 6 minus Eq. 5. Effective g is a proxy for the ideal gap.
                    if force_model!=0:
                        half=w*.5
                        idx=(np.log(g/half)-log_min)/log_step
                        idx=max(0.,min(idx,table.shape[0]-1.000001))
                        ii=int(idx);frac=idx-ii
                        vals=table[ii]*(1-frac)+table[ii+1]*frac
                        V=q[r,j,side]/A
                        Vdot=(V-lastV[r,j,side])/dt
                        qdot=(q[r,j,side]-oldq)/(dt*width*.5)
                        K0=np.log1p(2*outer/g)/np.pi
                        lastV[r,j,side]=V
                        # Integrated pressure correction: zeroth and first lateral moments.
                        steady=rho*.5*V*V*vals[0]/np.pi**2*half*dx[r]
                        unsteady=rho*(Vdot*half*vals[1]/np.pi-qdot*(vals[2]/np.pi-K0))*half*dx[r]
                        steadyT=rho*.5*V*V*vals[3]/np.pi**2*half*dx[r]
                        unsteadyT=rho*(Vdot*half*vals[4]/np.pi-qdot*(vals[5]/np.pi-.5*K0))*half*dx[r]
                        for mode in range(3):
                            a0=steady if mode!=2 else sign*steadyT
                            a1=unsteady if mode!=2 else sign*unsteadyT
                            dr=drag*(sign*.5 if mode==2 else 1.)
                            parts[mode,1]+=P[r,mode,j]*a0
                            if force_model==2:parts[mode,2]+=P[r,mode,j]*a1
                            parts[mode,3]+=P[r,mode,j]*dr
                            force[mode]+=P[r,mode,j]*(a0+(a1 if force_model==2 else 0.)+dr)
                    else:
                        for mode in range(3):
                            a0=P[r,mode,j]*jf*(sign*load_center if mode==2 else 1.)
                            dr=P[r,mode,j]*drag*(sign*.5 if mode==2 else 1.)
                            parts[mode,1]+=a0;parts[mode,3]+=dr
                            force[mode]+=P[r,mode,j]*(jf*(sign*load_center if mode==2 else 1.)+drag*(sign*.5 if mode==2 else 1.))
                    momentum+=rho*q[r,j,side]*abs(jet);fr+=q[r,j,side]
                    if split and j==n-1:
                        ze=x[r,0]+x[r,1]+sign*.5*x[r,2]+rest[r];ov=max(0.,min(0.,ze+h)-max(-plate,ze));se=max(0.,ze,-plate-ze-h);gg=(ge**edge_power+se**edge_power)**(1/edge_power);ae=w*.5*gg;ie=rho*path/ae if model==0 else rho/(w*.5)*(ov/gg+np.log1p(2*outer/gg)/np.pi);re=12*mu*max(ge,ov)/(w*.5*gg**3);ke=rho/(2*(cd*ae)**2)
                        zz=q[r,n,side]+dt*pressure/ie;li=1+dt*re/ie;qu=dt*ke/ie;q[r,n,side]=2*zz/(li+np.sqrt(li*li+4*qu*abs(zz)))
                        je=q[r,n,side]/(cd*ae);ft=-.32*w*dx[r]*.5*.5*rho*je*abs(je)*w/(width+w)
                        for mode in range(3):
                            tf=ft*(1. if tip_exact else P[r,mode,j])*(sign*.5 if mode==2 else 1.)
                            force[mode]+=tf;parts[mode,1]+=tf
                        momentum+=rho*q[r,n,side]*abs(je);fr+=q[r,n,side]
            for mode in range(3):
                if enabled[mode]:
                    F=force[mode]-area[r,mode]*pressure
                    v[r,mode]=(v[r,mode]+dt*(F-k[r,mode]*x[r,mode])/m[r,mode])/(1+dt*c[r,mode]/m[r,mode]);x[r,mode]+=dt*v[r,mode];power[r,mode,i]=F*v[r,mode]
                xx[r,mode,i]=x[r,mode]
                parts[mode,0]=-area[r,mode]*pressure
                for term in range(4):
                    forces[r,mode,term,i]=parts[mode,term]
                    work[r,mode,term,i]=parts[mode,term]*v[r,mode]
            mom[r,i]=momentum;flow+=fr
        out[i]=qo;dp[i]=pressure
    return mom,xx,out,dp,power,work,forces
