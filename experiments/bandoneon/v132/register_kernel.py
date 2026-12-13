"""Multiple v114 note chambers with one implicit bellows state; no leather branch.
The reed step is copied from the v114 kernel. Each chamber keeps its own states.
"""
from numba import njit
import numpy as np
from shared_bellows import solve_shared

@njit(cache=True)
def reed_step(i,pressure,dt,L,W,H,P,m,f,rest,shape,g0,g1,ge,split,coef,threshold,enabled,asym,load_center,modal_q,tip_exact,plate,path,edge_power,k,c,area,q,x,v,xx,mom,power,dx,s,zrest,gaps,widths,gpowers,cd_closed,cd_open,cd_scale,direction_scale):
    rho=1.2; mu=1.81e-5; n=H.shape[1]
    flow=0.
    for r in range(2):
        force=np.zeros(3);momentum=0.;fr=0.;w=W[r]
        for j in range(n):
            h=H[r,j];phi=P[r,0,j];z0=zrest[r,j];gap=gaps[r,j];width=widths[r,j]
            for side in range(2):
                sign=2*side-1.; gbase=gap+sign*asym
                z=z0+phi*x[r,0]+P[r,1,j]*x[r,1]+sign*P[r,2,j]*x[r,2]
                overlap=max(0.,min(0.,z+h)-max(-plate,z)); sep=max(0.,z,-plate-z-h);g=(gpowers[r,j,side]+sep**edge_power)**(1/edge_power);visc=max(gbase,overlap);A=width*.5*g;cd=cd_closed+(cd_open-cd_closed)*sep/(cd_scale*(gbase+overlap)+sep)
                inert=rho*path/A; resistance=12*mu*visc/(width*.5*g**3);loss=rho/(2*(cd*A)**2)
                zz=q[r,j,side]+dt*pressure/inert;linear=1+dt*resistance/inert;quad=dt*loss/inert;q[r,j,side]=2*zz/(linear+np.sqrt(linear*linear+4*quad*abs(zz)))
                jet=q[r,j,side]/(cd*A); jf=-.32*w*dx[r]*.5*.5*rho*jet*abs(jet)*(width/(width+w) if split and j==n-1 else 1.)
                localv=phi*v[r,0]+P[r,1,j]*v[r,1]+sign*.5*P[r,2,j]*v[r,2]
                drag=-np.sign(localv)*coef[r]*max(0.,abs(localv)-threshold[r])**2*dx[r]*.5
                for mode in range(3):
                    force[mode]+=P[r,mode,j]*(jf*(sign*load_center if mode==2 else 1.)+drag*(sign*.5 if mode==2 else 1.))
                ratio=sep/(direction_scale*(gbase+overlap)) if direction_scale>0 else 0.; momentum+=rho*q[r,j,side]*abs(jet)/np.sqrt(1+ratio*ratio);fr+=q[r,j,side]
                if split and j==n-1:
                    ze=x[r,0]+x[r,1]+sign*.5*x[r,2]+rest[r];ov=max(0.,min(0.,ze+h)-max(-plate,ze));se=max(0.,ze,-plate-ze-h);gg=(ge**edge_power+se**edge_power)**(1/edge_power);ae=w*.5*gg;cd=cd_closed+(cd_open-cd_closed)*se/(cd_scale*(ge+ov)+se);ie=rho*path/ae;re=12*mu*max(ge,ov)/(w*.5*gg**3);ke=rho/(2*(cd*ae)**2)
                    zz=q[r,n,side]+dt*pressure/ie;li=1+dt*re/ie;qu=dt*ke/ie;q[r,n,side]=2*zz/(li+np.sqrt(li*li+4*qu*abs(zz)))
                    je=q[r,n,side]/(cd*ae);ft=-.32*w*dx[r]*.5*.5*rho*je*abs(je)*w/(width+w)
                    for mode in range(3):force[mode]+=ft*(1. if tip_exact else P[r,mode,j])*(sign*.5 if mode==2 else 1.)
                    ratio=se/(direction_scale*(ge+ov)) if direction_scale>0 else 0.; momentum+=rho*q[r,n,side]*abs(je)/np.sqrt(1+ratio*ratio);fr+=q[r,n,side]
        for mode in range(3):
            if enabled[mode]:
                F=force[mode]-area[r,mode]*pressure
                v[r,mode]=(v[r,mode]+dt*(F-k[r,mode]*x[r,mode])/m[r,mode])/(1+dt*c[r,mode]/m[r,mode]);x[r,mode]+=dt*v[r,mode];power[r,mode,i]=F*v[r,mode]
            xx[r,mode,i]=x[r,mode]
        mom[r,i]=momentum;flow+=fr
    return flow

@njit(cache=True)
def parallel_step(i,pressure,dt,L,W,H,P,m,f,rest,shape,g0,g1,ge,split,coef,threshold,enabled,asym,load_center,modal_q,tip_exact,plate,path,edge_power,k,c,area,q,x,v,xx,mom,power,qex,exposed_cd,exposed_path_scale,force_rule,dx,s,zrest,gaps,widths,gpowers):
    rho=1.2; mu=1.81e-5; n=H.shape[1]
    flow=0.
    for r in range(2):
        force=np.zeros(3);momentum=0.;fr=0.;w=W[r]
        for j in range(n):
            h=H[r,j];phi=P[r,0,j];z0=zrest[r,j];gap=gaps[r,j];width=widths[r,j]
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
    return flow

@njit(cache=True)
def run_block(p,u,fs,L,W,H,P,m,f,rest,shape,g0,g1,ge,split,port,chamber,coef,threshold,enabled,asym,load_center,modal_q,tip_exact,plate,path,edge_power,bellows_volume,actuator_tau,compensation,feedback_tau,closure,exposed_cd,exposed_path_scale,force_rule,valve_mode,closing_pa,valve_hz,valve_Q,perimeter_factor,cd_closed,cd_open,cd_scale,direction_scale,state=None):
    rho=1.2; mu=1.81e-5; dt=1/fs; nn=L.shape[0]; n=H.shape[2]; nt=len(p)
    if u.shape!=(nn,nt) or bellows_volume<0 or actuator_tau<=0 or feedback_tau<=0 or compensation<0 or compensation>1:raise ValueError('invalid inputs')
    if closure.shape!=(nn,) or valve_mode.shape!=(nn,):raise ValueError('bad closure shape')
    for j in range(nn):
        if closure[j]<0 or closure[j]>1 or (closure[j]==1 and split[j]):raise ValueError('unsupported aperture/split')
        if valve_mode[j]<0 or valve_mode[j]>1 or (valve_mode[j] and closure[j]!=1):raise ValueError('unsupported valve')
        if exposed_cd[j]<=0 or exposed_path_scale[j]<=0 or closing_pa[j]<=0 or valve_hz[j]<=0 or valve_Q[j]<=0 or perimeter_factor[j]<=0:raise ValueError('nonpositive closure parameter')
    k=m*(2*np.pi*f)**2; c=m*2*np.pi*f/modal_q
    area=np.zeros((nn,2,3))
    for j in range(nn):
        dx=L[j]/n
        for r in range(2):
            for a0 in range(2):area[j,r,a0]=W[j,r]*dx[r]*np.sum(P[j,r,a0])*enabled[a0]
    dx_all=L/n; coords=(np.arange(n)+.5)/n
    zrest=np.zeros((nn,2,n)); gaps=zrest.copy(); widths=zrest.copy(); gpowers=np.zeros((nn,2,n,2))
    for j in range(nn):
        for r in range(2):
            for i0 in range(n):
                zrest[j,r,i0]=rest[j,r]*(P[j,r,0,i0] if shape[j,r]==1. else coords[i0]**shape[j,r])
                gap=g0[j]+(g1[j]-g0[j])*coords[i0];width=2*dx_all[j,r];w=W[j,r]
                if i0==n-1 and not split[j]:gap=(width*gap+w*ge[j])/(width+w);width+=w
                gaps[j,r,i0]=gap;widths[j,r,i0]=width
                for side in range(2):gpowers[j,r,i0,side]=(gap+(2*side-1.)*asym)**edge_power[j]
    # Never-opened valve-free chambers remain exactly at rest.
    # Once opened, always simulate them, including release tails.
    started=np.zeros(nn,dtype=np.bool_)
    q=np.zeros((nn,2,n+1,2)); qex=q.copy(); x=np.zeros((nn,2,3)); v=x.copy()
    xx=np.zeros((nn,2,3,nt)); mom=np.zeros((nn,2,nt)); out=np.zeros((nn,nt)); dp=out.copy(); power=np.zeros((nn,2,3,nt))
    C=chamber/(rho*343**2); I=rho*.008/port; R=1e5; a=dt/C; beta=dt/I; d=1+dt*R/I+a*beta
    pu=np.zeros(nn);pd=pu.copy();qi=pu.copy();qo=pu.copy();flow=pu.copy()
    total=pu.copy();offset=pu.copy();quad=pu.copy();opened=np.zeros(nn,dtype=np.bool_)
    cb=bellows_volume/(rho*343**2);relax=dt/actuator_tau;pb=0.
    qslow=0.; trace=np.zeros((4,nt));inlet=np.zeros((nn,nt))
    hrest=.0002
    Av=.4*L*W
    kv=Av*closing_pa.reshape((nn,1))/hrest
    mv=kv/(2*np.pi*valve_hz.reshape((nn,1)))**2
    cv=mv*2*np.pi*valve_hz.reshape((nn,1))/valve_Q.reshape((nn,1))
    perimeter=perimeter_factor.reshape((nn,1))*(2*L+W)
    vg=np.full((nn,2),hrest); vv=np.zeros((nn,2)); vq=np.zeros((nn,2))
    vtrace=np.zeros((nn,2,6,nt))
    if state is not None:
        q,qex,x,v,pu,pd,qi,qo,flow,started,pb,qslow,vg,vv,vq=state
    for i in range(nt):
        old_pb=pb; cmd=p[i];lam=0.
        if cb>0 and compensation>0:
            cmd+=compensation*actuator_tau/cb*qslow
        pfree=cmd
        if cb>0:
            pfree=(pb+relax*cmd)/(1+relax);lam=dt/(cb*(1+relax))
        for j in range(nn):
            total[j]=flow[j]-np.sum(area[j]*v[j])
            if valve_mode[j]:total[j]-=np.sum(Av[j]*vv[j])
            opened[j]=u[j,i]>0
            offset[j]=qi[j]+beta[j]*(-pu[j]+a[j]*total[j]);quad[j]=0.
            if opened[j]:quad[j]=beta[j]*rho/(2*(.75*port[j]*u[j,i])**2)
        # Single-note case retains v114 direct quadratic expression exactly.
        if nn==1:
            if not opened[0]:qi[0]=0.
            else:
                rhs=qi[0]+beta[0]*(pfree-pu[0]+a[0]*total[0]);lin=d[0]+beta[0]*lam
                qi[0]=2*rhs/(lin+np.sqrt(lin*lin+4*quad[0]*abs(rhs)))
            pb=pfree-lam*qi[0]
        else:pb,qi=solve_shared(pfree,lam,offset,beta,d,quad,opened)
        qsum=np.sum(qi);trace[0,i]=pb;trace[1,i]=qsum
        if cb>0:
            qa=cb*(cmd-pb)/actuator_tau;delta=pb-old_pb;trace[2,i]=qa
            trace[3,i]=dt*pb*(qa-qsum)-cb*(old_pb*delta+delta*delta)
        qslow+=(dt/(feedback_tau+dt))*(qsum-qslow)
        for j in range(nn):
            inlet[j,i]=qi[j]
            if not started[j] and not valve_mode[j]:
                if not opened[j]:continue
                started[j]=True
            qo[j]=(qo[j]+beta[j]*(pd[j]+a[j]*total[j]))/d[j];pu[j]+=a[j]*(qi[j]-total[j]);pd[j]+=a[j]*(total[j]-qo[j]);pressure=pu[j]-pd[j]
            if closure[j]==0:
                flow[j]=reed_step(i,pressure,dt,L[j],W[j],H[j],P[j],m[j],f[j],rest[j],shape[j],g0[j],g1[j],ge[j],split[j],coef[j],threshold[j],enabled,asym,load_center,modal_q[j],tip_exact,plate[j],path[j],edge_power[j],k[j],c[j],area[j],q[j],x[j],v[j],xx[j],mom[j],power[j],dx_all[j],coords,zrest[j],gaps[j],widths[j],gpowers[j],cd_closed[j],cd_open[j],cd_scale[j],direction_scale[j])
            else:
                flow[j]=parallel_step(i,pressure,dt,L[j],W[j],H[j],P[j],m[j],f[j],rest[j],shape[j],g0[j],g1[j],ge[j],split[j],coef[j],threshold[j],enabled,asym,load_center,modal_q[j],tip_exact,plate[j],path[j],edge_power[j],k[j],c[j],area[j],q[j],x[j],v[j],xx[j],mom[j],power[j],qex[j],exposed_cd[j],exposed_path_scale[j],force_rule[j],dx_all[j],coords,zrest[j],gaps[j],widths[j],gpowers[j])
            if valve_mode[j]:
                for r in range(2):
                    g=vg[j,r]; vel=vv[j,r]
                    if True:
                        F=-Av[j,r]*pressure
                        newv=(mv[j,r]*vel+dt*(F-kv[j,r]*(g-hrest)))/(mv[j,r]+dt*cv[j,r]+dt*dt*kv[j,r])
                        newg=g+dt*newv
                        if newg<0.:
                            newg=0.; newv=-g/dt
                        reaction=mv[j,r]*(newv-vel)/dt+cv[j,r]*newv+kv[j,r]*(newg-hrest)-F
                        dE=.5*mv[j,r]*(newv**2-vel**2)+.5*kv[j,r]*((newg-hrest)**2-(g-hrest)**2)
                        loss=dt*cv[j,r]*newv**2+.5*mv[j,r]*(newv-vel)**2+.5*kv[j,r]*(newg-g)**2
                        vtrace[j,r,3,i]=dt*F*newv
                        vtrace[j,r,4,i]=reaction
                        vtrace[j,r,5,i]=dt*(F+reaction)*newv-dE-loss
                        vg[j,r]=newg; vv[j,r]=newv
                    gap=vg[j,r]
                    if gap>1e-10:
                        A=perimeter[j,r]*gap
                        inert=rho*.001/A; resistance=12*mu*.0005/(perimeter[j,r]*gap**3); loss=rho/(2*(.75*A)**2)
                        zz=vq[j,r]+dt*pressure/inert; lin=1+dt*resistance/inert; vq_quad=dt*loss/inert
                        vq[j,r]=2*zz/(lin+np.sqrt(lin*lin+4*vq_quad*abs(zz)))
                    else:vq[j,r]=0.
                    flow[j]+=vq[j,r]
                    vtrace[j,r,0,i]=vg[j,r];vtrace[j,r,1,i]=vv[j,r];vtrace[j,r,2,i]=vq[j,r]
            out[j,i]=qo[j];dp[j,i]=pressure
    return (mom,xx,out,dp,power,trace,inlet,vtrace),(q,qex,x,v,pu,pd,qi,qo,flow,started,pb,qslow,vg,vv,vq)
