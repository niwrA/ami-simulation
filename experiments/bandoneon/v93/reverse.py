"""Two-mode contact active set coupled to local pressure; experimental SI model."""
import numpy as np
from numba import njit

@njit
def run_reverse(p,u,fs,L,W,H,P,m,f,rest,shape,g0,g1,ge,split,port,chamber,coef,threshold,enabled,asym,load_center,modal_q,tip_exact,active_modes,fl,fw,fmass,fk,fc,rest_shape,shapes,load_area,vcavity,leak,cross_G,seat,tip_rest,reverse_enabled,reverse_mode,reverse_rest,leak_gap,reverse_volume):
    rho=1.2; mu=1.81e-5; dt=1/fs; n=H.shape[1]; dx=L/n; s=(np.arange(n)+.5)/n
    k=m*(2*np.pi*f)**2; c=m*2*np.pi*f/modal_q
    area=np.zeros((2,3))
    for r in range(2):
        for a in range(2):area[r,a]=W[r]*dx[r]*np.sum(P[r,a])*enabled[a]
    q=np.zeros((2,n+1,2)); x=np.zeros((2,3)); v=x.copy(); xx=np.zeros((2,3,len(p))); mom=np.zeros((2,len(p))); out=np.zeros(len(p)); dp=out.copy(); power=np.zeros((2,3,len(p)))
    C=chamber/(rho*343**2); I=rho*.008/port; R=1e5; a=dt/C; beta=dt/I; d=1+dt*R/I+a*beta
    pu=0.; pd=0.; qi=0.; qo=0.; flow=0.
    # Two local pressure regions per active reed. Crossflow is passive, G*(p0-p1).
    pm=np.zeros((2,2)); qf=np.zeros((2,2)); vf=qf.copy(); vq=qf.copy(); old_in=qf.copy()
    downflow=0.; hist=np.zeros((2,2,len(p))); vh=hist.copy(); ph=hist.copy(); ap=hist.copy(); gap_min=np.zeros((2,len(p))); gap_max=gap_min.copy(); residual=gap_min.copy()
    Cm=vcavity/(rho*343**2)
    ra=np.zeros((2,2,3))
    for r in range(2):
        for j in range(n):
            z=min(1,2*j//n)
            for a0 in range(2):ra[r,z,a0]+=W[r]*dx[r]*P[r,a0,j]*enabled[a0]
    nodes=shapes.shape[1]; nz=nodes//2
    # All gaps have phi1>0, rest proportional to phi1. Extreme ratios
    # define the exact feasible cone for the sampled two-mode shape.
    normals=np.zeros((2,2,2)); normals[:,:,0]=1.
    for r in range(2):
        ratio=shapes[r,:,1]/shapes[r,:,0]
        normals[r,0,1]=min(1.,np.min(ratio));normals[r,1,1]=max(1.,np.max(ratio))
    contact=np.zeros((2,len(p))); work=contact.copy(); balance=contact.copy(); postgap=contact.copy()
    # Reverse branch: pressure closes the upstream leather flap over a
    # stationary inactive reed. Positive lift is opposite the pressure force.
    rx=reverse_rest.copy(); rv=np.zeros(2); rp=np.zeros(2)
    rin=np.zeros(2); rout=np.zeros(2); rtotal=0.; rdown=0.
    rh=np.zeros((2,6,len(p))); rbal=np.zeros((2,len(p)))
    for i in range(len(p)):
        total=flow-np.sum(area*v)+rtotal
        if u[i]<=0:qi=0.
        else:
            rhs=qi+beta*(p[i]-pu+a*total); lin=1+dt*R/I+a*beta; quad=beta*rho/(2*(.75*port*u[i])**2)
            qi=2*rhs/(lin+np.sqrt(lin*lin+4*quad*abs(rhs)))
        down=downflow+rdown
        qo=(qo+beta*(pd+a*down))/d;pu+=a*(qi-total);pd+=a*(down-qo);flow=0.;downflow=0.
        rtotal=0.;rdown=0.
        if reverse_enabled:
            for r in range(2):
                # Full flap mass, stiffness, damping of B1 from existing geometry.
                # Curtain area follows lift; static reverse steel slot area from
                # lateral and end clearances. Two separate quadratic losses.
                rev_S=np.abs(load_area[r,0,0]+load_area[r,1,0])
                rev_A1=min(fl[r]*fw[r],(fw[r]+2*.3915*fl[r])*max(rx[r],0.)+(fw[r]+2*fl[r])*leak_gap)
                rev_A2=2*L[r]*(g0+g1)/2+W[r]*ge
                rev_I1=rho*.001/rev_A1; rev_I2=rho*.004/rev_A2
                rev_K1=rho/(2*(.75*rev_A1)**2); rev_K2=rho/(2*(.75*rev_A2)**2)
                rev_Cr=reverse_volume/(rho*343**2)
                rev_M=fmass[r,0]; rev_K=fk[r,0]; rev_Bc=fc[r,0]
                rev_oldx=rx[r];rev_oldv=rv[r];rev_oldp=rp[r]
                rev_denom=rev_M+dt*rev_Bc+dt*dt*rev_K
                rev_al=(rev_M*rev_oldv-dt*rev_K*(rev_oldx-reverse_rest[r])-dt*rev_S*pu)/rev_denom
                rev_mob=dt*rev_S/rev_denom
                if reverse_mode==0:rev_al=0.;rev_mob=0. # rigid at rest
                rev_used=0
                for attempt in range(2):
                    # Backward Euler with pressure and valve velocity coupled.
                    # qin_total = qin - rev_S*v, power reciprocal to closing force.
                    # Solve monotonic scalar continuity residual in local pressure.
                    rev_pp=rev_oldp
                    for it in range(24):
                        rev_z1=rin[r]+dt*(pu-rev_pp)/rev_I1
                        rev_z2=rout[r]+dt*(rev_pp-pd)/rev_I2
                        rev_b1=dt*rev_K1/rev_I1;rev_b2=dt*rev_K2/rev_I2
                        rev_q1=2*rev_z1/(1+np.sqrt(1+4*rev_b1*abs(rev_z1)))
                        rev_q2=2*rev_z2/(1+np.sqrt(1+4*rev_b2*abs(rev_z2)))
                        rev_vv=rev_al+rev_mob*rev_pp
                        rev_res=rev_Cr*(rev_pp-rev_oldp)/dt-rev_q1+rev_S*rev_vv+rev_q2
                        rev_jac=rev_Cr/dt+dt/rev_I1/(1+2*rev_b1*abs(rev_q1))+rev_S*rev_mob+dt/rev_I2/(1+2*rev_b2*abs(rev_q2))
                        rev_step=rev_res/rev_jac
                        rev_pp-=rev_step
                        if abs(rev_step)<1e-10:break
                    # Recompute at final pressure.
                    rev_z1=rin[r]+dt*(pu-rev_pp)/rev_I1;rev_z2=rout[r]+dt*(rev_pp-pd)/rev_I2
                    rev_q1=2*rev_z1/(1+np.sqrt(1+4*rev_b1*abs(rev_z1)))
                    rev_q2=2*rev_z2/(1+np.sqrt(1+4*rev_b2*abs(rev_z2)))
                    rev_vv=rev_al+rev_mob*rev_pp
                    if reverse_mode==0 or rev_oldx+dt*rev_vv>=0.:break
                    rev_al=-rev_oldx/dt;rev_mob=0.;rev_used=1
                rx[r]=max(0.,rev_oldx+dt*rev_vv);rv[r]=rev_vv;rp[r]=rev_pp;rin[r]=rev_q1;rout[r]=rev_q2
                rtotal+=rev_q1-rev_S*rev_vv;rdown+=rev_q2
                rev_reaction=rev_denom*rev_vv-rev_M*rev_oldv+dt*rev_K*(rev_oldx-reverse_rest[r])+dt*rev_S*(pu-rev_pp)
                rev_dE=.5*rev_M*(rev_vv*rev_vv-rev_oldv*rev_oldv)+.5*rev_K*((rx[r]-reverse_rest[r])**2-(rev_oldx-reverse_rest[r])**2)
                rev_fluid=-dt*rev_S*(pu-rev_pp)*rev_vv
                rev_loss=dt*rev_Bc*rev_vv*rev_vv+.5*rev_M*(rev_vv-rev_oldv)**2+.5*rev_K*(rx[r]-rev_oldx)**2
                rbal[r,i]=rev_dE-rev_fluid-rev_reaction*rev_vv+rev_loss
                rh[r,0,i]=rx[r];rh[r,1,i]=rev_vv;rh[r,2,i]=pu-rev_pp
                rh[r,3,i]=rev_q1;rh[r,4,i]=rev_q2;rh[r,5,i]=rev_used
        for r in range(2):
            # The opening at each sampled position depends on both bending modes.
            gmin=1e9;gmax=0.;apert=np.zeros(2)
            for j in range(nodes):
                g=rest_shape[r,j]+shapes[r,j,0]*qf[r,0]+shapes[r,j,1]*qf[r,1]
                gmin=min(gmin,g);gmax=max(gmax,g)
                z=min(1,j//nz)
                apert[z]+=2*fl[r]/nodes*max(0.,g)
            # End opening, using tip-normalized modal coordinates.
            tip=tip_rest[r]+qf[r,0]+qf[r,1]
            apert[1]+=fw[r]*max(0.,tip)
            gap_min[r,i]=min(gmin,tip);gap_max[r,i]=max(gmax,tip)
            al=np.zeros(2); B=np.zeros((2,2)); denoms=np.ones(2)
            for j in range(active_modes):
                den=fmass[r,j]+dt*fc[r,j]+dt*dt*fk[r,j]
                denoms[j]=den
                al[j]=(fmass[r,j]*vf[r,j]-dt*fk[r,j]*qf[r,j])/den
                for z in range(2):B[j,z]=dt*load_area[r,z,j]/den
            free_al=al.copy();free_B=B.copy(); oldq=qf[r].copy(); oldv=vf[r].copy()
            gap0=tip_rest[r]+oldq[0]+normals[r,0,1]*oldq[1]
            gap1=tip_rest[r]+oldq[0]+normals[r,1,1]*oldq[1]
            accepted=False; used=0; reaction=np.zeros(2)
            for mask in range(4 if seat else 1):
                al=free_al.copy(); B=free_B.copy()
                if mask==1 or mask==2:
                    idx=mask-1; h=normals[r,idx]; target=-(gap0 if idx==0 else gap1)/dt
                    hmob=h/denoms; norm=np.dot(h,hmob)
                    al+=hmob*(target-np.dot(h,al))/norm
                    for z in range(2):B[:,z]-=hmob*np.dot(h,B[:,z])/norm
                elif mask==3:
                    # Both extreme constraints active: all sampled gaps closed.
                    al[0]=(-tip_rest[r]-oldq[0])/dt;al[1]=-oldq[1]/dt;B[:,:]=0.
                # Fluid continuity coupled implicitly to flap swept volume.
                D=np.zeros((2,2));rhs=np.zeros(2);bs=np.zeros(2);qu=np.zeros(2)
                for z in range(2):
                    A=min(fl[r]*fw[r]/2,apert[z]+leak[r,z])
                    ap[r,z,i]=A
                    Ival=rho*.001/A;bs[z]=dt/Ival
                    qu[z]=rho/(2*(.75*A)**2)
                    D[z,z]=Cm[r,z]/dt+cross_G
                    D[z,1-z]=-cross_G
                    rhs[z]=Cm[r,z]/dt*(pm[r,z]-pd)+old_in[r,z]
                    for j in range(2):
                        rhs[z]-=load_area[r,z,j]*al[j]
                        for zz in range(2):D[z,zz]+=load_area[r,z,j]*B[j,zz]
                det=D[0,0]*D[1,1]-D[0,1]*D[1,0]
                I00=D[1,1]/det;I01=-D[0,1]/det;I10=-D[1,0]/det;I11=D[0,0]/det
                # Newton on the two passive outlet flows; positive definite Jacobian.
                q0=vq[r,0];q1=vq[r,1]
                rr0=I00*rhs[0]+I01*rhs[1];rr1=I10*rhs[0]+I11*rhs[1]
                for it in range(12):
                    e0=(q0-vq[r,0])/bs[0]+qu[0]*q0*abs(q0)+I00*q0+I01*q1-rr0
                    e1=(q1-vq[r,1])/bs[1]+qu[1]*q1*abs(q1)+I10*q0+I11*q1-rr1
                    j0=1/bs[0]+2*qu[0]*abs(q0)+I00
                    j1=1/bs[1]+2*qu[1]*abs(q1)+I11
                    dd=j0*j1-I01*I10
                    dq0=(j1*e0-I01*e1)/dd;dq1=(j0*e1-I10*e0)/dd
                    q0-=dq0;q1-=dq1
                    if max(abs(dq0),abs(dq1))<1e-14:break
                e0=(q0-vq[r,0])/bs[0]+qu[0]*q0*abs(q0)+I00*q0+I01*q1-rr0
                e1=(q1-vq[r,1])/bs[1]+qu[1]*q1*abs(q1)+I10*q0+I11*q1-rr1
                residual[r,i]=max(abs(e0),abs(e1))
                delta0=rr0-I00*q0-I01*q1;delta1=rr1-I10*q0-I11*q1
                vv=al+B[:,0]*delta0+B[:,1]*delta1
                qnext=oldq+dt*vv
                g0next=tip_rest[r]+qnext[0]+normals[r,0,1]*qnext[1]
                g1next=tip_rest[r]+qnext[0]+normals[r,1,1]*qnext[1]
                reaction=denoms*(vv-free_al-free_B[:,0]*delta0-free_B[:,1]*delta1)
                valid=True
                if mask==1 or mask==2:valid=reaction[0]>=-1e-14
                if mask==3:
                    h0=normals[r,0,1];h1=normals[r,1,1]
                    lam1=(reaction[1]-h0*reaction[0])/(h1-h0);lam0=reaction[0]-lam1
                    valid=lam0>=-1e-14 and lam1>=-1e-14
                if not seat or (min(g0next,g1next)>=-1e-12 and valid):
                    accepted=True;used=mask;break
            if not accepted:raise ValueError('no admissible contact state')
            pm[r,0]=pd+delta0;pm[r,1]=pd+delta1
            vq[r,0]=q0;vq[r,1]=q1
            for j in range(2):
                vf[r,j]=vv[j];qf[r,j]=qnext[j]
                hist[r,j,i]=qf[r,j];vh[r,j,i]=vf[r,j];ph[r,j,i]=pm[r,j]-pd
            contact[r,i]=used
            work[r,i]=np.dot(reaction,vv) if used else 0.
            # BE mechanical work identity, with contact impulse work.
            dvel=vv-oldv;dq=qnext-oldq
            dE=.5*np.sum(fmass[r]*(vv**2-oldv**2)+fk[r]*(qnext**2-oldq**2))
            fluidwork=dt*np.dot(load_area[r,0]*delta0+load_area[r,1]*delta1,vv)
            losses=dt*np.sum(fc[r]*vv**2)+.5*np.sum(fmass[r]*dvel**2+fk[r]*dq**2)
            balance[r,i]=dE-fluidwork-work[r,i]+losses
            postgap[r,i]=min(g0next,g1next)
            downflow+=q0+q1
            for z in range(2):
                for j in range(2):downflow+=load_area[r,z,j]*vf[r,j]
        for r in range(2):
            force=np.zeros(3);momentum=0.;fr=0.;w=W[r]
            frz=np.zeros(2)
            for j in range(n):
                zone=min(1,2*j//n);pressure=pu-pm[r,zone]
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
                    momentum+=rho*q[r,j,side]*abs(jet);fr+=q[r,j,side];frz[zone]+=q[r,j,side]
                    if split and j==n-1:
                        ze=x[r,0]+x[r,1]+sign*.5*x[r,2]+rest[r];ov=max(0.,min(0.,ze+h)-max(-.0025,ze));se=max(0.,ze,-.0025-ze-h);gg=np.sqrt(ge**2+se**2);ae=w*.5*gg;ie=rho*.004/ae;re=12*mu*max(ge,ov)/(w*.5*gg**3);ke=rho/(2*(cd*ae)**2)
                        zz=q[r,n,side]+dt*pressure/ie;li=1+dt*re/ie;qu=dt*ke/ie;q[r,n,side]=2*zz/(li+np.sqrt(li*li+4*qu*abs(zz)))
                        je=q[r,n,side]/(cd*ae);ft=-.32*w*dx[r]*.5*.5*rho*je*abs(je)*w/(width+w)
                        for mode in range(3):force[mode]+=ft*(1. if tip_exact else P[r,mode,j])*(sign*.5 if mode==2 else 1.)
                        momentum+=rho*q[r,n,side]*abs(je);fr+=q[r,n,side];frz[zone]+=q[r,n,side]
            for mode in range(3):
                if enabled[mode]:
                    F=force[mode]-ra[r,0,mode]*(pu-pm[r,0])-ra[r,1,mode]*(pu-pm[r,1])
                    v[r,mode]=(v[r,mode]+dt*(F-k[r,mode]*x[r,mode])/m[r,mode])/(1+dt*c[r,mode]/m[r,mode]);x[r,mode]+=dt*v[r,mode];power[r,mode,i]=F*v[r,mode]
                xx[r,mode,i]=x[r,mode]
            mom[r,i]=momentum;flow+=fr
            for zone in range(2):
                old_in[r,zone]=frz[zone]-np.sum(ra[r,zone]*v[r])
        out[i]=qo;dp[i]=pu-pd
    return mom,xx,out,dp,power,hist,vh,ph,ap,gap_min,gap_max,residual,contact,work,balance,postgap,rh,rbal
