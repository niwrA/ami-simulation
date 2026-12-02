import numpy as np
from numba import njit
@njit
def solve_with_strategy(p,u,fs,pitch,L,W,H,P,M,port,chamber,gap_tip,rest,coefficient,threshold,extra_loss,shape,tuning):
    rho=1.2; mu=1.81e-5; dt=1/fs; n=P.shape[1]; s=(np.arange(n)+.5)/n
    f=np.array([pitch,2*pitch])*tuning; dx=L/n; k=M*(2*np.pi*f)**2; c=M*2*np.pi*f/100
    area=np.empty(2)
    for r in range(2):area[r]=W[r]*dx[r]*np.sum(P[r])
    q=np.zeros((2,n)); x=np.zeros(2); v=x.copy(); mom=np.zeros((2,len(p))); xx=mom.copy(); out=np.zeros(len(p)); dp=out.copy(); flows=xx.copy()
    C=chamber/(rho*343**2); I=rho*.008/port; R=1e5; a=dt/C; beta=dt/I; d=1+dt*R/I+a*beta
    pu=0.; pd=0.; qi=0.; qo=0.; flow=0.
    for i in range(len(p)):
        total=flow-np.dot(area,v)
        if u[i]<=0:qi=0.
        else:
            rhs=qi+beta*(p[i]-pu+a*total); lin=1+dt*R/I+a*beta; quad=beta*rho/(2*(.75*port*u[i])**2)
            qi=2*rhs/(lin+np.sqrt(lin*lin+4*quad*abs(rhs)))
        qo=(qo+beta*(pd+a*total))/d;pu+=a*(qi-total);pd+=a*(total-qo);pressure=pu-pd;flow=0.
        for r in range(2):
            force=0.;momentum=0.;fr=0.;w=W[r]
            for j in range(n):
                h=H[r,j];phi=P[r,j];z=phi*x[r]+rest[r]*(phi if shape[r]==1. else s[j]**shape[r]);gap=35e-6+(gap_tip-35e-6)*s[j];width=2*dx[r]
                if j==n-1:gap=(width*gap+w*150e-6)/(width+w);width+=w
                overlap=max(0.,min(0.,z+h)-max(-.0025,z));separation=max(0.,z,-.0025-z-h);g=np.sqrt(gap**2+separation**2);visc=max(gap,overlap);A=width*g;cd=.75
                inert=rho*.004/A;resistance=12*mu*visc/(width*g**3);loss=rho/(2*(cd*A)**2)
                zz=q[r,j]+dt*pressure/inert;linear=1+dt*resistance/inert;quad=dt*loss/inert;q[r,j]=2*zz/(linear+np.sqrt(linear*linear+4*quad*abs(zz)))
                force+=extra_loss(v[r]*phi,coefficient[r],threshold[r])*dx[r]*phi;jet=q[r,j]/(cd*A);force-=.32*w*dx[r]*phi*.5*rho*jet*abs(jet);momentum+=rho*q[r,j]*abs(jet);fr+=q[r,j]
            v[r]=(v[r]+dt*(force-area[r]*pressure-k[r]*x[r])/M[r])/(1+dt*c[r]/M[r]);x[r]+=dt*v[r];mom[r,i]=momentum;xx[r,i]=x[r];flows[r,i]=fr;flow+=fr
        out[i]=qo;dp[i]=pressure
    return mom,xx,out,dp,flows

