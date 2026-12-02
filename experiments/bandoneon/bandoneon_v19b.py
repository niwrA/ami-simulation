"""Bass mechanical/airflow screening. SI units; exploratory geometries, not measured AA dimensions.
First bending mode from Euler-Bernoulli finite elements with a point tip mass.
Pneumatic solver retains v18 empirical jet loading and diagnostic radiation mix.
"""
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from numba import njit
import csv
ROOT=Path(__file__).parent
E=200e9; STEEL=7800.; FS=96000; SR=48000; BALANCE=.12063170209542971

def thickness(s):
    return .0005*(1-.65*np.sin(np.pi*s)**2)*(1-.20*s)

def beam(L,w,target=None,weighted=False,n=16,ne=48):
    """Consistent mass beam elements, clamped root; tip mass has no rotary inertia."""
    le=L/ne; K=np.zeros((2*ne+2,2*ne+2)); M=K.copy()
    ke=np.array([[12,6*le,-12,6*le],[6*le,4*le**2,-6*le,2*le**2],[-12,-6*le,12,-6*le],[6*le,2*le**2,-6*le,4*le**2]])
    me=np.array([[156,22*le,54,-13*le],[22*le,4*le**2,13*le,-3*le**2],[54,13*le,156,-22*le],[-13*le,-3*le**2,-22*le,4*le**2]])
    for i in range(ne):
        h=thickness((i+.5)/ne); sl=slice(2*i,2*i+4)
        K[sl,sl]+=E*w*h**3/12/le**3*ke; M[sl,sl]+=STEEL*w*h*le/420*me
    K=K[2:,2:]; M=M[2:,2:]
    def eig(mtip):
        mat=M.copy(); mat[-2,-2]+=mtip
        a,v=eigh(K,mat,subset_by_index=[0,0]); return np.sqrt(a[0])/(2*np.pi),v[:,0],mat
    mt=0.
    if weighted:
        f0=eig(0)[0]
        if f0<target: raise ValueError('unweighted pitch below target')
        hi=1e-4
        while eig(hi)[0]>target:hi*=2
        mt=brentq(lambda m:eig(m)[0]-target,0,hi,xtol=1e-14)
    f,v,Mtot=eig(mt); v=v/v[-2]; m=v@Mtot@v; full=np.r_[0.,0.,v]
    s=(np.arange(n)+.5)/n; j=np.minimum((s*ne).astype(int),ne-1); z=s*ne-j
    phi=(1-3*z*z+2*z**3)*full[2*j]+le*(z-2*z*z+z**3)*full[2*j+1]+(3*z*z-2*z**3)*full[2*j+2]+le*(-z*z+z**3)*full[2*j+3]
    return f,phi,m,mt,thickness(s)

def geometry(pitch,kind,n=16):
    f=np.array([pitch,2*pitch]); s=(np.arange(n)+.5)/n
    L=np.empty(2); W=np.empty(2); H=np.empty((2,n)); P=H.copy(); M=np.empty(2); tip=np.zeros(2)
    for r,fr in enumerate(f):
        if kind=='control':
            W[r]=.003; H[r]=.0005
            L[r]=np.sqrt(1.875104**2/(2*np.pi*fr)*.0005*np.sqrt(E/(12*STEEL)))
            b=1.875104; sig=(np.cosh(b)+np.cos(b))/(np.sinh(b)+np.sin(b)); P[r]=(np.cosh(b*s)-np.cos(b*s)-sig*(np.sinh(b*s)-np.sin(b*s)))/2
            M[r]=STEEL*W[r]*.0005*L[r]/n*np.sum(P[r]**2)
        else:
            W[r]=.0045 if fr<150 else .0038
            fref=beam(.04,W[r],n=n)[0]; naturalL=.04*np.sqrt(fref/fr)
            L[r]=min(.04,naturalL)
            freq,P[r],M[r],tip[r],H[r]=beam(L[r],W[r],target=fr,weighted=naturalL>.04,n=n)
            assert abs(freq/fr-1)<1e-5,(freq,fr)
    return L,W,H,P,M,tip

@njit
def solve(p,u,fs,pitch,L,W,H,P,M,port,chamber,gap_tip,rest):
    rho=1.2; mu=1.81e-5; dt=1/fs; n=P.shape[1]; s=(np.arange(n)+.5)/n
    f=np.array([pitch,2*pitch]); dx=L/n; k=M*(2*np.pi*f)**2; c=M*2*np.pi*f/100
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
                h=H[r,j];phi=P[r,j];z=phi*(rest+x[r]);gap=35e-6+(gap_tip-35e-6)*s[j];width=2*dx[r]
                if j==n-1:gap=(width*gap+w*150e-6)/(width+w);width+=w
                overlap=max(0.,min(0.,z+h)-max(-.0025,z));separation=max(0.,z,-.0025-z-h);g=np.sqrt(gap**2+separation**2);visc=max(gap,overlap);A=width*g;cd=.75
                inert=rho*.004/A;resistance=12*mu*visc/(width*g**3);loss=rho/(2*(cd*A)**2)
                zz=q[r,j]+dt*pressure/inert;linear=1+dt*resistance/inert;quad=dt*loss/inert;q[r,j]=2*zz/(linear+np.sqrt(linear*linear+4*quad*abs(zz)))
                jet=q[r,j]/(cd*A);force-=.32*w*dx[r]*phi*.5*rho*jet*abs(jet);momentum+=rho*q[r,j]*abs(jet);fr+=q[r,j]
            v[r]=(v[r]+dt*(force-area[r]*pressure-k[r]*x[r])/M[r])/(1+dt*c[r]/M[r]);x[r]+=dt*v[r];mom[r,i]=momentum;xx[r,i]=x[r];flows[r,i]=fr;flow+=fr
        out[i]=qo;dp[i]=pressure
    return mom,xx,out,dp,flows

def sound(mom,qo,fs=FS):
    return resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)+BALANCE*1.2*np.gradient(qo)*fs/(4*np.pi),1,fs//SR)

def metrics(y,x,flows,pitch):
    z=y[int(.9*SR):int(1.4*SR)];q=flows[:,int(.9*FS):int(1.4*FS)].sum(axis=0)
    ff=np.fft.rfftfreq(len(z),1/SR);power=abs(np.fft.rfft(z*np.hanning(len(z))))**2
    fundamental=power[abs(ff-pitch)<max(5,pitch*.03)].sum();octave=power[abs(ff-2*pitch)<max(5,pitch*.06)].sum()
    return [np.sqrt(np.mean(z*z)),np.mean(q),np.std(q),np.max(abs(x)),power[ff<1000].sum()/max(power.sum(),1e-30),np.sqrt(np.mean(y[int(.15*SR):int(.23*SR)]**2)),10*np.log10((octave+1e-30)/(fundamental+1e-30))]

CASES=[('control','control',120e-6,10e-6,100e-6,.00025),('profile','profile',120e-6,10e-6,100e-6,.00025),('profile_port','profile',180e-6,10e-6,100e-6,.00025),('profile_chamber','profile',180e-6,20e-6,100e-6,.00025)]

def main():
    t=np.arange(FS*2)/FS;u=np.zeros(len(t))
    for a,b in [(.15,.23),(.5,1.5)]:
        ramp=lambda z:.5-.5*np.cos(np.pi*np.clip((t-z)/.005,0,1));u=np.maximum(u,ramp(a)*(1-ramp(b)))
    rows=[];audio={};georows=[]
    for pitch in [73.416,146.832,293.665]:
        geos={k:geometry(pitch,k) for k in ['control','profile']}
        for kind,g in geos.items():
            L,W,H,P,M,tip=g
            for r in range(2):georows.append([pitch,kind,r,pitch*2**r,L[r],W[r],H[r].min(),H[r].max(),M[r],tip[r]])
        for p in [200,500,800]:
            for name,kind,port,ch,gap,rest in CASES:
                L,W,H,P,M,tip=geos[kind];mom,x,qo,dp,flows=solve(np.full_like(t,p),u,FS,pitch,L,W,H,P,M,port,ch,gap,rest)
                y=sound(mom,qo);assert np.isfinite(y).all() and np.isfinite(x).all();row=[pitch,p,name,*metrics(y,x,flows,pitch)];rows.append(row);audio[pitch,p,name]=y;print(row,flush=True)
    for name,header,vals in [('metrics',['hz','pa','case','sustain_rms','mean_flow_m3_s','ac_flow_m3_s','peak_displacement_m','fraction_below_1khz','tap_rms','octave_band_db'],rows),('geometry',['base_hz','case','reed','hz','length_m','width_m','min_thickness_m','max_thickness_m','modal_mass_kg','tip_mass_kg'],georows)]:
        with open(ROOT/f'bandoneon_v19b_{name}.csv','w') as f:w=csv.writer(f);w.writerow(header);w.writerows(vals)
    gain=.85/max(np.max(abs(y)) for y in audio.values());print('common gain',gain,flush=True)
    for name,*_ in CASES:
        y=np.concatenate([audio[f,p,name] for f in [73.416,146.832,293.665] for p in [200,500,800]])
        write(ROOT/f'bandoneon_v19b_{name}.wav',SR,(gain*y).astype(np.float32))

if __name__=='__main__':main()
