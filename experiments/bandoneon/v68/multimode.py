"""Experimental mode-projected extension of v66 flow closure; torque closure unvalidated."""
import os,sys
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from scipy.signal import resample_poly,welch
from scipy.io.wavfile import write
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'v66'),str(ROOT/'v67')]
os.environ.setdefault('BANDONEON_LEGACY',str(ROOT));sys.argv=[sys.argv[0]]
import geometry_audit as ga
import modal_audit as ma
@njit
def run(p,u,fs,L,W,H,P,m,f,rest,shape,g0,g1,ge,split,port,chamber,coef,threshold,enabled,asym):
    rho=1.2; mu=1.81e-5; dt=1/fs; n=H.shape[1]; dx=L/n; s=(np.arange(n)+.5)/n
    k=m*(2*np.pi*f)**2; c=m*2*np.pi*f/100
    area=np.zeros((2,3))
    for r in range(2):
        for a in range(2):area[r,a]=W[r]*dx[r]*np.sum(P[r,a])*enabled[a]
    q=np.zeros((2,n+1,2)); x=np.zeros((2,3)); v=x.copy(); xx=np.zeros((2,3,len(p))); mom=np.zeros((2,len(p))); out=np.zeros(len(p)); dp=out.copy(); power=np.zeros((2,3,len(p)))
    C=chamber/(rho*343**2); I=rho*.008/port; R=1e5; a=dt/C; beta=dt/I; d=1+dt*R/I+a*beta
    pu=0.; pd=0.; qi=0.; qo=0.; flow=0.
    for i in range(len(p)):
        total=flow-np.sum(area*v)
        if u[i]<=0:qi=0.
        else:
            rhs=qi+beta*(p[i]-pu+a*total); lin=1+dt*R/I+a*beta; quad=beta*rho/(2*(.75*port*u[i])**2)
            qi=2*rhs/(lin+np.sqrt(lin*lin+4*quad*abs(rhs)))
        qo=(qo+beta*(pd+a*total))/d;pu+=a*(qi-total);pd+=a*(total-qo);pressure=pu-pd;flow=0.
        for r in range(2):
            force=np.zeros(3);momentum=0.;fr=0.;w=W[r]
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
                    for mode in range(3):force[mode]+=(jf+drag)*P[r,mode,j]*(sign*.5 if mode==2 else 1.)
                    momentum+=rho*q[r,j,side]*abs(jet);fr+=q[r,j,side]
                    if split and j==n-1:
                        ze=x[r,0]+x[r,1]+sign*.5*x[r,2]+rest[r];ov=max(0.,min(0.,ze+h)-max(-.0025,ze));se=max(0.,ze,-.0025-ze-h);gg=np.sqrt(ge**2+se**2);ae=w*.5*gg;ie=rho*.004/ae;re=12*mu*max(ge,ov)/(w*.5*gg**3);ke=rho/(2*(cd*ae)**2)
                        zz=q[r,n,side]+dt*pressure/ie;li=1+dt*re/ie;qu=dt*ke/ie;q[r,n,side]=2*zz/(li+np.sqrt(li*li+4*qu*abs(zz)))
                        je=q[r,n,side]/(cd*ae);ft=-.32*w*dx[r]*.5*.5*rho*je*abs(je)*w/(width+w)
                        for mode in range(3):force[mode]+=ft*P[r,mode,j]*(sign*.5 if mode==2 else 1.)
                        momentum+=rho*q[r,n,side]*abs(je);fr+=q[r,n,side]
            for mode in range(3):
                if enabled[mode]:
                    F=force[mode]-area[r,mode]*pressure
                    v[r,mode]=(v[r,mode]+dt*(F-k[r,mode]*x[r,mode])/m[r,mode])/(1+dt*c[r,mode]/m[r,mode]);x[r,mode]+=dt*v[r,mode];power[r,mode,i]=F*v[r,mode]
                xx[r,mode,i]=x[r,mode]
            mom[r,i]=momentum;flow+=fr
        out[i]=qo;dp[i]=pressure
    return mom,xx,out,dp,power

def parameters(hand,n):
    pp=ga.params(hand,n,'historical_gap');f,L,W,H,P,M=pp[:6]; shapes=np.zeros((2,3,H.shape[1]));shapes[:,0]=P; masses=np.zeros((2,3)); freqs=masses.copy();masses[:,0]=M;freqs[:,0]=f*np.array([1,2])*pp[14]
    tip=ma.bass.geometry(f,'profile')[-1] if hand=='left' else np.zeros(2)
    hfun=ma.bass.thickness if hand=='left' else lambda s:.00022
    for r in range(2):
        b,t,mb,mt,*_,bv,tz=ma.modes(L[r],W[r],hfun,tip[r],96,tip[r]*W[r]**2/12)
        masses[r,1:]=[mb[1],mt[0]];freqs[r,1:]=[b[1],t[0]]
        s=(np.arange(H.shape[1])+.5)/H.shape[1]; shapes[r,1]=np.interp(s,np.linspace(0,1,97),bv[::2,1]);shapes[r,2]=np.interp(s,np.linspace(0,1,97),tz[:,0])
    return pp,shapes,masses,freqs

def synth(hand,n,fs,variant,seconds=6.4):
    pp,P,m,f=parameters(hand,n);t=np.arange(round(seconds*fs))/fs;p=np.interp(t,[0,.15,2.65,3.55,6.05,6.4],[0,0,800,800,0,0]);u=np.clip((t-.05)/.005,0,1)*np.clip((6.3-t)/.005,0,1)
    if variant=='legacy':
        mom,x,qo,dp,_=ga.A.r.solve_with_strategy(p,u,fs,*pp);xx=np.zeros((2,3,len(t)));xx[:,0]=x;power=np.zeros_like(xx)
    else:
        mode,asym={'split':([1,0,0],0.),'bending':([1,1,0],0.),'symmetric':([1,1,1],0.),'asym':([1,1,1],5e-6),'asym_b1':([1,0,0],5e-6)}[variant]
        mom,xx,qo,dp,power=run(p,u,fs,pp[1],pp[2],pp[3],P,m,f,pp[9],pp[13],pp[15],pp[8],pp[16],pp[19],pp[6],pp[7],pp[10],pp[11],np.array(mode),asym)
    y=resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)+.35*1.2*np.gradient(qo)*fs/(4*np.pi),1,fs//48000)
    assert np.isfinite(y).all() and np.isfinite(xx).all()
    rows=[]
    for phase in ['up','down']:
        for pressure in [200,400,600,800]:
            center=.15+pressure/320 if phase=='up' else 6.05-pressure/320
            if pressure==800:center=2.9 if phase=='up' else 3.3
            a,b=center-.12,center+.12; sl=slice(round(a*fs),round(b*fs)); sy=slice(round(a*48000),round(b*48000)); sig=y[sy]; hz,ps=welch(sig,48000,nperseg=4096); rms=np.sqrt(np.mean(sig**2)); centroid=np.sum(hz*ps)/max(np.sum(ps),1e-30)
            row=dict(hand=hand,midi=n,fs=fs,variant=variant,phase=phase,pressure_Pa=pressure,rms=rms,centroid_Hz=centroid,dp_mean=dp[sl].mean())
            for r in range(2):
                for j,name in enumerate(['B1','B2','T1']):row[f'{name}_{r}_um']=xx[r,j,sl].std()*1e6;row[f'{name}_{r}_power_mW']=power[r,j,sl].mean()*1000
            rows.append(row)
    return y,rows,xx

if __name__=='__main__':
    out=Path(os.environ['V68_OUT']);out.mkdir(exist_ok=True,parents=True)
    cases=[('left',60),('right',67),('right',74)]
    rows=[]; clips={}
    for hand,n in cases:
        for variant in ['legacy','split','bending','symmetric','asym','asym_b1']:
            y,r,x=synth(hand,n,192000,variant);rows+=r;clips[hand,n,variant]=y;print(hand,n,variant,'peak',max(abs(y)),'B2,T1 max um',np.max(np.abs(x[:,1:]))*1e6,flush=True);pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
            write(out/f'{hand}_{n}_{variant}.wav',48000,(ga.b.GAIN*y).astype('float32'))
        err=np.sqrt(np.mean((clips[hand,n,'split']-clips[hand,n,'legacy'])**2))/np.sqrt(np.mean(clips[hand,n,'legacy']**2));print('baseline waveform rel RMS',hand,n,err,flush=True)
        write(out/f'{hand}_{n}_comparison.wav',48000,(ga.b.GAIN*np.concatenate([np.r_[clips[hand,n,k],np.zeros(24000)] for k in ['legacy','bending','asym','asym_b1']])).astype('float32'))
    for variant in ['legacy','bending','asym']:
        write(out/f'all_{variant}.wav',48000,(ga.b.GAIN*np.concatenate([np.r_[clips[h,n,variant],np.zeros(24000)] for h,n in cases])).astype('float32'))
    for variant in ['legacy','asym']:
        y,r,x=synth('right',74,384000,variant);rows+=r;pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False);write(out/f'right_74_{variant}_384k.wav',48000,(ga.b.GAIN*y).astype('float32'));print('refined',variant,flush=True)
