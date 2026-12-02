"""Passive finite-volume chamber pressure strategies; SI units.
Four compliance nodes, two internal inertances and one outlet inertance.
Legacy control is unchanged. Backward Euler with nonlinear inlet solved exactly.
"""
from pathlib import Path
import sys,csv
import numpy as np
from numba import njit
from scipy.signal import resample_poly
from scipy.io.wavfile import write
ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT.parent/'v44'))
import sweep
from sweep import g
rho=1.2; sound=343.
@njit
def distributed(state,total,p,u,dt,port,Ainv,a,beta):
    rhs=state.copy();rhs[1]-=a*total;rhs[2]+=a*total
    pred=Ainv@rhs
    qi=0.
    if u>0:
        h=state[7]+beta*(p-pred[0])
        lin=1+dt*1e5/(rho*.008/port)+beta*a*Ainv[0,0]
        quad=beta*rho/(2*(.75*port*u)**2)
        qi=2*h/(lin+np.sqrt(lin*lin+4*quad*abs(h)))
    pred+=Ainv[:,0]*(a*qi);pred[7]=qi
    return pred,pred[1]-pred[2],pred[6]

def matrix(fs,volume,port,length):
    dt=1/fs; C=volume/2/(rho*sound**2); a=dt/C
    # Each chamber is represented by two equal-volume cells.
    # area = total volume / full chamber length, link length = half length.
    I=rho*length**2/(2*volume); b=dt/I
    Io=rho*.008/port; bo=dt/Io
    A=np.eye(8)
    A[0,4]=a;A[1,4]=-a;A[2,5]=a;A[3,5]=-a;A[3,6]=a
    A[4,0]=-b;A[4,1]=b;A[5,2]=-b;A[5,3]=b
    A[6,3]=-bo;A[6,6]+=dt*1e5/Io
    return np.linalg.inv(A),a,bo
src=(ROOT.parent/'v37/tuned_kernel.py').read_text()
src=src.replace('shape,tuning):','shape,tuning,gap_root,gap_end,Ainv,a,beta,pressure_step):').replace('gap=35e-6+(gap_tip-35e-6)*s[j]','gap=gap_root+(gap_tip-gap_root)*s[j]').replace('w*150e-6','w*gap_end')
# Avoid shadowing matrix coefficient a and beta with original constants.
src=src.replace('C=chamber/(rho*343**2); I=rho*.008/port; R=1e5; a=dt/C; beta=dt/I; d=1+dt*R/I+a*beta','state=np.zeros(8)')
start=src.index('        if u[i]<=0:');end=src.index('        for r in range(2):',start)
src=src[:start]+'''        state,pressure,qo=pressure_step(state,total,p[i],u[i],dt,port,Ainv,a,beta)
        flow=0.
'''+src[end:]
exec(src)

def run(n,kind,length,seconds=.95,fs=192000,pressure=500):
    f=440*2**((n-69)/12)
    if kind=='profile':
        L,W,H,P,M,rest,_=g.geometry(f,'combined');gr,gt,ge=35e-6,70e-6,100e-6
    else:
        L,W,H,P,M=g.c.a.music.uniform(f,.00022);rest=np.clip(.01*L,60e-6,250e-6);gr,gt,ge=25e-6,40e-6,75e-6
    t=np.arange(int(seconds*fs))/fs;u=g.c.a.valve(t,[(.03,.13),(.36,.86)]);p=np.full_like(t,float(pressure))
    args=(p,u,fs,f,L,W,H,P,M,120e-6,10e-6,gt,rest,np.zeros(2),np.zeros(2),g.c.a.no_extra_loss,np.ones(2),np.ones(2),gr,ge)
    if length==0: mom,x,qo,dp,flows=g.solve_with_strategy(*args)
    else: mom,x,qo,dp,flows=solve_with_strategy(*args,*matrix(fs,10e-6,120e-6,length),distributed)
    y=resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)+g.c.b.BALANCE*1.2*np.gradient(qo)*fs/(4*np.pi),1,fs//48000)
    sl=slice(int(.62*fs),int(.83*fs)); sd=np.std(x[:,sl],axis=1);rms=np.sqrt(np.mean(y[29760:39840]**2))
    return y,[n,kind,length,fs,*L,*W,*sd,rms,np.mean(dp[sl]),np.std(dp[sl])]

if __name__=='__main__':
    rows=[]; clips={}; gain=float((ROOT.parent/'v44/gain.txt').read_text())
    for kind in ['tight','profile']:
        for length in [0,.02,.04]:
            name=f'{kind}_{round(length*1000)}mm'; clips[name]=[]
            for n in [81,84,88,95]:
                y,row=run(n,kind,length);assert np.isfinite(y).all();rows.append(row);clips[name].append(y);print(row,flush=True)
            peak=np.max(np.abs(np.concatenate(clips[name])*gain));print('peak',peak,flush=True)
            if peak<=1:write(ROOT/f'{name}.wav',48000,(np.concatenate(clips[name])*gain).astype(np.float32))
            with open(ROOT/'results.csv','w') as f:w=csv.writer(f);w.writerow(['midi','geometry','chamber_length_m','fs','L0_m','L1_m','W0_m','W1_m','sd0_m','sd1_m','rms','mean_dp_pa','sd_dp_pa']);w.writerows(rows)
