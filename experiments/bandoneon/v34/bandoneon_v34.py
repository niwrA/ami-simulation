"""Selectable experimental CFD-informed loss closure for v19c.
NOT a validated CFD force model. Retains empirical excitation and adds passive
velocity-dependent drag calibrated to negative work at .5 mm, 147 Hz, 500 Pa.
Other conditions extrapolate this correction. No audio envelopes or EQ.
"""
from pathlib import Path
import sys, os, csv, argparse
import numpy as np
from scipy.signal import fftconvolve
from scipy.io.wavfile import write
from numba import njit
ROOT=Path(__file__).parent
LEGACY=ROOT.parent if (ROOT.parent/'bandoneon_v19b.py').exists() else ROOT.parent/'v33-repo/experiments/bandoneon'
sys.path.insert(0,str(Path(os.environ.get('BANDONEON_LEGACY',LEGACY))))
import bandoneon_v19b as b
import bandoneon_v19_music as music
@njit
def no_extra_loss(v,c,v0):return 0.
@njit
def thresholded_drag(v,c,v0):return -np.sign(v)*c*max(0.,abs(v)-v0)**2

@njit
def solve_with_strategy(p,u,fs,pitch,L,W,H,P,M,port,chamber,gap_tip,rest,coefficient,threshold,extra_loss):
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
                h=H[r,j];phi=P[r,j];z=phi*(rest[r]+x[r]);gap=35e-6+(gap_tip-35e-6)*s[j];width=2*dx[r]
                if j==n-1:gap=(width*gap+w*150e-6)/(width+w);width+=w
                overlap=max(0.,min(0.,z+h)-max(-.0025,z));separation=max(0.,z,-.0025-z-h);g=np.sqrt(gap**2+separation**2);visc=max(gap,overlap);A=width*g;cd=.75
                inert=rho*.004/A;resistance=12*mu*visc/(width*g**3);loss=rho/(2*(cd*A)**2)
                zz=q[r,j]+dt*pressure/inert;linear=1+dt*resistance/inert;quad=dt*loss/inert;q[r,j]=2*zz/(linear+np.sqrt(linear*linear+4*quad*abs(zz)))
                force+=extra_loss(v[r]*phi,coefficient,threshold)*dx[r]*phi;jet=q[r,j]/(cd*A);force-=.32*w*dx[r]*phi*.5*rho*jet*abs(jet);momentum+=rho*q[r,j]*abs(jet);fr+=q[r,j]
            v[r]=(v[r]+dt*(force-area[r]*pressure-k[r]*x[r])/M[r])/(1+dt*c[r]/M[r]);x[r]+=dt*v[r];mom[r,i]=momentum;xx[r,i]=x[r];flows[r,i]=fr;flow+=fr
        out[i]=qo;dp[i]=pressure
    return mom,xx,out,dp,flows

STRATEGIES={'control':no_extra_loss,'cfd_drag':thresholded_drag}
FS=b.FS;SR=b.SR

def calibration():
    row=np.genfromtxt(ROOT/'cfd_reference.csv',delimiter=',',names=True)[-1]
    assert row['cycle']==3 and row['amplitude_mm']==.5
    work=-float(row['full_corrected_work_uJ_m'])*1e-6
    freq=147.;omega=2*np.pi*freq;v0=omega*.0003
    v=omega*.0005*np.cos(2*np.pi*np.arange(100000)/100000)
    return work/(np.mean(np.maximum(0,np.abs(v)-v0)**2*np.abs(v))/freq),v0,work

def valve(t,intervals):
    u=np.zeros(len(t))
    for a,e in intervals:
        ramp=lambda start:.5-.5*np.cos(np.pi*np.clip((t-start)/.005,0,1));u=np.maximum(u,ramp(a)*(1-ramp(e)))
    return u

def simulate(kind,p,u,pitch,hand='L'):
    if hand=='L':L,W,H,P,M,tip=b.geometry(pitch,'profile');rest=L*.01
    else:L,W,H,P,M=music.uniform(pitch,.00022);rest=np.full(2,.00025)
    c,v0,_=calibration();mom,x,qo,dp,flows=solve_with_strategy(p,u,FS,pitch,L,W,H,P,M,120e-6,10e-6,100e-6,rest,c,v0,STRATEGIES[kind])
    y=b.sound(mom,qo);assert np.isfinite(y).all() and np.isfinite(x).all();return y,x,flows

def rms(x):return np.sqrt(np.mean(x*x))

def isolated():
    t=np.arange(2*FS)/FS;u=valve(t,[(.15,.23),(.5,1.5)])
    outs={k:[] for k in STRATEGIES};rows=[]
    for pitch in [73.416,97.999,146.832,293.665]:
        for pressure in [500,800]:
            for k in STRATEGIES:
                y,x,flows=simulate(k,np.full_like(t,pressure),u,pitch);sl=slice(int(.9*FS),int(1.4*FS));z=y[int(.9*SR):int(1.4*SR)]
                row=[pitch,pressure,k,np.max(abs(x)),*np.std(x[:,sl],axis=1),rms(z),np.mean(flows[:,sl].sum(axis=0)),np.std(flows[:,sl].sum(axis=0)),rms(y[int(.15*SR):int(.23*SR)])]
                rows.append(row);outs[k].append(y);print(row,flush=True)
    return {f'isolated_{k}':np.concatenate(v) for k,v in outs.items()},rows

def passage():
    import bandoneon_spatial as sp
    with open(ROOT/'score.csv') as f:ev=[(r['hand'],int(r['midi']),float(r['open_s']),float(r['close_s'])) for r in csv.DictReader(f)]
    t=np.arange(FS*20)/FS;p=480+60*np.sin(2*np.pi*t/2.1)
    for a in sorted(set(a for h,n,a,e in ev if e-a<.11)):
        z=t-a;p+=260*np.exp(-np.where(z<0,-z/.018,z/.04))
    p+=190*np.exp(-((t-16.95)/.19)**2);p*=1-.55*(.5-.5*np.cos(np.pi*np.clip((t-18.7)/.75,0,1)));p=np.clip(p,200,800)
    names=['R']+list(STRATEGIES);N=22*SR;mono={k:np.zeros(N) for k in names};room={k:np.zeros((N,2)) for k in names};rows=[]
    for h,n in sorted(set((h,n) for h,n,a,e in ev)):
        intervals=[(a,e) for hh,nn,a,e in ev if (hh,nn)==(h,n)];lo=max(0,int((min(a for a,e in intervals)-.1)*FS)//2*2);hi=min(len(t),int((max(e for a,e in intervals)+.5)*FS)//2*2)
        u=valve(t[lo:hi],intervals);pitch=440*2**((n-69)/12)
        src=np.array([2+(-.27 if h=='L' else .27),2.76+((n%4)-1.5)*.018,.77+((n%5)-2)*.012]);r=np.linalg.norm(src-sp.HEAD);delay=round(r/343*SR);ir=.5*(sp.kernel(src,0,'free')+sp.kernel(src,0,'dry'));start=lo//2
        for k in (list(STRATEGIES) if h=='L' else ['R']):
            y,x,flows=simulate('control' if k=='R' else k,p[lo:hi],u,pitch,h);mono[k][start+delay:start+delay+len(y)]+=y/r
            for ear in range(2):
                z=fftconvolve(y,ir[:,ear]);end=min(N,start+len(z));room[k][start:end,ear]+=z[:end-start]
            row=[h,n,k,np.max(abs(x)),rms(y)];rows.append(row);print('music',row,flush=True)
    outs={}
    for k in STRATEGIES:outs[f'music_{k}_room']=room['R']+room[k];outs[f'music_{k}_bass']=mono[k]
    outs['music_treble']=mono['R'];return outs,rows

def save(outs,rows,tag,header):
    gain=.85/max(np.max(abs(y)) for y in outs.values())
    for k,y in outs.items():
        assert np.isfinite(y).all();write(ROOT/f'v34_{k}.wav',SR,(gain*y).astype(np.float32));print(k,'gain',gain,'rms',rms(y),'peak',np.max(abs(y))*gain,flush=True)
    if tag=='isolated':
        a=(gain*outs['isolated_control']).astype(np.float32);b0=(gain*outs['isolated_cfd_drag']).astype(np.float32)
        ratio=rms(a.astype(float))/rms(b0.astype(float));y=b0*ratio
        assert np.isfinite(y).all() and np.max(np.abs(y))<1
        write(ROOT/'v34_isolated_cfd_drag_levelmatched.wav',SR,y.astype(np.float32))
    with open(ROOT/f'{tag}_metrics.csv','w') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
    with open(ROOT/f'{tag}_levels.csv','w') as f:
        w=csv.writer(f);w.writerow(['case','raw_rms','raw_peak','gain']);w.writerows([k,rms(y),np.max(abs(y)),gain] for k,y in outs.items())

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['isolated','music','both'],default='both');args=ap.parse_args();print('calibration',calibration(),flush=True)
    if args.mode in ['isolated','both']:
        out,rows=isolated();save(out,rows,'isolated',['hz','pa','strategy','peak_displacement_m','lower_std_m','upper_std_m','sustain_rms','mean_flow_m3_s','ac_flow_m3_s','tap_rms'])
    if args.mode in ['music','both']:
        out,rows=passage();save(out,rows,'music',['hand','midi','strategy','peak_displacement_m','raw_rms'])
