"""v86: distributed leather modes and button gestures. Experimental only."""
import os,sys,argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io.wavfile import write
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'v85'),str(ROOT/'v69')]
os.environ.setdefault('V69_OUT','.')
argv=sys.argv.copy()
from experiment import args_for,cycle_stats,local_frequency,sound
from loading import ga
from valve_kernel import run_valve
from distributed import run_distributed
sys.argv=argv

def modes(s):
    s=np.asarray(s)
    a=np.array([1.875104068711961,4.694091132974174])
    c=(np.cosh(a)+np.cos(a))/(np.sinh(a)+np.sin(a))
    raw=np.cosh(s[...,None]*a)-np.cos(s[...,None]*a)-c*(np.sinh(s[...,None]*a)-np.sin(s[...,None]*a))
    norm=np.cosh(a)-np.cos(a)-c*(np.sinh(a)-np.sin(a))
    return raw/norm


def distributed_args(h,n,thickness=.0003,E=100e6,Q=3,G=2e-6):
    args,extra,_=args_for(h,n,thickness,E,Q)
    fl,fw,_,_,_,fr0,cavity,leak,_=extra
    rho=850.
    ss=(np.arange(32)+.5)/32
    phi=modes(ss)
    shapes=np.broadcast_to(phi,(2,*phi.shape)).copy()
    rest=fr0[:,None]*shapes[:,:,0]
    fine=modes((np.arange(4096)+.5)/4096)
    mass=rho*thickness*fl[:,None]*fw[:,None]*np.mean(fine*fine,axis=0)
    roots=np.array([1.875104068711961,4.694091132974174])
    freq=roots**2/(2*np.pi*fl[:,None]**2)*thickness*np.sqrt(E/(12*rho))
    stiff=mass*(2*np.pi*freq)**2;damp=mass*2*np.pi*freq/Q
    A=(fl*fw)[:,None,None]*np.stack([phi[:16].sum(axis=0),phi[16:].sum(axis=0)])[None,:,:]/32
    cav=np.tile(cavity[:,None]/2,(1,2))
    le=np.tile(leak[:,None]/2,(1,2))
    return args,(fl,fw,mass,stiff,damp,rest,shapes,A,cav,le,G),freq


def gesture(fs,kind):
    t=np.arange(round(2.2*fs))/fs
    ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1))
    # Finger-led: key already open when bellows pressure rises. Others: preloaded bellows.
    pr=800*ramp(.36,.10) if kind=='bellows_attack' else 800*ramp(.02,.04)
    if kind=='partial':
        depth=(.00065*ramp(.16,.06)+.00335*ramp(.82,.10))*(1-ramp(1.86,.015))
    elif kind=='bellows_attack':
        depth=.004*ramp(.12,.012)*(1-ramp(1.86,.015))
    else:
        depth=.004*ramp(.16,.005 if kind=='fast' else .060)*(1-ramp(1.86,.015))
    return t,pr,depth,ga.area_fraction(depth,ga.Keyboard())


def trial(h,n,model,kind,fs=192000,G=2e-6):
    th=.0005 if h=='left' else .0003
    t,pr,depth,u=gesture(fs,kind)
    if model=='v85':
        args,extra,freq=args_for(h,n,th)
        r=run_valve(pr,u,fs,*args,2,*extra)
        lift=r[5]; mode2=np.zeros_like(lift); gmin=lift;gmax=lift;res=0.
        f0=r[7];f1=f0
        length=extra[0]
    else:
        args,extra,freq=distributed_args(h,n,th,G=G)
        r=run_distributed(pr,u,fs,*args,int(model),*extra)
        lift=r[5].sum(axis=1)+.0002;mode2=r[5][:,1];gmin=r[9];gmax=r[10];res=float(np.max(r[11]))
        f0=r[7][:,0];f1=r[7][:,1]
        length=extra[0]
    y=sound(r,fs)
    assert np.isfinite(y).all() and np.max(np.abs(y))<1
    rows=[]
    for phase,a,b in [('early',.20,.32),('pre_transition',.50,.78),('steady',1.40,1.76),('release',1.88,2.00)]:
        sl=slice(round(a*fs),round(b*fs));sy=slice(round(a*48000),round(b*48000))
        audio=y[sy];f0reed=local_frequency(r[1][0,0,sl],fs,440*2**((n-69)/12))
        f1reed=local_frequency(r[1][1,0,sl],fs,2*440*2**((n-69)/12))
        cyc,cv=cycle_stats(audio,48000,f0reed)
        rows.append(dict(hand=h,midi=n,model=model,gesture=kind,fs=fs,cross_G=G,phase=phase,pressure_Pa=float(pr[sl].mean()),depth_mm=float(depth[sl].mean()*1000),rms_dBFS=20*np.log10(max(np.std(audio),1e-30)),reed0_Hz=f0reed,reed1_Hz=f1reed,octave_mismatch_Hz=f1reed-2*f0reed,cycle_cv_pct=cv,cycle_residual_pct=cyc,flap0_lift_mm=float(lift[0,sl].mean()*1e3),flap0_rms_um=float(lift[0,sl].std()*1e6),flap0_B2_rms_um=float(mode2[0,sl].std()*1e6),flap0_pressure_difference_rms_Pa=float(np.std(f0[0,sl]-f1[0,sl])),max_lift_over_length=float(np.max(gmax[:,sl]/length[:,None])),min_gap_um=float(gmin[:,sl].min()*1e6),max_pressure_residual_Pa=res))
    return rows,y.astype(np.float32)


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    rows=[];clips={}
    cases=[('right',66,m,k,192000) for m in ['1','2'] for k in ['fast','slow','partial','bellows_attack']]
    cases += [('right',66,'v85',k,192000) for k in ['fast','slow','partial']]
    cases += [('left',48,m,k,192000) for m,k in [('1','fast'),('2','fast'),('2','slow'),('2','partial')]]
    cases += [('right',66,'2',k,384000) for k in ['fast','partial']]
    for h,n,m,k,fs in cases:
        r,y=trial(h,n,m,k,fs)
        rows+=r
        if fs==192000:clips[(h,n,m,k)]=y
        print(h,n,m,k,fs,flush=True)
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    def listening(name,keys):
        audio=np.concatenate([np.r_[clips[key][:86400],np.zeros(24000,np.float32)] for key in keys])
        write(out/name,48000,audio)
    listening('Fsharp4_button_motion.wav',[('right',66,'2',s) for s in ['fast','slow','partial','bellows_attack']])
    listening('Fsharp4_modes_comparison.wav',[('right',66,m,'fast') for m in ['v85','1','2']])
    listening('bass_C3_button_motion.wav',[('left',48,m,s) for m,s in [('1','fast'),('2','fast'),('2','slow'),('2','partial')]])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args().out)
