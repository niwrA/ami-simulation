"""v85 leather outlet model: pressure ramp experiments and diagnostic controls."""
import os,sys,argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import resample_poly,find_peaks
from scipy.io.wavfile import write
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'v69'))
os.environ.setdefault('V69_OUT','.')
argv=sys.argv.copy()
from loading import parameters,run,ga
from loading_experiment import GAIN
sys.argv=argv
from valve_kernel import run_valve

def args_for(h,n,thickness=.0003,E=100e6,Q=3):
    pp,P,m,f=parameters(h,n)
    fl=pp[1]+.001;fw=pp[2]+.001
    density=850.; mass=.236*fl*fw*thickness*density
    # Uniform cantilever first-mode frequency; modal stiffness from mass and frequency.
    freq=1.875104**2/(2*np.pi*fl**2)*thickness*np.sqrt(E/(12*density))
    stiffness=mass*(2*np.pi*freq)**2; damping=mass*2*np.pi*freq/Q
    fr0=np.full(2,.0002); cavity=np.full(2,.25e-6);leak=(fw+2*fl)*10e-6
    args=(pp[1],pp[2],pp[3],P,m,f,pp[9],pp[13],pp[15],pp[8],pp[16],pp[19],pp[6],pp[7],pp[10],pp[11],np.ones(3,dtype=np.int64),5e-6,.5,np.full((2,3),100.),False)
    extra=(fl,fw,mass,stiffness,damping,fr0,cavity,leak,.001)
    return args,extra,freq


def render(h,n,mode,thickness=.0003,E=100e6,Q=3,fs=192000,duration=3.4):
    args,extra,freq=args_for(h,n,thickness,E,Q)
    t=np.arange(round(duration*fs))/fs
    # ramp up and down under held valve; 800 Pa plateau.
    p=np.interp(t,[0,.15,1.35,1.95,3.15,3.4],[0,0,800,800,0,0])
    ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1))
    u=ga.area_fraction(.004*ramp(.10,.012)*(1-ramp(3.2,.018)),ga.Keyboard())
    results=run_valve(p,u,fs,*args,mode,*extra)
    mom,x,qo,dp,power,lh,vh,vdp,vflow,contact=results
    y=resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)+.35*1.2*np.gradient(qo)*fs/(4*np.pi),1,fs//48000)*GAIN
    assert all(np.isfinite(a).all() for a in results) and np.isfinite(y).all()
    return y,results,freq,extra


def diagnostics(y,results,freq,extra,fs,h,n,case):
    mom,x,qo,dp,power,lh,vh,vdp,vflow,contact=results
    rows=[]
    for phase,pres,center in [('up',200,.45),('up',500,.90),('hold',800,1.65),('down',500,2.4),('down',200,2.85)]:
        sl=slice(round((center-.12)*fs),round((center+.12)*fs));sy=slice(round((center-.12)*48000),round((center+.12)*48000))
        a=y[sy]; rms=np.std(a); 
        # Use RMS variation in 10 ms frames; includes ramp-induced variation, not a pure roughness metric.
        blocks=a[:len(a)//480*480].reshape(-1,480); b=np.std(blocks,axis=1)
        row=dict(hand=h,midi=n,case=case,fs=fs,phase=phase,pressure_Pa=pres,rms_dBFS=20*np.log10(max(rms,1e-30)),frame_rms_cv_pct=100*np.std(b)/max(np.mean(b),1e-30),local_dp_mean_Pa=np.mean(dp[sl]))
        for r in range(2):
            row.update({f'B1_{r}_um':np.std(x[r,0,sl])*1e6,f'flap_{r}_mean_mm':np.mean(lh[r,sl])*1e3,f'flap_{r}_rms_mm':np.std(lh[r,sl])*1e3,f'flap_{r}_max_over_length':np.max(lh[r,sl])/extra[0][r],f'flap_{r}_contact_pct':100*np.mean(contact[r,sl]),f'flap_{r}_dp_mean_Pa':np.mean(vdp[r,sl]),f'flap_{r}_dp_rms_Pa':np.std(vdp[r,sl]),f'flap_{r}_power_mW':1e3*np.mean(vdp[r,sl]*.3915*extra[0][r]*extra[1][r]*vh[r,sl]),f'flap_{r}_natural_Hz':freq[r]})
        rows.append(row)
    return rows


def cycle_stats(a,fs,f):
    if not np.isfinite(f) or np.std(a)<1e-8:return np.nan,np.nan
    K=int(np.floor((len(a)-1)*f/fs));phase=np.arange(128)/128
    c=np.interp((np.arange(K)[:,None]+phase[None,:])*fs/f,np.arange(len(a)),a)
    c-=c.mean(axis=1,keepdims=True)
    b=np.sqrt(np.mean(c*c,axis=1))
    return 100*np.sum((c-c.mean(axis=0))**2)/max(np.sum(c*c),1e-30),100*np.std(b)/max(np.mean(b),1e-30)


def local_frequency(a,fs,f):
    N=2**int(np.ceil(np.log2(len(a)*8)))
    z=abs(np.fft.rfft((a-a.mean())*np.hanning(len(a)),N));hz=np.fft.rfftfreq(N,1/fs)
    peaks,_=find_peaks(z)
    peaks=peaks[abs(hz[peaks]-f)<.15*f]
    if len(peaks)==0 or np.std(a)<1e-8:return np.nan
    j=peaks[np.argmax(z[peaks])]
    q=np.log(np.maximum(z[j-1:j+2],1e-30));d=np.clip(.5*(q[0]-q[2])/(q[0]-2*q[1]+q[2]),-.5,.5)
    return (j+d)*fs/N


def sound(r,fs):
    mom,x,qo,*_=r
    return resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)+.35*1.2*np.gradient(qo)*fs/(4*np.pi),1,fs//48000)*GAIN


def main(out):
    out.mkdir(exist_ok=True,parents=True)
    cases=[('bypass',0,.0003,100e6,3),('rigid_1mm',1,.0003,100e6,3),('thin_020',2,.0002,100e6,3),('medium_030',2,.0003,100e6,3),('thick_050',2,.0005,100e6,3)]
    args,extra,_=args_for('right',66)
    p=np.full(10000,500.);u=np.ones(len(p))
    legacy=run(p,u,192000,*args)
    bypass=run_valve(p,u,192000,*args,0,*extra)
    errors=[float(np.max(np.abs(a-b))) for a,b in zip(legacy,bypass[:5])]
    assert max(errors)==0
    rows=[];audio={}
    for h,n,name in [('right',66,'treble_Fsharp4'),('left',48,'bass_C3')]:
        for case,mode,th,E,Q in cases:
            y,r,freq,extra=render(h,n,mode,th,E,Q)
            assert np.max(abs(y))<1
            rows+=diagnostics(y,r,freq,extra,192000,h,n,case)
            audio[(h,n,case)]=y.astype(np.float32)
            print(h,n,case,flush=True)
        write(out/(name+'_leather.wav'),48000,np.concatenate([np.r_[audio[(h,n,c[0])],np.zeros(24000,np.float32)] for c in cases]))
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    analysis=[]
    for (h,n,c),a in audio.items():
        s=a[round(1.47*48000):round(1.83*48000)].astype(float);nom=440*2**((n-69)/12)
        ff=local_frequency(s,48000,nom);rr,cv=cycle_stats(s,48000,ff)
        analysis.append(dict(hand=h,midi=n,case=c,fs=192000,frequency_Hz=ff,cycle_residual_pct=rr,cycle_rms_cv_pct=cv))
    pd.DataFrame(analysis).to_csv(out/'cycle_diagnostics.csv',index=False)
    refine=[]
    for case,mode,th,E,Q in [cases[1],cases[3]]:
        for fs in [192000,384000]:
            y,r,freq,extra=render('right',66,mode,th,E,Q,fs)
            assert np.max(abs(y))<1
            sl=slice(round(1.47*fs),round(1.83*fs));sy=slice(round(1.47*48000),round(1.83*48000))
            f0=local_frequency(r[1][0,0,sl],fs,370);f1=local_frequency(r[1][1,0,sl],fs,740)
            res,cv=cycle_stats(y[sy],48000,f0)
            refine.append(dict(case=case,fs=fs,fundamental_Hz=f0,octave_Hz=f1,octave_mismatch_Hz=f1-2*f0,cycle_residual_pct=res,cycle_rms_cv_pct=cv,plateau_dBFS=20*np.log10(np.std(y[sy])),flap_mean_mm=1e3*np.mean(r[5][0,sl]),flap_rms_mm=1e3*np.std(r[5][0,sl])))
    pd.DataFrame(refine).to_csv(out/'refinement.csv',index=False)
    args,extra,freq=args_for('right',66)
    fs=192000;t=np.arange(round(3.4*fs))/fs
    pr=np.interp(t,[0,.15,1.35,1.95,3.15,3.4],[0,0,800,800,0,0])
    ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1))
    u=ga.area_fraction(.004*ramp(.10,.012)*(1-ramp(3.2,.018)),ga.Keyboard())
    sl=slice(round(1.47*fs),round(1.83*fs));sy=slice(round(1.47*48000),round(1.83*48000))
    flex=run_valve(pr,u,fs,*args,2,*extra)
    ml=flex[5][:,sl].mean(axis=1)
    fixed=run_valve(pr,u,fs,*args,1,*extra[:-1],ml)
    matched=[]
    for label,r in [('flexible',flex),('rigid_matched',fixed)]:
        y=sound(r,fs);f0=local_frequency(r[1][0,0,sl],fs,370);f1=local_frequency(r[1][1,0,sl],fs,740)
        res,cv=cycle_stats(y[sy],48000,f0)
        matched.append(dict(case=label,fs=fs,lift0_mm=r[5][0,sl].mean()*1000,lift1_mm=r[5][1,sl].mean()*1000,plateau_dBFS=20*np.log10(y[sy].std()),fundamental_Hz=f0,octave_mismatch_Hz=f1-2*f0,cycle_rms_cv_pct=cv))
    pd.DataFrame(matched).to_csv(out/'matched_opening.csv',index=False)
    fl,fw,mass,stiff,damp,rest,*_=extra
    l,v,dp,contact=flex[5],flex[6],flex[7],flex[9]
    A=.3915*fl*fw
    lold=np.column_stack([rest,l[:,:-1]])
    vold=np.column_stack([np.zeros(2),v[:,:-1]])
    dl=l-lold;dv=v-vold
    energy=.5*mass[:,None]*(v*v-vold*vold)+.5*stiff[:,None]*((l-rest[:,None])**2-(lold-rest[:,None])**2)
    work=dp*A[:,None]*v/fs
    loss=damp[:,None]*v*v/fs+.5*mass[:,None]*dv*dv+.5*stiff[:,None]*dl*dl
    err=energy-work+loss
    verification=dict(bypass_max_errors=errors,unconstrained_max_step_energy_residual_J=float(np.max(abs(err[contact==0]))),seat_contact_steps=int(contact.sum()),max_work_per_step_J=float(np.max(abs(work))))
    (out/'verification.json').write_text(__import__('json').dumps(verification,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    main(p.parse_args().out)
