"""v84: compare harmonic amplitudes, cycle periodicity and octave detuning.
No calibrated psychoacoustic roughness estimate. Uses unmodified v69 C_reference
except deliberate diagnostic changes to the octave B1 natural frequency.
"""
import os,sys,argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io.wavfile import read,write
from scipy.signal import resample_poly
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'v69'))
os.environ.setdefault('V69_OUT','.')
_argv=sys.argv.copy()
from loading_experiment import sim,GAIN,ga
from loading import parameters,run
sys.argv=_argv
FS=192000
SR=48000

def synth(h,n,p):
    t=np.arange(round(2.4*FS))/FS
    ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1))
    pressure=p*ramp(.02,.04); depth=.004*ramp(.12,.012)*(1-ramp(2.15,.018))
    y,x,dp,power,f=sim(h,n,pressure,ga.area_fraction(depth,ga.Keyboard()),FS,'C_reference')
    assert np.isfinite(y).all() and np.max(np.abs(y*GAIN))<1
    return (y*GAIN).astype(np.float32),x,f


def peak_features(x,fs,nominal):
    z=abs(np.fft.rfft(x*np.hanning(len(x)),2**18)); hz=np.fft.rfftfreq(2**18,1/fs)
    ids=np.flatnonzero((hz>70)&(hz<1000)); j=ids[np.argmax(z[ids])]
    q=np.log(np.maximum(z[j-1:j+2],1e-30)); d=.5*(q[0]-q[2])/(q[0]-2*q[1]+q[2]); f=(j+d)*fs/2**18
    levels=[]
    for h in range(1,9):
        ids=np.flatnonzero(abs(hz-h*f)<max(5,.005*h*f))
        levels.append(20*np.log10(max(z[ids].max(),1e-30)/z[j]))
    return f,levels


def mech_freq(x,fs,f):
    if np.std(x)<1e-7:return np.nan
    N=2**int(np.ceil(np.log2(len(x)*4)))
    z=abs(np.fft.rfft((x-x.mean())*np.hanning(len(x)),N)); hz=np.fft.rfftfreq(N,1/fs)
    ids=np.flatnonzero(abs(hz-f)<.05*f); j=ids[np.argmax(z[ids])]
    q=np.log(np.maximum(z[j-1:j+2],1e-30)); d=.5*(q[0]-q[2])/(q[0]-2*q[1]+q[2]); return (j+d)*fs/N


def anchored_features(s,fs,f):
    N=2**18; z=abs(np.fft.rfft(s*np.hanning(len(s)),N)); hz=np.fft.rfftfreq(N,1/fs)
    a=np.array([z[abs(hz-k*f)<max(5,.005*k*f)].max() for k in range(1,9)])
    return 20*np.log10(np.maximum(a,1e-30)/max(a[0],1e-30))


def periodic_diagnostics(s,fs,f):
    # Cycle-aligned averaging; one-cycle waveform is a purely periodic template.
    # Fixed estimated fundamental; residual includes drift, other modes and noise.
    K=int(np.floor((len(s)-1)*f/fs)); phase=np.arange(128)/128
    cycles=np.interp((np.arange(K)[:,None]+phase[None,:])*fs/f,np.arange(len(s)),s)
    cycles-=cycles.mean(axis=1,keepdims=True)
    template=cycles.mean(axis=0); residual=cycles-template
    amp=np.sqrt(np.mean(cycles**2,axis=1)); cv=np.std(amp)/max(np.mean(amp),1e-30)
    return 100*np.sum(residual**2)/max(np.sum(cycles**2),1e-300),100*cv


def detuned(cents,pressure=500):
    pp,P,m,f=parameters('right',66)
    f=f.copy();f[1,0]*=2**(cents/1200)
    t=np.arange(round(2.4*FS))/FS
    ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1))
    p=pressure*ramp(.02,.04); depth=.004*ramp(.12,.012)*(1-ramp(2.15,.018))
    u=ga.area_fraction(depth,ga.Keyboard())
    mq=np.full((2,3),100.)
    mom,x,qo,dp,power=run(p,u,FS,pp[1],pp[2],pp[3],P,m,f,pp[9],pp[13],pp[15],pp[8],pp[16],pp[19],pp[6],pp[7],pp[10],pp[11],np.ones(3,dtype=np.int64),5e-6,.5,mq,False)
    a=resample_poly(np.gradient(mom.sum(axis=0))*FS/(4*np.pi*343)+.35*1.2*np.gradient(qo)*FS/(4*np.pi),1,4)*GAIN
    assert np.isfinite(a).all() and abs(a).max()<1
    s=a[round(1.0*SR):round(2.1*SR)]; b=x[:,:,round(1.0*FS):round(2.1*FS)]
    f0=mech_freq(b[0,0],FS,370);f1=mech_freq(b[1,0],FS,740)
    res,cv=periodic_diagnostics(s,SR,f0)
    # harmonic two cycle demodulation with reference fundamental
    K=int(np.floor((len(s)-1)*f0/SR)); phase=np.arange(128)/128
    cyc=np.interp((np.arange(K)[:,None]+phase[None,:])*SR/f0,np.arange(len(s)),s)
    h2=abs(cyc@np.exp(-4j*np.pi*phase))*2/128
    r=dict(offset_cents=cents,pressure_Pa=pressure,reed0_Hz=f0,reed1_Hz=f1,octave_mismatch_Hz=f1-2*f0,natural_octave_mismatch_Hz=f[1,0]-2*f[0,0],cycle_residual_pct=res,cycle_rms_cv_pct=cv,h2_amplitude_cv_pct=100*np.std(h2)/max(np.mean(h2),1e-30),rms_dBFS=20*np.log10(np.std(s)))
    return r,a.astype(np.float32)


def main(out,keyboard=None):
    out.mkdir(parents=True,exist_ok=True)
    rows=[]; clips=[]
    for hand in ('left','right'):
        for pressure in (200,500,800):
            a,b,fr=synth(hand,66,pressure)
            s=a[round(1.3*SR):round(1.9*SR)]
            ff,hh=peak_features(s,SR,370)
            bb=b[:,:,round(.8*FS):round(2.1*FS)]
            f0=mech_freq(bb[0,0],FS,370); f1=mech_freq(bb[1,0],FS,740)
            row=dict(hand=hand,pressure_Pa=pressure,dominant_peak_hz=ff,rms_dBFS=20*np.log10(max(np.std(s),1e-30)),reed0_hz=f0,reed1_hz=f1,octave_mismatch_hz=f1-2*f0,**{f'h{i+1}_relative_db':v for i,v in enumerate(hh)})
            for i,v in enumerate(anchored_features(s,SR,f0)):
                row[f'fund_h{i+1}_db']=float(v)
            row['cycle_residual_pct'],row['cycle_rms_cv_pct']=periodic_diagnostics(s,SR,f0)
            rows.append(row);clips.append(np.r_[a,np.zeros(SR//3,dtype=np.float32)])
    pd.DataFrame(rows).to_csv(out/'fsharp4_comparison.csv',index=False)
    write(out/'fsharp4_pressure_test.wav',SR,np.concatenate(clips).astype(np.float32))
    drows=[];dclips=[]
    for cents in [0,-5,5,-15,15,-30,30]:
        r,a=detuned(cents)
        drows.append(r);dclips.append(np.r_[a,np.zeros(SR//3,dtype=np.float32)])
    pd.DataFrame(drows).to_csv(out/'octave_detuning.csv',index=False)
    write(out/'octave_detuning_test.wav',SR,np.concatenate(dclips).astype(np.float32))
    if keyboard is not None:
        audit_keyboard(keyboard,out)

def audit_keyboard(keyboard,out):
    timeline=pd.read_csv(keyboard/'note_timeline.csv')
    arows=[];seen=set()
    for file,g in timeline[timeline['style'].eq('legato_fast')].groupby('file'):
        hand,direction,pressure_text=file[:-4].split('_');pressure=int(pressure_text[:-2])
        sr,a=read(keyboard/file)
        for r in g.itertuples():
            key=(hand,r.midi,pressure)
            if key in seen:continue
            seen.add(key)
            nominal=440*2**((r.midi-69)/12)
            s=a[round((r.start_s+.22)*sr):round((r.start_s+.52)*sr)].astype(float)
            rms=20*np.log10(max(np.std(s),1e-30))
            f0=mech_freq(s,sr,nominal)
            if rms<-80 or not np.isfinite(f0):res=cv=np.nan
            else:res,cv=periodic_diagnostics(s,sr,f0)
            arows.append(dict(hand=hand,midi=r.midi,pressure_Pa=pressure,source_file=file,start_s=r.start_s+.22,rms_dBFS=rms,fundamental_estimate_Hz=f0,cycle_residual_pct=res,cycle_rms_cv_pct=cv))
    pd.DataFrame(arows).sort_values(['hand','pressure_Pa','midi']).to_csv(out/'keyboard_cycle_audit.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--keyboard',type=Path,help='Optional v83 grouped WAVs and note_timeline.csv')
    a=p.parse_args()
    main(a.out,a.keyboard)
