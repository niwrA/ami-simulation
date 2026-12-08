"""v88: reciprocal outlet-jet momentum sensitivity, SI units."""
import os,sys,argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io.wavfile import write
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'v87'),str(ROOT/'v86'),str(ROOT/'v85'),str(ROOT/'v69')]
os.environ.setdefault('V69_OUT','.')
argv=sys.argv.copy()
from button_experiment import distributed_args
from experiment import sound,local_frequency,cycle_stats
from loading import ga
from jet import run_jet
sys.argv=argv

def pressure_trial(hand,n,fraction,fs=192000,thickness=None):
    th=thickness if thickness is not None else (.0005 if hand=='left' else .0003)
    args,ext,freq=distributed_args(hand,n,th)
    t=np.arange(round(2.85*fs))/fs
    # Plateaux allow energy averages away from transitions.
    pr=np.interp(t,[0,.04,.12,.58,.68,1.14,1.24,1.84,1.94,2.4,2.5,2.8,2.85],[0,0,200,200,500,500,800,800,500,500,200,200,0])
    ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1))
    depth=.004*ramp(.09,.008)*(1-ramp(2.75,.015))
    r=run_jet(pr,ga.area_fraction(depth,ga.Keyboard()),fs,*args,2,*ext,True,np.full(2,.0002),fraction)
    assert all(np.isfinite(v).all() for v in r)
    assert r[15].min()>=-1.1e-12
    y=sound(r,fs);assert np.max(abs(y))<1
    rows=[]
    f_nom=440*2**((n-69)/12)
    for label,pressure,a,b in [('up200',200,.36,.55),('up500',500,.91,1.12),('hold800',800,1.54,1.81),('down500',500,2.16,2.38),('down200',200,2.58,2.73)]:
        sl=slice(round(a*fs),round(b*fs));sy=slice(round(a*48000),round(b*48000))
        f0=local_frequency(r[1][0,0,sl],fs,f_nom)
        f1=local_frequency(r[1][1,0,sl],fs,2*f_nom)
        cv=cycle_stats(y[sy],48000,f0)[1]
        qf=r[5][:,:,sl];vf=r[6][:,:,sl]
        pj=r[16][:,:,sl].mean(axis=-1)*fs
        pp=r[17][:,:,sl].mean(axis=-1)*fs
        loss=ext[4]*(vf**2).mean(axis=-1)
        row=dict(hand=hand,midi=n,jet_fraction=fraction,fs=fs,stage=label,pressure_Pa=pressure,rms_dBFS=20*np.log10(max(np.std(y[sy]),1e-30)),cycle_cv_pct=cv,reed0_Hz=f0,reed1_Hz=f1,octave_mismatch_Hz=f1-2*f0,max_lift_over_length=np.max(r[10][:,sl]/ext[0][:,None]),contact_pct=100*np.mean(r[12][:,sl]>0))
        for voice in range(2):
            for mode in range(2):
                prefix=f'v{voice}_B{mode+1}'
                row[prefix+'_rms_um']=np.std(qf[voice,mode])*1e6
                row[prefix+'_jet_uW']=pj[voice,mode]*1e6
                row[prefix+'_pressure_uW']=pp[voice,mode]*1e6
                row[prefix+'_loss_uW']=loss[voice,mode]*1e6
        rows.append(row)
    verify=dict(hand=hand,midi=n,fraction=fraction,fs=fs,peak=float(abs(y).max()),pressure_residual_Pa=float(r[11].max()),mechanical_residual_J=float(np.max(abs(r[14]))),jet_reciprocity_residual_J=float(np.max(abs(r[18]))),min_gap_m=float(r[15].min()),max_contact_work_J=float(r[13].max()),max_lift_over_length=float(np.max(r[10]/ext[0][:,None])))
    return rows,verify,y.astype(np.float32)


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    rows=[];verifies=[];clips={}
    cases=[(h,n,k,192000) for h,n in [('left',48),('right',67),('right',84)] for k in [0.,1.]]
    cases += [('right',67,.5,192000),('right',67,1.,384000),('right',84,0.,384000),('right',84,1.,384000)]
    for h,n,k,fs in cases:
        r,v,y=pressure_trial(h,n,k,fs)
        rows+=r;verifies.append(v)
        if fs==192000:clips[h,n,k]=y
        print(h,n,k,fs,flush=True)
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    (out/'verification.json').write_text(json.dumps(verifies,indent=2,allow_nan=False)+'\n')
    for h,n,label in [('left',48,'bass_C3'),('right',67,'middle_G4'),('right',84,'high_C6')]:
        order=[0.,.5,1.] if n==67 else [0.,1.]
        audio=np.concatenate([np.r_[clips[h,n,k],np.zeros(24000,np.float32)] for k in order])
        write(out/(label+'_pressure.wav'),48000,audio)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args().out)
