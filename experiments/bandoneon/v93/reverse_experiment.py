"""v93: reverse-direction check-valve sensitivity, fixed gain."""
import os,sys,argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io.wavfile import write
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/v) for v in ['v87','v86','v85','v69']]
os.environ.setdefault('V69_OUT','.')
argv=sys.argv.copy()
from button_experiment import distributed_args
from experiment import sound,local_frequency,cycle_stats
from loading import ga
from reverse import run_reverse
sys.argv=argv

def reverse_trial(hand,n,pres,gap_um,mode,fs=192000,rest_um=200):
    args,ext,freq=distributed_args(hand,n,.0005 if hand=='left' else .0003)
    t=np.arange(round(1.35*fs))/fs
    ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1))
    pr=pres*ramp(.005,.04);depth=.004*ramp(.10,.008)*(1-ramp(1.12,.012))
    u=ga.area_fraction(depth,ga.Keyboard());rest=np.full(2,.0002)
    # rigid control is seated, not a held open 200 um flap.
    rr=np.full(2,rest_um*1e-6 if mode=='dynamic' else 0.)
    r=run_reverse(pr,u,fs,*args,2,*ext,True,rest,mode!='off',int(mode=='dynamic'),rr,gap_um*1e-6,.125e-6)
    y=sound(r,fs);assert np.isfinite(y).all() and abs(y).max()<1
    sl=slice(round(.72*fs),round(1.08*fs));sy=slice(round(.72*48000),round(1.08*48000))
    s=y[sy];f0=local_frequency(r[1][0,0,sl],fs,440*2**((n-69)/12));f1=local_frequency(r[1][1,0,sl],fs,2*440*2**((n-69)/12))
    cyc,cv=cycle_stats(s,48000,f0)
    z=abs(np.fft.rfft((s-s.mean())*np.hanning(len(s))))**2;hz=np.fft.rfftfreq(len(s),1/48000)
    k=np.round(hz/f0) if np.isfinite(f0) else np.zeros(len(hz));harm=(k>=1)&(abs(hz-k*f0)<=12)
    nonharm=100*z[(hz>=20)&~harm].sum()/max(z[hz>=20].sum(),1e-30) if np.isfinite(f0) and np.std(s)>1e-6 else np.nan
    rev=r[16];flow=r[2][sl];reverse_flow=rev[:,4,sl].sum(axis=0)
    row=dict(hand=hand,midi=n,pressure_Pa=pres,gap_um=gap_um,mode=mode,fs=fs,
             rms_dBFS=20*np.log10(max(s.std(),1e-30)),fundamental_Hz=f0,octave_mismatch_Hz=f1-2*f0,
             cycle_cv_pct=cv,cycle_residual_pct=cyc,nonharmonic_pct=nonharm,
             flow_mean_L_s=flow.mean()*1000,reverse_flow_mean_L_s=reverse_flow.mean()*1000,
             reverse_flow_pct=100*reverse_flow.mean()/max(flow.mean(),1e-30),
             reverse_flow_rms_L_s=reverse_flow.std()*1000,
             reverse_lift_rms_um=np.sqrt(np.mean(np.var(rev[:,0,sl],axis=-1)))*1e6,
             reverse_contact_pct=100*np.mean(rev[:,5,sl]),
             reverse_pressure_min_Pa=np.min(rev[:,2,sl]),reverse_pressure_max_Pa=np.max(rev[:,2,sl]),
             max_active_lift_ratio=np.max(r[10]/ext[0][:,None]),
             reverse_balance_J=np.max(abs(r[17])),active_pressure_residual_Pa=np.max(r[11]))
    return row,y.astype(np.float32)

def main(out):
    out.mkdir(parents=True,exist_ok=True)
    cases=[(h,n,p,5,m,192000) for h,n in [('left',48),('right',67),('right',84)] for p in [200,500,800] for m in ['off','dynamic']]
    cases += [('left',48,800,1,'dynamic',192000),('left',48,800,20,'dynamic',192000),('right',67,800,1,'dynamic',192000),('right',67,800,20,'dynamic',192000),('left',48,800,5,'rigid',192000),('right',67,800,5,'rigid',192000),('right',67,800,5,'dynamic',384000),('left',48,200,5,'dynamic',384000)]
    rows=[];clips={}
    for h,n,p,g,m,fs in cases:
        r,y=reverse_trial(h,n,p,g,m,fs);rows.append(r)
        if fs==192000:clips[h,n,p,g,m]=y
        print(h,n,p,g,m,fs,flush=True)
    pd.DataFrame(rows).to_csv(out/'reverse_metrics.csv',index=False)
    for h,n,label in [('left',48,'bass_C3'),('right',67,'middle_G4'),('right',84,'high_C6')]:
        parts=[]
        for p in [200,500,800]:
            for m in ['off','dynamic']:
                parts.extend([clips[h,n,p,5,m],np.zeros(12000,np.float32)])
            parts.append(np.zeros(24000,np.float32))
        write(out/(label+'_reverse_AB.wav'),48000,np.concatenate(parts))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out)
