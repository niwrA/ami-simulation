"""v91: externally prescribed leather motion acoustic sensitivity, not autonomous flutter."""
import os,sys,argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.signal import welch
from scipy.io.wavfile import write
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/v) for v in ['v87','v86','v85','v69']]
os.environ.setdefault('V69_OUT','.')
argv=sys.argv.copy()
from button_experiment import distributed_args
from experiment import sound,local_frequency,cycle_stats
from contact import run_contact
from loading import ga
from prescribed import run_prescribed
sys.argv=argv

def fit_motion(key):
 g=tr[(tr.key==key)&(tr.initial_um==50)].copy()
 g=g[g.t_s>=g.t_s.max()-.5]
 t=g.t_s.to_numpy(); y=g[['B1_um','B2_um']].to_numpy()*1e-6
 ff={'left:48':45.12,'right:67':87.94,'right:84':115.66}[key]
 def design(f,t):
  return np.column_stack([np.ones(len(t))]+[fcn(2*np.pi*f*k*t) for k in range(1,5) for fcn in (np.cos,np.sin)])
 def loss(f):
  D=design(f,t);co=np.linalg.lstsq(D,y,rcond=None)[0];return np.sum((D@co-y)**2)
 opt=minimize_scalar(loss,bounds=(ff-4,ff+4),method='bounded')
 D=design(opt.x,t);co=np.linalg.lstsq(D,y,rcond=None)[0]
 return opt.x,co,float(np.sqrt(np.mean((D@co-y)**2))),design

def trial(key,pressure,fs=192000,scale=1.):
 h,n=key.split(':');n=int(n);voice=1 if key!='right:84' else 0
 th=.0005 if h=='left' else .0003
 args,ext,freq=distributed_args(h,n,th)
 t=np.arange(round(1.7*fs))/fs
 ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1))
 pr=pressure*ramp(.02,.04);u=ga.area_fraction(.004*ramp(.10,.012),ga.Keyboard())
 rest=np.full(2,.0002)
 ref=run_contact(pr,u,fs,*args,2,*ext,True,rest)
 baseline=ref[5].copy()
 f,co,e,design=fit_motion(key)
 motion=(design(f,t)@np.vstack([np.zeros((1,2)),co[1:]])).T*ramp(.60,.12)*scale
 target=baseline.copy();target[voice]+=motion
 # Replayed reference; compare to the unmodified solver before applying external motion.
 ctl=run_prescribed(pr,u,fs,*args,2,*ext,False,rest,baseline)
 err=max(np.max(abs(ref[i]-ctl[i])) for i in [0,1,2])
 forced=run_prescribed(pr,u,fs,*args,2,*ext,False,rest,target)
 # The same geometry validity as v90, contact not modeled in prescribed case.
 assert np.isfinite(forced[0]).all()
 a=sound(ctl,fs);b=sound(forced,fs)
 sl=slice(round(1.05*fs),round(1.65*fs));sy=slice(round(1.05*48000),round(1.65*48000))
 rows=[]
 for label,r,y in [('control',ctl,a),('prescribed',forced,b)]:
  yy=y[sy];nom=440*2**((n-69)/12)
  f0=local_frequency(r[1][0,0,sl],fs,nom);f1=local_frequency(r[1][1,0,sl],fs,2*nom)
  res,cv=cycle_stats(yy,48000,f0)
  hz,ps=welch(yy,48000,nperseg=8192)
  # Sideband energy in nonoverlapping narrow bands around f0 +/- fitted flap frequency;
  # use exact FFT of 600 ms to avoid coarse Welch resolution.
  zz=np.abs(np.fft.rfft(yy*np.hanning(len(yy))))**2;hh=np.fft.rfftfreq(len(yy),1/48000)
  fund=zz[abs(hh-f0)<5].sum() if np.isfinite(f0) else np.nan
  side=sum(zz[abs(hh-(f0+sign*f))<5].sum() for sign in [-1,1]) if np.isfinite(f0) else np.nan
  row=dict(key=key,pressure_Pa=pressure,fs=fs,case=label,flap_voice=voice,imposed_frequency_Hz=f,imposed_B1_peak_um=float(np.max(abs(motion[0,sl]))*1e6) if label=='prescribed' else 0.,fit_rms_um=e*1e6,rms_dBFS=20*np.log10(max(np.std(yy),1e-30)),reed0_Hz=f0,reed1_Hz=f1,cycle_cv_pct=cv,cycle_residual_pct=res,sideband_to_fund_dB=10*np.log10(max(side,1e-30)/max(fund,1e-30)),min_normalized_gap_um=float(r[15].min()*1e6),max_gap_over_L=float(np.max(r[10]/ext[0][:,None])),external_work_uW=float(np.mean(r[14][voice,sl])*fs*1e6),max_pressure_residual_Pa=float(r[11].max()),replay_max_abs_source_difference=float(err))
  rows.append(row)
 return rows,a.astype(np.float32),b.astype(np.float32)

def main(out):
    global tr
    out.mkdir(parents=True,exist_ok=True)
    tr=pd.read_csv(Path(__file__).parent/'nonlinear_traces.csv')
    rows=[];clips={}
    cases=[('right:67',500,192000),('left:48',200,192000),('left:48',500,192000),('left:48',800,192000),('right:67',200,192000),('right:67',800,192000),('right:84',500,192000),('right:84',800,192000),('right:84',800,384000),('left:48',500,384000)]
    for key,p,fs in cases:
        r,a,b=trial(key,p,fs)
        rows+=r
        if fs==192000:clips[key,p]=(a,b)
        print(key,p,fs,flush=True)
    pd.DataFrame(rows).to_csv(out/'acoustic_metrics.csv',index=False)
    for key,label,pressures in [('left:48','bass_C3',[200,500,800]),('right:67','middle_G4',[200,500,800]),('right:84','high_C6',[500,800])]:
        clips_out=[]
        for pressure in pressures:
            a,b=clips[key,pressure]
            clips_out.extend([a,np.zeros(12000,np.float32),b,np.zeros(24000,np.float32)])
        write(out/(label+'_AB.wav'),48000,np.concatenate(clips_out))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args().out)
