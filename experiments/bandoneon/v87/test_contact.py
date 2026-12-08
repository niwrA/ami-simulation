"""Contact and key/bellows accent experiments. SI, fixed v69 gain."""
import os,sys,argparse,json,csv
from pathlib import Path
import numpy as np
from scipy.io.wavfile import write
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'v86'),str(ROOT/'v85'),str(ROOT/'v69')]
os.environ.setdefault('V69_OUT','.')
argv=sys.argv.copy()
from button_experiment import distributed_args
from experiment import sound,local_frequency,cycle_stats
from loading import ga
from contact import run_contact
sys.argv=argv

def trial(hand,n,gesture,seat,fs):
    th=.0005 if hand=='left' else .0003
    args,ext,freq=distributed_args(hand,n,th)
    t=np.arange(round(1.8*fs))/fs
    ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1))
    if gesture=='accents':
        p=350*ramp(.02,.04)+450*(ramp(.42,.015)-ramp(.57,.03)+ramp(.86,.01)-ramp(1.01,.04))
        depth=.004*ramp(.12,.008)*(1-ramp(1.28,.01))
    else:
        p=800*ramp(.02,.04)
        depth=.004*ramp(.12,.005)*(1-ramp(.56,.008)+ramp(.69,.005)-ramp(1.28,.008))
    r=run_contact(p,ga.area_fraction(depth,ga.Keyboard()),fs,*args,2,*ext,seat,np.full(2,.0002))
    y=sound(r,fs);assert np.isfinite(y).all() and np.max(np.abs(y))<1
    assert all(np.isfinite(a).all() for a in r)
    if seat:assert r[-1].min()>=-1.1e-12
    if seat:assert r[-3].max()<1e-13
    mask=r[-4]>0; trans=np.count_nonzero(mask[:,1:] & ~mask[:,:-1],axis=1)
    rows=[]
    windows=[('sustain',.30,.40),('accent1',.47,.55),('release1',.57,.69),('accent2',.90,1.00),('final_release',1.30,1.65)]
    for name,a,b in windows:
        sl=slice(round(a*fs),round(b*fs));sy=slice(round(a*48000),round(b*48000))
        s=y[sy];f0=local_frequency(r[1][0,0,sl],fs,440*2**((n-69)/12));cv=cycle_stats(s,48000,f0)[1]
        rows.append(dict(hand=hand,midi=n,gesture=gesture,seat=seat,fs=fs,window=name,rms_dBFS=float(20*np.log10(max(np.std(s),1e-30))),cycle_cv_pct=float(cv),contact_pct=float(100*np.mean(mask[:,sl])),min_gap_um=float(r[9][:,sl].min()*1e6),flap0_B2_rms_um=float(r[5][0,1,sl].std()*1e6)))
    result=dict(hand=hand,midi=n,gesture=gesture,seat=seat,fs=fs,min_normalized_gap_um=float(r[-1].min()*1e6),max_pressure_residual_Pa=float(np.max(r[11])),max_mech_balance_J=float(np.max(np.abs(r[-2]))),max_contact_work_J=float(r[-3].max()),contact_work_J=float(r[-3].sum()),contact_entries=trans.tolist(),max_lift_over_length=float(np.max(r[10]/ext[0][:,None])))
    return rows,result,y.astype(np.float32)

def main(out):
    out.mkdir(exist_ok=True,parents=True);rows=[];results=[];clips={}
    cases=[(h,n,g,c,192000) for h,n in [('right',66),('left',48)] for g in ['repeated','accents'] for c in [False,True]]+ [('right',66,'repeated',True,384000)]
    for h,n,g,c,fs in cases:
        a,b,y=trial(h,n,g,c,fs);rows+=a;results.append(b);clips[h,g,c,fs]=y
        print(b,flush=True)
        (out/'verification.json').write_text(json.dumps(results,indent=2)+'\n')
        with (out/'metrics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for h in ['right','left']:
        write(out/(h+'_contact.wav'),48000,np.concatenate([np.r_[clips[h,g,True,192000],np.zeros(24000,np.float32)] for g in ['repeated','accents']]))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out)
