"""Fixed-gain isolated-note dynamic benchmark; unchanged C_reference synthesis."""
import argparse,csv,json,os,sys
from pathlib import Path
import numpy as np
from scipy.io.wavfile import write
from scipy.signal import welch
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'v69')); os.environ.setdefault('V69_OUT','.')
_argv=sys.argv.copy()
from loading_experiment import sim,GAIN,ga
sys.argv=_argv
FS=192000; SR=48000; DUR=1.35; GAP=.22
NOTES=[('left',36),('left',48),('left',60),('right',60),('right',72),('right',74),('right',84)]
PRESSURES=[200,500,800]
def note(case):
    hand,midi,p=case; t=np.arange(round(DUR*FS))/FS
    ramp=lambda a,b: .5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1))
    pressure=p*ramp(.02,.04); depth=.004*ramp(.12,.012)*(1-ramp(1.12,.018))
    y,x,dp,power,f=sim(hand,midi,pressure,ga.area_fraction(depth,ga.Keyboard()),FS,'C_reference')
    a=y[round(.72*SR):round(1.08*SR)]; b=x[:,:,round(.72*FS):round(1.08*FS)]
    rms=float(np.std(a)); early=float(np.std(y[round(.25*SR):round(.45*SR)])); hz,ps=welch(a,SR,nperseg=8192); total=max(float(ps.sum()),1e-300)
    nominal=440*2**((midi-69)/12); band=(hz>=nominal*.94)&(hz<=nominal*1.06); octave=(hz>=nominal*1.88)&(hz<=nominal*2.12)
    row=dict(hand=hand,midi=midi,pressure_Pa=p,rms=rms,early_rms=early,peak=float(np.max(abs(y))),fundamental_power_fraction=float(ps[band].sum()/total),octave_power_fraction=float(ps[octave].sum()/total),centroid_Hz=float(hz@ps/total),high_power_fraction=float(ps[hz>=3000].sum()/total),reed0_B1_rms_um=float(np.std(b[0,0])*1e6),reed1_B1_rms_um=float(np.std(b[1,0])*1e6),strip_dp_mean_Pa=float(dp[round(.72*FS):round(1.08*FS)].mean()))
    return row,y

def main(out,workers):
    out.mkdir(parents=True,exist_ok=True); cases=[(h,n,p) for h,n in NOTES for p in PRESSURES]
    note(cases[0]); rows=[]; clips=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row,y in pool.map(note,cases):
            rows.append(row); clips.append(y); print(row['hand'],row['midi'],row['pressure_Pa'],row['rms'],flush=True)
    gain=min(GAIN,.9/max(r['peak'] for r in rows)); gap=np.zeros(round(GAP*SR))
    for i,r in enumerate(rows):
        r['playback_gain']=gain; r['rms_dBFS']=20*np.log10(max(r['rms']*gain,1e-30)); r['start_s']=i*(DUR+GAP)
    with (out/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    write(out/'v81_register_dynamics.wav',SR,(gain*np.concatenate([np.r_[y,gap] for y in clips])).astype(np.float32))
    for p in PRESSURES:
        write(out/f'v81_{p}Pa.wav',SR,(gain*np.concatenate([np.r_[y,gap] for r,y in zip(rows,clips) if r['pressure_Pa']==p])).astype(np.float32))
    (out/'metadata.json').write_text(json.dumps(dict(fs=FS,sr=SR,duration=DUR,gap_s=GAP,common_gain=gain,baseline_gain=GAIN,peak_dBFS=20*np.log10(gain*max(r['peak'] for r in rows))),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();main(a.out,a.workers)
