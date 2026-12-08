"""Approximate pitch-band attack timing on a mixed musical phrase; not isolated note onset."""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
from scipy.io.wavfile import read
from scipy.signal import butter,sosfilt
def analyze(events_path,audio_dir,out):
    events=pd.read_csv(events_path)
    out.mkdir(parents=True,exist_ok=True)
    fs=48000
    aud={name:read(audio_dir/f'oblivion_{name}.wav')[1].astype(float) for name in ['legacy','flexible','prescribed']}
    onset_rows=[]
    for idx,e in events.iterrows():
        duration=e.end-e.start
        f=440*2**((e.midi-69)/12)
        start=e.start-e.advance_ms/1000
        lo=max(0,round((start-.025)*fs));hi=round((e.end-.02)*fs)
        t=np.arange(lo,hi)/fs
        sos=butter(2,25,fs=fs,output='sos')
        for name,y in aud.items():
            a=y[lo:hi]
            # Complex demodulation with causal lowpass, common delay for all cases.
            env=np.sqrt(sum(abs(sosfilt(sos,a*np.exp(-2j*np.pi*f*k*t)))**2 for k in [1,2]))
            valid=(t>=start)&(t<e.end-.02)
            ref=np.quantile(env[valid],.90)
            above=np.where(valid&(env>=.5*ref))[0]
            if len(above) and ref>1e-5:
                onset_rows.append(dict(event=idx,midi=int(e.midi),duration_s=duration,case=name,half_level_ms=(t[above[0]]-start)*1000,reference_amp=ref,early_rms=float(np.sqrt(np.mean(a[(t>=start)&(t<start+.08)]**2)))))
    d=pd.DataFrame(onset_rows)
    d.to_csv(out/'oblivion_attack.csv',index=False)
    w=d.pivot(index=['event','midi','duration_s'],columns='case',values='half_level_ms').reset_index()
    w['flex_delta_ms']=w.flexible-w.legacy;w['prescribed_delta_ms']=w.prescribed-w.legacy
    return w
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--events',type=Path,required=True);p.add_argument('--audio-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    print(analyze(a.events,a.audio_dir,a.out).to_string(index=False))
