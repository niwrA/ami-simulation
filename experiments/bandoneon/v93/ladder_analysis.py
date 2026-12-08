"""Isolated v92 ladder articulation audit; causal RMS, relative sustain reference."""
import argparse,zipfile
from pathlib import Path
import numpy as np,pandas as pd
from scipy.io.wavfile import read
from scipy.signal import lfilter
def analyze(archive,out):
    out.mkdir(parents=True,exist_ok=True)
    ladder_rows=[]
    with zipfile.ZipFile(archive) as z:
        for hand,low in [('left',48),('right',72)]:
            for pres in [200,800]:
                fn=f'{hand}_{pres}_ladder_AB.wav';z.extract(fn,out)
                sr,y=read(out/fn);assert sr==48000
                clipN=round(.74*sr);stride=round(.84*sr);passN=13*stride+sr
                for j,label in enumerate(['legacy','flexible']):
                    for i,n in enumerate(range(low,low+13)):
                        a=y[j*passN+i*stride:j*passN+i*stride+clipN].astype(float)
                        env=np.sqrt(np.maximum(lfilter(np.ones(240)/240,[1],a*a),0.))
                        steady=np.sqrt(np.mean(a[round(.35*sr):round(.55*sr)]**2))
                        if steady<1e-4:continue
                        idx=np.flatnonzero(env[:round(.58*sr)]>=.5*steady)
                        if not len(idx):continue
                        # Integrated release energy divided by an equivalent 60 ms of sustain.
                        tail=a[round(.60*sr):round(.66*sr)]
                        release_db=10*np.log10(max(np.mean(tail*tail),1e-30)/steady**2)
                        ladder_rows.append(dict(hand=hand,midi=n,pressure_Pa=pres,case=label,half_level_ms=1000*idx[0]/sr,release_relative_dB=release_db,sustain_dBFS=20*np.log10(steady)))
    ld=pd.DataFrame(ladder_rows);ld.to_csv(out/'ladder_articulation.csv',index=False)
    return ld
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    print(analyze(a.archive,a.out).to_string(index=False))
