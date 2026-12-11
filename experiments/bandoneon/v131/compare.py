"""Compare archived baseline and direction-only stems with the new coupled model."""
from pathlib import Path
import sys,json,csv
import numpy as np
import pandas as pd
from scipy.signal import fftconvolve
from scipy.io.wavfile import read,write
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v126'))
from brightness import brighten,metrics,response,SR

def stems(root,case):
 return np.array([read(root/f'{case}_{h}.wav')[1] for h in ('left','right')],float)

def main():
 base=stems(HERE.parent/'v125'/'tuned','C_tuned');direction=stems(HERE.parent/('v129full' if (HERE.parent/'v129full').exists() else 'v129')/'musical','C_tuned');new=stems(HERE/'tuned','C_mild_tuned')
 assert base.shape==direction.shape==new.shape
 cases={'A_original':base,'B_preferred_EQ':brighten(base,6),'D_both_direction':direction,'E_treble_direction':np.array([base[0],direction[1]]),'F_bass_contraction':new}
 rows=[]
 for name,y in cases.items():
  for hand,xx,ref in [('both',y.sum(axis=0),base.sum(axis=0)),('left',y[0],base[0]),('right',y[1],base[1])]:
   hz=np.fft.rfftfreq(len(xx),1/SR);w=np.hanning(len(xx));p=abs(np.fft.rfft(xx*w))**2;bp=abs(np.fft.rfft(ref*w))**2
   rows.append(dict(case=name,hand=hand,rms_dbfs=20*np.log10(xx.std()),**metrics(xx,SR),**{f'abs_{lo}_{hi}_relative_db':10*np.log10(max(p[(hz>=lo)&(hz<hi)].sum(),1e-30)/max(bp[(hz>=lo)&(hz<hi)].sum(),1e-30)) for lo,hi in [(1000,2000),(2000,4000),(4000,8000)]}))
 pd.DataFrame(rows).to_csv(HERE/'spectral.csv',index=False)
 notes=[]
 for name,root,case in [('baseline',HERE.parent/'v125'/'tuned','C_tuned'),('new',HERE/'tuned','C_mild_tuned')]:
  x=pd.read_csv(root/f'{case}_notes.csv');x=x[x.status=='scored']
  for h,g in x.groupby('hand'):
   strict=(g[['cents','octave_cents','interval_cents']].abs()<=10).all(axis=1)
   notes.append(dict(case=name,hand=h,scored=len(g),legacy_pass=int(g.gate.sum()),strict_pass=int(strict.sum()),median_abs_pitch=float(g.cents.abs().median()),max_abs_pitch=float(g.cents.abs().max()),max_abs_interval=float(g.interval_cents.abs().max()),median_high_pct=float(g.high_pct.median()),median_rms_dbfs=float(g.rms_dbfs.median())))
 pd.DataFrame(notes).to_csv(HERE/'note_summary.csv',index=False)
 selected={k:cases[k] for k in ('B_preferred_EQ','E_treble_direction','F_bass_contraction')}
 dry=[np.column_stack([y.sum(axis=0)]*2) for y in selected.values()];wet=[np.column_stack([sum(fftconvolve(y[s],response(s,c)) for s in range(2)) for c in range(2)]) for y in selected.values()]
 gain=min(20.,.90/max(abs(x).max() for x in dry+wet));gap=np.zeros((round(.65*SR),2))
 for mode,clips in [('dry',dry),('room',wet)]:
  joined=np.concatenate([x for i,y in enumerate(clips) for x in ([gap,y] if i else [y])]);write(HERE/f'{mode}_comparison.wav',SR,np.rint(joined*gain*32767).astype(np.int16))
 (HERE/'listening.json').write_text(json.dumps(dict(gain=gain,cases=list(selected),dry_seconds=len(dry[0])/SR,room_seconds=len(wet[0])/SR,gap_seconds=.65,room='same synthetic IR as v125/v126'),indent=2))
 print(pd.DataFrame(notes).to_string(index=False));print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
