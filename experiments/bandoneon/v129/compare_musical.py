"""Compare only radiation, using the same musical performance and room."""
from pathlib import Path
import sys,json,csv
import numpy as np
from scipy.signal import fftconvolve
from scipy.io.wavfile import read,write
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v126'))
from brightness import brighten,metrics,response,SR
base_dir=HERE.parent/'v125'/'tuned'; new_dir=HERE/'musical'
old=np.load(base_dir/'C_tuned_diag.npz'); new=np.load(new_dir/'C_tuned_diag.npz')
for k in old.files: np.testing.assert_array_equal(old[k],new[k])
for h in ('left','right'):
    assert read(base_dir/f'C_tuned_{h}.wav')[0]==SR
    assert read(new_dir/f'C_tuned_{h}.wav')[0]==SR
base=np.array([read(base_dir/f'C_tuned_{h}.wav')[1] for h in ('left','right')],float)
direct=np.array([read(new_dir/f'C_tuned_{h}.wav')[1] for h in ('left','right')],float)
assert base.shape==direct.shape
cases={'A_original':base,'B_preferred_EQ':brighten(base,6),'D_direction':direct}
# isolate per hand contribution; no gain correction or post-processing except reference B
rows=[]
for name,y in cases.items():
 for hand,xx,ref in [('both',y.sum(axis=0),base.sum(axis=0)),('left',y[0],base[0]),('right',y[1],base[1])]:
  hz=np.fft.rfftfreq(len(xx),1/SR); w=np.hanning(len(xx)); p=abs(np.fft.rfft(xx*w))**2; bp=abs(np.fft.rfft(ref*w))**2
  rows.append(dict(case=name,hand=hand,rms_dbfs=20*np.log10(xx.std()),**metrics(xx,SR),**{f'abs_{lo}_{hi}_relative_db':10*np.log10(max(p[(hz>=lo)&(hz<hi)].sum(),1e-30)/max(bp[(hz>=lo)&(hz<hi)].sum(),1e-30)) for lo,hi in [(1000,2000),(2000,4000),(4000,8000)]}))
with (HERE/'musical_spectrum.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
dry=[np.column_stack([y.sum(axis=0)]*2) for y in cases.values()];wet=[np.column_stack([sum(fftconvolve(y[s],response(s,c)) for s in range(2)) for c in range(2)]) for y in cases.values()]
gain=min(20.,.90/max(abs(x).max() for x in dry+wet));gap=np.zeros((round(.65*SR),2))
for mode,clips in [('dry',dry),('room',wet)]:
 joined=np.concatenate([x for i,y in enumerate(clips) for x in ([gap,y] if i else [y])]);write(HERE/f'{mode}_comparison.wav',SR,np.rint(joined*gain*32767).astype(np.int16))
(HERE/'listening.json').write_text(json.dumps(dict(gain=gain,cases=list(cases),dry_seconds=len(dry[0])/SR,room_seconds=len(wet[0])/SR,gap_seconds=.65,room='same synthetic IR as v125/v126',diagnostics='all stored mechanical and pressure diagnostic arrays exactly equal'),indent=2))
print(*rows,sep='\n')
