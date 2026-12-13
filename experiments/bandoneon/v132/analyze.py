from pathlib import Path
import sys,json,subprocess
import numpy as np,pandas as pd
from scipy.signal import fftconvolve
from scipy.io.wavfile import read,write
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v125'))
sys.path.insert(0,str(HERE.parent/'v126'))
from brightness import metrics,response,SR
cases={'E':(HERE.parent/'v125'/'tuned','C_tuned'),'F':(HERE.parent/'v131'/'tuned','C_mild_tuned'),'G':(HERE/'contraction','C_mild'),'H':(HERE/'tuning','C_retune_only'),'I':(HERE/'robust','C_robust')}
rows=[];spectral=[];audio={};out=HERE/'listening';out.mkdir(exist_ok=True)
for name,(root,case) in cases.items():
 x=pd.read_csv(root/f'{case}_notes.csv');x=x[x.status=='scored']
 for h,g in x.groupby('hand'):
  strict=(g[['cents','octave_cents','interval_cents']].abs()<=10).all(axis=1)
  rows.append(dict(case=name,hand=h,scored=len(g),legacy=int(g.gate.sum()),strict=int(strict.sum()),median_abs_pitch=g.cents.abs().median(),max_abs_pitch=g.cents.abs().max(),max_abs_interval=g.interval_cents.abs().max(),median_high_pct=g.high_pct.median(),median_rms_dbfs=g.rms_dbfs.median()))
 stems=np.array([read(root/f'{case}_{h}.wav')[1] for h in ('left','right')],float)
 if name=='E':stems[1]=read(HERE.parent/'recovered129'/'musical'/'C_tuned_right.wav')[1]
 for h,y in [('left',stems[0]),('right',stems[1]),('both',stems.sum(axis=0))]:spectral.append(dict(case=name,hand=h,rms_dbfs=20*np.log10(y.std()),**metrics(y,SR)))
 audio[name]={'dry':np.column_stack([stems.sum(axis=0)]*2),'room':np.column_stack([sum(fftconvolve(stems[s],response(s,c)) for s in range(2)) for c in range(2)])}
pd.DataFrame(rows).to_csv(HERE/'note_summary.csv',index=False);pd.DataFrame(spectral).to_csv(HERE/'spectral.csv',index=False)
a=pd.read_csv(cases['F'][0]/'C_mild_tuned_notes.csv');b=pd.read_csv(HERE/'F192'/'C_mild_tuned_notes.csv');m=a.merge(b,on=['hand','midi','on','off'],suffixes=('_96','_192'));assert len(m)==len(b)==17
m['delta_cents']=m.cents_192-m.cents_96;m['delta_octave']=m.octave_cents_192-m.octave_cents_96;m.to_csv(HERE/'resolution_matched.csv',index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False));print('resolution',m.groupby('hand')[['delta_cents','delta_octave']].agg(lambda v:v.abs().max()).to_string());print('first passage',m[['gate_96','gate_192']].sum())
# Preserve original v131 playback gain only if no clipping; otherwise all tracks share reduced gain.
old=json.loads((HERE.parent/'v131'/'listening.json').read_text())['gain'];gain=min(old,.98/max(abs(y).max() for modes in audio.values() for y in modes.values())); print('gain',gain,old)
order=['F','G','H','I'];gap=np.zeros((round(.65*SR),2));
for mode in ('room','dry'):
 clips=[]
 for n in order:
  y=audio[n][mode];pcm=np.rint(y*gain*32767).astype(np.int16);write(out/f'{n}-{mode}.wav',SR,pcm);clips.extend([pcm,gap.astype(np.int16)])
  subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(out/f'{n}-{mode}.wav'),'-c:a','libmp3lame','-b:a','80k' if mode=='room' else '64k',str(out/f'{n}-{mode}.mp3')],check=True)
 write(out/f'{mode}_comparison.wav',SR,np.concatenate(clips[:-1]))
(HERE/'listening.json').write_text(json.dumps(dict(gain=gain,old_gain=old,order=order,room='same synthetic IR as v131',gap=.65),indent=2))
