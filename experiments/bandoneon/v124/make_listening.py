"""Common fixed gain, dry and illustrative stereo room; no pitch processing."""
from pathlib import Path
import json
import numpy as np
from scipy.signal import fftconvolve
from scipy.io.wavfile import read,write
from listening import response,SR
HERE=Path(__file__).parent
CASES=[('A','baseline','C_base'),('B','tuned','C_tuned')]

def main():
 out=HERE/'listening';out.mkdir(exist_ok=True);dry=[];wet=[]
 for _,d,n in CASES:
  sr,x=read(HERE/d/f'{n}.wav');assert sr==SR
  stems=[read(HERE/d/f'{n}_{h}.wav')[1].astype(float) for h in ('left','right')]
  np.testing.assert_allclose(sum(stems),x,atol=2e-7,rtol=0.)
  dry.append(np.column_stack([x,x]));wet.append(np.column_stack([sum(fftconvolve(stems[side],response(side,ch)) for side in range(2)) for ch in range(2)]))
 peak=max(np.max(abs(y)) for y in dry+wet);gain=min(20.,.90/peak)
 def pcm(x):return np.rint(x*gain*32767).astype(np.int16)
 gap=np.zeros((round(.65*SR),2))
 for mode,xs in [('dry',dry),('room',wet)]:
  write(out/f'{mode}_comparison.wav',SR,pcm(np.concatenate([xs[0],gap,xs[1]])))
  for (letter,_,_),x in zip(CASES,xs):write(out/f'{letter}_{mode}.wav',SR,pcm(x))
 (out/'listening.json').write_text(json.dumps(dict(order=CASES,gain=float(gain),peak=float(peak),dry_clip_s=len(dry[0])/SR,room_clip_s=len(wet[0])/SR,gap_s=.65,room='same synthetic stereo IR as v123, not fitted'),indent=2))
if __name__=='__main__':main()
