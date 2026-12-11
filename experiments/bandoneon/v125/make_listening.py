"""Single listening render: shared gain for dry and illustrative stereo room."""
from pathlib import Path
import json
import numpy as np
from scipy.signal import fftconvolve
from scipy.io.wavfile import read,write
from listening import response,SR
HERE=Path(__file__).parent
out=HERE/'listening';out.mkdir(exist_ok=True)
sr,x=read(HERE/'tuned'/'C_tuned.wav');assert sr==SR
stems=[read(HERE/'tuned'/f'C_tuned_{h}.wav')[1].astype(float) for h in ('left','right')]
np.testing.assert_allclose(sum(stems),x,atol=2e-7,rtol=0.)
dry=np.column_stack([x,x]);wet=np.column_stack([sum(fftconvolve(stems[side],response(side,ch)) for side in range(2)) for ch in range(2)])
gain=min(20.,.90/max(np.max(abs(dry)),np.max(abs(wet))))
for name,y in [('dry',dry),('room',wet)]:
 assert np.isfinite(y).all() and abs(y*gain).max()<=.90000001
 write(out/f'melodia_{name}.wav',SR,np.rint(y*gain*32767).astype(np.int16))
(out/'listening.json').write_text(json.dumps(dict(gain=float(gain),dry_s=len(dry)/SR,room_s=len(wet)/SR,room='same synthetic stereo IR as v123, not fitted'),indent=2))
