"""Existing synthetic listening waveform audit, not a measured recording comparison."""
import argparse,json
from pathlib import Path
import numpy as np
parser=argparse.ArgumentParser()
parser.add_argument('files',nargs=3,type=Path,help='A/B/C float64 little-endian arrays')
args=parser.parse_args()
fs=192000; bands=[(0,1000),(1000,2000),(2000,4000),(4000,8001)]
out=[]
for k,p in zip('ABC',args.files):
    a=np.fromfile(p,dtype='<f8');assert len(a)==round(2.2*fs) and np.isfinite(a).all()
    for t,phase in ((0.5,'early'),(1.65,'late')):
        x=a[round(t*fs):round((t+.25)*fs)];w=np.hanning(len(x))
        power=np.abs(np.fft.rfft((x-x.mean())*w))**2
        f=np.fft.rfftfreq(len(x),1/fs);valid=(f>0)&(f<=8000)
        total=power[valid].sum()
        ratios={f'{lo}_{min(hi,8000)}':float(power[valid&(f>=lo)&(f<hi)].sum()/total) for lo,hi in bands}
        assert abs(sum(ratios.values())-1)<1e-12
        out.append(dict(sample=k,phase=phase,centroidHz=float((power[valid]*f[valid]).sum()/total),
          crestDb=float(20*np.log10(abs(x).max()/np.sqrt(np.mean(x*x)))),bandFractions=ratios))
p=Path(__file__).parent/'results.json';p.write_text(json.dumps(out,indent=2)+'\n')
for r in out:print(r)
