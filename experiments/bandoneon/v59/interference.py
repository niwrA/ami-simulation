import sys,os,csv
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
BASE=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(BASE/'v58'));os.environ['BANDONEON_LEGACY']=str(BASE)
argv=sys.argv;sys.argv=argv[:1]
import benchmark as b
sys.argv=argv
OUT=Path(argv[1]) if len(argv)>1 else Path(__file__).parent;OUT.mkdir(parents=True,exist_ok=True); t=b.tvec(9.8);p=np.interp(t,[0,.3,4.3,5.3,9.3,9.8],[0,0,800,800,0,0]);u=b.A.a.valve(t,[(.15,9.55)]);rows=[]
def freq(z,fs,f):
 z=z-np.mean(z);N=2**int(np.ceil(np.log2(len(z)*8)));v=abs(np.fft.rfft(z*np.hanning(len(z)),N));j=int(np.argmax(v[int(f*.95*N/fs):int(f*1.05*N/fs)])+int(f*.95*N/fs));return j*fs/N
for n in [72,84]:
 for mode in ['pair','single']:
  pp=list(b.A.args('right',n)[0]);k,v0,_=b.A.a.calibration();pp[10]=np.array([k,k]);pp[11]=np.array([2*v0,v0]);pp[12]=b.A.a.thresholded_drag
  if mode=='single':pp[-2]=np.array([1.,0.])
  mom,x,qo,dp,flows=b.A.r.solve_with_strategy(p,u,b.FS,*pp);y=resample_poly(np.gradient(mom.sum(axis=0))*b.FS/(4*np.pi*343)+.35*1.2*np.gradient(qo)*b.FS/(4*np.pi),1,4)
  write(OUT/f'{n}_{mode}_ramp.wav',b.SR,(b.GAIN*y).astype('float32'))
  for center in [3.5,4.8,6.8,7.8]:
   sl=slice(round((center-.25)*b.FS),round((center+.25)*b.FS));sy=slice(round((center-.25)*b.SR),round((center+.25)*b.SR));f=440*2**((n-69)/12);sd=x[:,sl].std(axis=1);f0=freq(x[0,sl],b.FS,f) if sd[0]>1e-6 else np.nan;f1=freq(x[1,sl],b.FS,2*f) if sd[1]>1e-6 else np.nan
   rows.append(dict(midi=n,mode=mode,center_s=center,pressure=p[round(center*b.FS)],rms=b.rms(y[sy]),f0=f0,f1=f1,beat_hz=abs(f1-2*f0),sd0_mm=sd[0]*1000,sd1_mm=sd[1]*1000))
  print(n,mode,rows[-3],flush=True)
  with (OUT/'interference.csv').open('w') as f:wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
