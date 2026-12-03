import os,sys,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.signal import stft,fftconvolve
from scipy.io.wavfile import write
from scipy.ndimage import gaussian_filter1d
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(os.environ['BANDONEON_LEGACY']);D=Path(os.environ.get('V64_OUT','/mnt/data/v64'))
sys.path[:0]=[str(ROOT/'v59'),str(ROOT/'v61'),str(ROOT/'v58'),str(ROOT)]
import score_render as s
from mechanism import Keyboard,area_fraction
b=s.b;FS=b.FS;SR=b.SR;GAIN=b.GAIN
# Approximate hand-reviewed spectral anchors, not observed finger events.
cfg=json.loads(Path(os.environ["V64_CONFIG"]).read_text());anchors=cfg["anchors"];base=cfg["base"];fit_midi=cfg["fit_midi"]

def fundamental(y,n):
 f,t,z=stft(y,SR,nperseg=4096,noverlap=3616,nfft=8192);fr=440*2**((n-69)/12);idx=np.argmin(abs(f-fr));return t,np.max(abs(z[idx-1:idx+2]),axis=0)
def probe(p):
 t=b.tvec(.85);u=area_fraction(.004*np.clip((t-.05)/.008,0,1),Keyboard());y,_,_=b.sim('right',fit_midi,np.full_like(t,p),u);tt,v=fundamental(y,fit_midi);return p,float(np.median(v[(tt>.55)&(tt<.75)]))
def render_note(args):
 n,on,off,opening,release,advance,kt,kp,N=args
 start=on-base;end=off-base;cmd=start-advance;lo=max(0,round((cmd-.08)*SR));hi=min(N,round((end+.35)*SR));t=lo/SR+np.arange((hi-lo)*4)/FS
 depth=.004*(.5-.5*np.cos(np.pi*np.clip((t-cmd)/opening,0,1)))*(.5+.5*np.cos(np.pi*np.clip((t-(end-.012))/release,0,1)))
 y,_,_=b.sim('right',n,np.interp(t,kt,kp),area_fraction(depth,Keyboard()));src=np.array([2.27,2.76+((n%4)-1.5)*.018,.77+((n%5)-2)*.012]);ir=.5*(s.sp.kernel(src,0,'free')+s.sp.kernel(src,0,'dry'))
 room=np.zeros((N,2));dry=np.zeros(N);dry[lo:hi]=y
 for ear in range(2):
  zz=fftconvolve(y,ir[:,ear]);stop=min(N,lo+len(zz));room[lo:stop,ear]=zz[:stop-lo]
 return dry,room

def main():
 with ProcessPoolExecutor(max_workers=4) as pool:pr=list(pool.map(probe,[240,300,360,420,480,540,600,660,720]))
 print('pressure probe',pr,flush=True);pd.DataFrame(pr,columns=['pressure_Pa','fundamental_amplitude']).to_csv(D/'pressure_probe.csv',index=False)
 ref=np.load(D/cfg['reference_features']);t=ref['t'];v=gaussian_filter1d(ref['a'][fit_midi-36],12)
 knots=np.array(cfg["knots"]);target=np.interp(knots,t,v);target/=max(target)
 pp,aa=np.array(pr).T;wanted=target*np.interp(600,pp,aa);candidates=np.array([pp[np.argmin(abs(aa-w))] for w in wanted]);candidates=np.clip(candidates,240,720)
 kt=np.r_[cfg["prefix_times"],knots-base,cfg["suffix_times"]];kp=np.r_[cfg["prefix_pressures"],candidates,cfg["suffix_pressures"]];assert np.all(np.diff(kt)>0)
 N=round(cfg["duration"]*SR);rows=[];results={}
 for typ in ['timing_only','reference_shaped']:
  kk=kt if typ=='reference_shaped' else np.array([0,.17,N/SR]);pv=kp if typ=='reference_shaped' else np.array([0,480,480]);dry=np.zeros(N);room=np.zeros((N,2));args=[]
  for i,(n,on,off) in enumerate(anchors):
   opening=(cfg["opening_ms"][i] if typ=='reference_shaped' else 5);release=(cfg["release_ms"][i] if typ=='reference_shaped' else 5);advance=(cfg["advance_s"][i] if typ=='reference_shaped' else 0)
   args.append((n,on,off,opening/1000,release/1000,advance,kk,pv,N));rows.append(dict(variant=typ,midi=n,reference_start=on,reference_end=off,start=on-base,end=off-base,opening_ms=opening,release_ms=release,advance_ms=advance*1000))
  with ProcessPoolExecutor(max_workers=4) as pool:
   for d,r in pool.map(render_note,args):dry+=d;room+=r
  for label,y in [('dry',dry),('binaural',room)]:
   assert np.max(abs(GAIN*y))<1;write(D/f'{typ}_{label}.wav',SR,(GAIN*y).astype(np.float32))
  ts,vs=fundamental(dry,fit_midi);val=np.interp(knots-base,ts,gaussian_filter1d(vs,12));val/=max(val);results[typ]=val;print(typ,'shape error',np.sqrt(np.mean((val-target)**2)),flush=True)
 pd.DataFrame(rows).to_csv(D/'gestures.csv',index=False);pd.DataFrame(dict(time_reference=knots,time_render=knots-base,target_relative=target,pressure_Pa=candidates,**results)).to_csv(D/'envelope_fit.csv',index=False);pd.DataFrame(dict(t=kt,p=kp)).to_csv(D/'pressure.csv',index=False)
if __name__=='__main__':main()
