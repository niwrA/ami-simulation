"""Bounded differential evolution pilot. Arguments: v69 directory, reference CSV."""
import os,sys,time,json
from pathlib import Path
ROOT=Path(sys.argv[1]); REF=Path(sys.argv[2]); OUT=Path(__file__).resolve().parent
os.environ['V69_OUT']=str(OUT);os.environ['V66_OUT']=str(OUT);sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from concurrent.futures import ProcessPoolExecutor
from loading import parameters,ga
from geometry_kernel import run_geometry
SR=48000;GAIN=ga.b.GAIN
NAMES=['plate_mm','root_gap_scale','tip_gap_scale','end_gap_scale','setting_scale','path_mm','edge_power','Q','chamber_scale','port_scale']
LO=np.array([1.5,.5,.5,.5,.5,2.,1.,60.,.5,.7]);HI=np.array([3.5,1.5,1.5,1.5,1.5,6.,8.,180.,2.,1.3]); BASE=np.array([2.5,1,1,1,1,4,2,100,1,1])
raw=pd.read_csv(REF);raw=raw[raw.source=='real_5612'];cols=[f'H{i}_dB_re_H1' for i in range(1,25)]
def norm(h):
 h=np.asarray(h);return np.maximum(h-10*np.log10(np.sum(10**(h/10),axis=-1,keepdims=True)),-55.)
T=np.array([np.median(norm(raw[(raw.channel==0)&mask][cols].values),axis=0) for mask in [raw.start_s<3.5,raw.start_s>=7.5]])
V=np.array([np.median(norm(raw[(raw.channel==1)&mask][cols].values),axis=0) for mask in [raw.start_s<3.5,raw.start_s>=7.5]])
W=np.ones(24);W[:4]=1.5
CACHE={}
def prep(hand,n):
 if (hand,n) not in CACHE:CACHE[hand,n]=parameters(hand,n)
 return CACHE[hand,n]
def pitch(a,fs,f):
 a=a-a.mean();N=2**int(np.ceil(np.log2(len(a)*4)));z=np.abs(np.fft.rfft(a*np.hanning(len(a)),N));hz=np.fft.rfftfreq(N,1/fs);idx=np.flatnonzero(abs(hz-f)<.15*f);j=idx[np.argmax(z[idx])];l=np.log(np.maximum(z[j-1:j+2],1e-30));den=l[0]-2*l[1]+l[2];return (j+np.clip(.5*(l[0]-l[2])/den,-.5,.5) if den else j)*fs/N

def simulate(g,hand,n,pres,fs=96000,duration=.86,opening=.008,depth=.004):
 pp,P,m,f=prep(hand,n);t=np.arange(round(duration*fs))/fs
 ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1))
 p=pres*ramp(.005,.04);u=ga.area_fraction(depth*ramp(.08,opening)*(1-ramp(duration-.12,.012)),ga.Keyboard())
 plate,root,tip,end,setting,path,edge,Q,cham,port=g
 r=run_geometry(p,u,fs,pp[1],pp[2],pp[3],P,m,f,pp[9]*setting,pp[13],pp[15]*root,pp[8]*tip,pp[16]*end,pp[19],pp[6]*port,pp[7]*cham,pp[10],pp[11],np.ones(3,dtype=np.int64),5e-6,.5,np.full((2,3),Q),False,plate*.001,path*.001,edge)
 mom,x,q,dp,power=r
 if not all(np.isfinite(a).all() for a in r):return {'valid':False,'rms':-300,'reason':'nonfinite'},None,None
 y=GAIN*resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)+.35*1.2*np.gradient(q)*fs/(4*np.pi),1,fs//SR)
 sl=slice(round((duration-.40)*fs),round((duration-.16)*fs));sy=slice(round((duration-.40)*SR),round((duration-.16)*SR));a=y[sy];rms=20*np.log10(max(a.std(),1e-15));f0=pitch(x[0,0,sl],fs,f[0,0]);f1=pitch(x[1,0,sl],fs,f[1,0]);cents=1200*np.log2(f0/(440*2**((n-69)/12)))
 hertz=np.fft.rfftfreq(65536,1/SR);z=abs(np.fft.rfft((a-a.mean())*np.hanning(len(a)),65536));h=np.array([np.max(z[abs(hertz-k*f0)<max(4,.003*k*f0)],initial=1e-30) for k in range(1,min(24,int(21000/f0))+1)])
 hdb=norm(20*np.log10(np.maximum(h,1e-30)));hi=100*np.sum(h[7:]**2)/max(np.sum(h*h),1e-30)
 peak=float(np.max(np.abs(x)/pp[1][:,None,None]));valid=bool(peak<.2 and abs(y).max()<1 and pp[15]*root>5e-6 and pp[8]*tip>5e-6)
 return dict(valid=valid,rms=rms,cents=cents,octave_mismatch=f1-2*f0,peak_over_length=peak,high_pct=hi,dp_mean=float(dp[sl].mean()),flow_l_s=float(q[sl].mean()*1000)),hdb,y.astype('float32')

def errors(h,target):return float(np.sqrt(np.average((h-target)**2,weights=W)))
def eval_task(task):
 i,g=task;rs=[];hs=[]
 for p in (500,800):
  r,h,_=simulate(g,'left',38,p);rs.append(r);hs.append(h)
 if any(not r['valid'] or h is None for r,h in zip(rs,hs)):return dict(id=i,g=g.tolist(),loss=1e4,train=1e4,holdout=1e4,valid=False)
 a=np.array([[errors(h,t) for t in T] for h in hs]);assign=0 if a[0,0]+a[1,1]<=a[0,1]+a[1,0] else 1
 tr=(a[0,assign]+a[1,1-assign])/2;va=(errors(hs[0],V[assign])+errors(hs[1],V[1-assign]))/2
 penalty=sum(max(0,abs(r['cents'])-25)*.15+max(0,-55-r['rms'])*.5+max(0,abs(r['octave_mismatch'])-2)*.4 for r in rs)+max(0,rs[0]['rms']-rs[1]['rms'])*.5
 return dict(id=i,g=g.tolist(),loss=float(tr+penalty),train=float(tr),holdout=float(va),valid=True,assignment=assign,penalty=float(penalty),**{f'{k}_{p}':float(r[k]) for p,r in zip((500,800),rs) for k in ['rms','cents','high_pct','peak_over_length','octave_mismatch']})

if __name__=='__main__':
 start=time.time();print('warm',flush=True)
 for hand,n in [('left',38),('left',48),('left',50),('right',74),('right',84),('right',93)]:prep(hand,n)
 for fs in (96000,192000):
  r,h,_=simulate(BASE,'left',38,800,fs);print('baseline',fs,r,flush=True)
 rng=np.random.default_rng(110);pop=12;gen=4;z=rng.uniform(.15,.85,(pop,len(BASE)));z[0]=(BASE-LO)/(HI-LO);z[1]=z[0];z[1,6]=1.;archive=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  def batch(z,iteration):
   rows=list(pool.map(eval_task,[(iteration*pop+i,LO+v*(HI-LO)) for i,v in enumerate(z)]));archive.extend(rows);pd.DataFrame(archive).to_csv(OUT/'population.csv',index=False);print('generation',iteration,'best',min(r['loss'] for r in rows),'elapsed',round(time.time()-start,1),flush=True);return rows
  scores=batch(z,0)
  for k in range(1,gen):
   trial=[]
   for i in range(pop):
    a,b,c=rng.choice([j for j in range(pop) if j!=i],3,replace=False);v=np.clip(z[a]+.65*(z[b]-z[c]),0,1);mask=rng.random(len(BASE))<.8;mask[rng.integers(len(BASE))]=True;trial.append(np.where(mask,v,z[i]))
   trial=np.array(trial);rr=batch(trial,k)
   for i in range(pop):
    if rr[i]['loss']<scores[i]['loss']:z[i]=trial[i];scores[i]=rr[i]
  chosen=[archive[0]]+sorted([r for r in archive[1:] if r['valid']],key=lambda r:r['loss'])[:3]
  (OUT/'selected.json').write_text(json.dumps({'names':NAMES,'bounds':[LO.tolist(),HI.tolist()],'selected':chosen,'targets':T.tolist(),'heldout_targets':V.tolist()},indent=2))
 print('selection',[(r['id'],r['loss'],r['holdout']) for r in chosen],flush=True)
