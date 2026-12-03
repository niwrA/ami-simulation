"""Extended user-score playback; first six gestures reference-informed, continuation provisional."""
import os,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.io.wavfile import write
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'v69'),str(ROOT/'v59'),str(ROOT)]
os.environ.setdefault('BANDONEON_LEGACY',str(ROOT));os.environ.setdefault('V69_OUT',os.environ['V70_OUT']);sys.argv=sys.argv[:1]
import loading_experiment as le
import score_render as sr
OUT=Path(os.environ['V70_OUT']); FS=192000; SR=48000; GAIN=le.GAIN

def plan():
 old=pd.read_csv(Path(os.environ['V64_INPUT'])/'gestures.csv'); rows=[]
 for e in old[old.variant=='reference_shaped'].to_dict('records'):rows.append(dict(midi=int(e['midi']),start=e['start'],end=e['end'],opening_ms=e['opening_ms'],release_ms=e['release_ms'],advance_ms=e['advance_ms'],origin='v64_reference_informed'))
 for e in sorted(sr.parse(Path(os.environ['V70_SCORE'])),key=lambda e:e['start']):
  if e['hand']!='right' or e['start']<45 or e['start']>=64:continue
  a=8.34+(e['start']-45)*60/68;b=8.34+(min(e['end'],64)-45)*60/68;d=b-a
  rows.append(dict(midi=e['midi'],start=a,end=b,opening_ms=5 if d<.4 else 16,release_ms=8 if d<.4 else 22,advance_ms=min(18,d*100) if d<.4 else 25,origin='score_provisional'))
 oldp=pd.read_csv(Path(os.environ['V64_INPUT'])/'pressure.csv');kt=list(oldp.t)+[8.78,9.12,9.35,10.05,10.60,11.0,12.0,13.1,13.45,14.4,15.2,16.3,17.4,18.3,19.2,20.0,21.0,22.0,23.0,24.0,24.8,25.15,25.5,26.0];kp=list(oldp.p)+[330,490,540,580,520,490,540,420,360,540,490,460,350,460,540,430,530,430,490,380,420,260,0,0]
 return rows,np.array(kt),np.array(kp),26*SR

def render_group(args):
 n,rows,kt,kp,N,style=args;dry=np.zeros(N);chunks=[];out=[]
 for e in rows:
  if chunks and e['start']-chunks[-1][-1]['end']<.35:chunks[-1].append(e)
  else:chunks.append([e])
 for ch in chunks:
  lo=max(0,round((ch[0]['start']-ch[0]['advance_ms']/1000-.08)*SR));hi=min(N,round((ch[-1]['end']+.35)*SR));t=lo/SR+np.arange((hi-lo)*4)/FS;depth=np.zeros_like(t)
  for i,e in enumerate(ch):
   a=e['start']-e['advance_ms']/1000;z=e['end']-.012;o=e['opening_ms']/1000;r=e['release_ms']/1000
   if i+1<len(ch):z=min(z,ch[i+1]['start']-ch[i+1]['advance_ms']/1000-r-.012)
   u=.004*(.5-.5*np.cos(np.pi*np.clip((t-a)/o,0,1)))*(.5+.5*np.cos(np.pi*np.clip((t-z)/r,0,1)));depth=np.maximum(depth,u)
  p=np.interp(t,kt,kp) if style!='constant_pressure' else np.interp(t,[0,.17,N/SR],[0,480,480]);y,*_=le.sim('right',n,p,le.ga.area_fraction(depth,le.ga.Keyboard()),FS,'C_reference');dry[lo:hi]+=y
  for e in ch:
   a=max(0,round((e['start']-lo/SR)*SR));b=min(len(y),round((e['end']-lo/SR)*SR));out.append(dict(e,style=style,rms=float(np.sqrt(np.mean(y[a:b]**2)))))
 return dry,out

if __name__=='__main__':
 rows,kt,kp,N=plan();pd.DataFrame(rows).to_csv(OUT/'extended_gestures.csv',index=False);pd.DataFrame(dict(time=kt,pressure=kp)).to_csv(OUT/'extended_pressure.csv',index=False)
 le.sim('right',74,np.full(2000,500.),np.ones(2000),FS,'C_reference')
 groups={};[groups.setdefault(e['midi'],[]).append(e) for e in rows];metrics=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for style in os.environ.get('V70_STYLES','expressive,constant_pressure,supported_run').split(','):
   y=np.zeros(N);curve=kp.copy()
   if style=='supported_run':
    curve[np.isclose(kt,13.1)]=530;curve[np.isclose(kt,13.45)]=530
   for a,r in pool.map(render_group,[(n,g,kt,curve,N,style) for n,g in groups.items()]):y+=a;metrics+=r
   assert np.max(abs(GAIN*y))<1
   write(OUT/f'oblivion_extended_{style}.wav',SR,(GAIN*y).astype(np.float32));print(style,len(rows),len(y)/SR,np.max(abs(GAIN*y)),flush=True)
 path=OUT/'extended_metrics.csv';fresh=pd.DataFrame(metrics)
 if path.exists():
  prev=pd.read_csv(path);fresh=pd.concat([prev[~prev['style'].isin(fresh['style'])],fresh],ignore_index=True)
 fresh.to_csv(path,index=False)
