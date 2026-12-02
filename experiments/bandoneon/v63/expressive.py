"""Provisional score interpretation, NOT fitted to a recorded performance."""
import os,sys,csv,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.io.wavfile import write
from scipy.signal import fftconvolve, butter, sosfilt
from scipy.ndimage import uniform_filter1d
ROOT=Path(os.environ['BANDONEON_LEGACY']); OUT=Path(os.environ['V63_OUT']); SCORE=Path(os.environ['V63_SCORE'])
sys.path[:0]=[str(ROOT/'v59'),str(ROOT/'v61'),str(ROOT/'v58'),str(ROOT)]
import score_render as s
from mechanism import Keyboard,area_fraction
b=s.b; SR=b.SR; FS=b.FS; GAIN=b.GAIN

def task(arg):
 h,n,group,ev,N,k,p=arg
 t=b.tvec(.42);u=area_fraction(.004*np.clip((t-.05)/.005,0,1),Keyboard());y,_,_=b.sim(h,n,np.full_like(t,480.),u)
 f=440*2**((n-69)/12);tone=sosfilt(butter(2,[.85*f,1.15*f],btype="bandpass",fs=SR,output="sos"),y);env=np.sqrt(np.maximum(0,uniform_filter1d(tone*tone,size=480,origin=239)));ref=np.median(env[int(.28*SR):int(.38*SR)]); ix=np.where((t[::4]>=.05)&(env>=.3*ref))[0];lag=float(np.clip(ix[0]/SR-.05,0,.15)) if len(ix) and ref>1e-5 else .08
 rows=[];dry=np.zeros(N);room=np.zeros((N,2));src=np.array([2+(.27 if h=='right' else -.27),2.76+((n%4)-1.5)*.018,.77+((n%5)-2)*.012]);ir=.5*(s.sp.kernel(src,0,'free')+s.sp.kernel(src,0,'dry'))
 for e in group:
  i=ev.index(e);dur=e['z']-e['s'];prev=ev[i-1] if i else None;nex=ev[i+1] if i+1<len(ev) else None
  connected=prev is not None and abs(prev['z']-e['s'])<.045; next_connected=nex is not None and abs(nex['s']-e['z'])<.045 and nex['midi']!=n
  advance=min(lag+.008,.075 if dur<.35 else .11,dur*.32) if connected else min(lag,.045)
  opening=.005 if dur<.35 else (.065 if not connected else .014);release=.009 if dur<.35 else .024
  on=e['s']-advance;off=e['z']+(.018 if next_connected else -.012)
  if nex and nex['midi']==n:off=min(off,nex['s']-.035)
  off=max(on+opening+.006,off)
  rows.append(dict(e,probe_onset_ms=lag*1000,advance_ms=advance*1000,opening_ms=opening*1000,release_ms=release*1000,valve_on=on,valve_off=off))
 chunks=[]
 for e in rows:
  if chunks and e['valve_on']-chunks[-1][-1]['valve_off']<.45:chunks[-1].append(e)
  else:chunks.append([e])
 for ch in chunks:
  lo=max(0,round((ch[0]['valve_on']-.07)*SR));hi=min(N,round((ch[-1]['valve_off']+.28)*SR));t=lo/SR+np.arange((hi-lo)*4)/FS;pressure=np.interp(t,k,p);depth=np.zeros_like(t)
  for e in ch:
   a=e['valve_on'];z=e['valve_off'];o=e['opening_ms']/1000;r=e['release_ms']/1000
   x=.004*(.5-.5*np.cos(np.pi*np.clip((t-a)/o,0,1)))*(.5+.5*np.cos(np.pi*np.clip((t-z)/r,0,1)))
   if e['z']-e['s']>.7 and not any(abs(e['z']-j['s'])<.045 for j in ev):x*=1-.55*np.clip((t-(z-.12))/.12,0,1)
   depth=np.maximum(depth,x)
  y,_,_=b.sim(h,n,pressure,area_fraction(depth,Keyboard()));dry[lo:hi]+=y
  for ear in range(2):
   zz=fftconvolve(y,ir[:,ear]);stop=min(N,lo+len(zz));room[lo:stop,ear]+=zz[:stop-lo]
  for e in ch:
   a=max(0,round((e['s']-lo/SR)*SR));z=min(len(y),round((e['z']-lo/SR)*SR));e['rms']=b.rms(y[a:z]);e['early_rms']=b.rms(y[a:min(z,a+int(.04*SR))]);e['pressure_at_onset']=float(np.interp(e['s'],k,p))
 print(h,n,len(group),lag,flush=True);return dry,room,rows

def main():
 meta=[]
 for first,last in [(10,16),(47,54)]:
  start=4*(first-1);end=4*last;lead=.25;secs=(end-start)*60/104;N=round((secs+lead+.65)*SR)
  ev=[dict(e,s=lead+(max(start,e['start'])-start)*60/104,z=lead+(min(end,e['end'])-start)*60/104) for e in s.parse(SCORE) if e['end']>start and e['start']<end];ev.sort(key=lambda e:e['s'])
  if first==10:k=[0,.18,.25,.7,1.4,2.55,3.8,5.25,5.65,7.15,8.35,9.45,10.5,11.75,12.6,14.1,15.2,15.85,16.3,16.6,secs+lead+.4];p=[0,280,330,490,470,540,470,295,430,510,420,525,460,350,460,550,435,270,330,0,0]
  else:k=[0,.15,.25,1.2,2.5,3.35,4.85,6.0,7.85,8.3,9.45,10.8,12.3,13.7,14.2,15.25,16.4,17.6,18.3,18.7,secs+lead+.4];p=[0,350,460,530,440,350,510,550,345,480,520,460,540,400,480,550,510,375,430,220,0]
  def warp(t):
   x=np.clip((t-lead)/secs,0,1);return t+.075*np.sin(4*np.pi*x)*np.sin(np.pi*x)
  for e in ev:e['s']=warp(e['s']);e['z']=warp(e['z'])
  groups={}
  for e in ev:groups.setdefault((e['hand'],e['midi']),[]).append(e)
  dry=np.zeros(N);room=np.zeros((N,2));rows=[]
  with ProcessPoolExecutor(max_workers=4) as pool:
   for d,r,rr in pool.map(task,[(h,n,g,ev,N,k,p) for (h,n),g in groups.items()]):dry+=d;room+=r;rows+=rr
  key=f'm{first}_{last}';assert np.max(abs(room*GAIN))<1
  for label,y in [('dry',dry),('binaural',room)]:write(OUT/f'{key}_{label}.wav',SR,(GAIN*y).astype('float32'))
  with (OUT/f'{key}_gestures.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(sorted(rows,key=lambda x:x['s']))
  meta.append(dict(first=first,last=last,notes=len(rows),dry_rms=b.rms(dry),binaural_rms=b.rms(room),median_advance_ms=float(np.median([e['advance_ms'] for e in rows])),pressure=list(zip(k,p))));(OUT/'metrics.json').write_text(json.dumps(meta,indent=2));print(meta[-1],flush=True)
if __name__=='__main__':main()
