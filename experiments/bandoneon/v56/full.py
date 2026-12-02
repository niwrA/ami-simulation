"""Full diagnostic scan and original musical passage; retain bass by subtracting old treble and adding new."""
from render import *
import scan
import os
AUDIO_ROOT=Path(os.environ.get('BANDONEON_AUDIO_ROOT',ROOT.parent))
from scipy.io.wavfile import read
from scipy.signal import fftconvolve
import bandoneon_spatial as sp

def main():
 rows=list(scan.layout()); cache={}; tunes={}; metrics=[];manifest=[]
 for n in sorted(set(n for h,d,i,n in rows if h=='right')):
  tune=np.ones(2)
  for i in range(3):
   y,m=run(n,True,tuning=tune);c=np.array(m[11:13]);good=np.isfinite(c)
   if not good.any() or np.nanmax(abs(c))<1:break
   tune[good]*=2**(-c[good]/1200);tune=np.clip(tune,.92,1.08)
  y,m=run(n,True,tuning=tune);cache[n]=y;tunes[n]=tune;metrics.append(m);print('scan',n,m[-4:],flush=True)
 with open(ROOT/'scan_metrics.csv','w') as f:w=csv.writer(f);w.writerow(HEADER);w.writerows(metrics)
 for d in ['pull','push']:
  group=sorted((n,i) for h,dd,i,n in rows if h=='right' and dd==d)
  for art,step,start,end in [('staccato',.32,0,.32),('legato',.50,.33,1.05)]:
   track=np.zeros(round((len(group)*step+.3)*SR))
   for j,(n,i) in enumerate(group):
    clip=cache[n][round(start*SR):round(end*SR)].copy();clip[-240:]*=np.linspace(1,0,240);a=round(j*step*SR);track[a:a+len(clip)]+=clip;manifest.append(['right',d,art,i,n,round(j*step+.03,3)])
   print('peak',d,art,np.max(abs(track))*GAIN,flush=True);assert np.max(abs(track))*GAIN<1;write(ROOT/f'right_{d}_{art}.wav',SR,(track*GAIN).astype('float32'))
 with open(ROOT/'scan_manifest.csv','w') as f:w=csv.writer(f);w.writerow(['hand','direction','articulation','button_index','midi','onset_s']);w.writerows(manifest)
 music(tunes)

def music(tunes):
 # Re-render previous treble exactly, and then replace only that contribution.
 with open(ROOT.parent/'v34/score.csv') as f:ev=[(r['hand'],int(r['midi']),float(r['open_s']),float(r['close_s'])) for r in csv.DictReader(f)]
 def pressure(fs):
  t=np.arange(fs*20)/fs;p=480+60*np.sin(2*np.pi*t/2.1)
  for start in sorted(set(start for h,n,start,e in ev if e-start<.11)):
   z=t-start;p+=260*np.exp(-np.where(z<0,-z/.018,z/.04))
  p+=190*np.exp(-((t-16.95)/.19)**2);p*=1-.55*(.5-.5*np.cos(np.pi*np.clip((t-18.7)/.75,0,1)));return t,np.clip(p,200,800)
 N=22*SR;oldroom=np.zeros((N,2));newroom=oldroom.copy();oldmono=np.zeros(N);newmono=oldmono.copy();a=g.c.a
 for n in sorted(set(n for h,n,start,e in ev if h=='R')):
  f=440*2**((n-69)/12);intervals=[(start,e) for h,nn,start,e in ev if h=='R' and nn==n];src=np.array([2+.27,2.76+((n%4)-1.5)*.018,.77+((n%5)-2)*.012]);r=np.linalg.norm(src-sp.HEAD);delay=round(r/343*SR);ir=.5*(sp.kernel(src,0,'free')+sp.kernel(src,0,'dry'))
  for case,fs,room,mono in [('old',a.FS,oldroom,oldmono),('new',FS,newroom,newmono)]:
   t,p=pressure(fs);ratio=fs//SR;lo=max(0,int((min(start for start,e in intervals)-.1)*fs)//ratio*ratio);hi=min(len(t),int((max(e for start,e in intervals)+.5)*fs)//ratio*ratio);u=a.valve(t[lo:hi],intervals)
   if case=='old':y,_,_=a.simulate('control',p[lo:hi],u,f,'R')
   else:
    L,W,H,P,M=a.music.uniform(f,.00022);rest=np.clip(.01*L,60e-6,250e-6);mom,x,qo,dp,flows=solve_with_strategy(p[lo:hi],u,fs,f,L,W,H,P,M,120e-6,10e-6,40e-6,rest,np.zeros(2),np.zeros(2),a.no_extra_loss,np.ones(2),tunes.get(n,np.ones(2)),25e-6,75e-6,np.array([1.,2.]),np.ones(2),True);y=resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)+g.c.b.BALANCE*1.2*np.gradient(qo)*fs/(4*np.pi),1,ratio)
   start=lo//ratio;mono[start+delay:start+delay+len(y)]+=y/r
   for ear in range(2):
    z=fftconvolve(y,ir[:,ear]);end=min(N,start+len(z));room[start:end,ear]+=z[:end-start]
  print('music',n,flush=True)
 # Recreate bass from the archived v39 equations and independently verify the old mix.
 bassroom=np.zeros((N,2));bassmono=np.zeros(N);fs=a.FS;t,p=pressure(fs);ratio=fs//SR
 import radiation
 for n,f,lo_t,hi_t,*_ in np.loadtxt(ROOT.parent/'v37/music_tuning.csv',delimiter=',',skiprows=1):
  n=int(n);intervals=[(start,e) for h,nn,start,e in ev if h=='L' and nn==n];lo=max(0,int((min(start for start,e in intervals)-.1)*fs)//ratio*ratio);hi=min(len(t),int((max(e for start,e in intervals)+.5)*fs)//ratio*ratio);u=a.valve(t[lo:hi],intervals)
  src=np.array([2-.27,2.76+((n%4)-1.5)*.018,.77+((n%5)-2)*.012]);r=np.linalg.norm(src-sp.HEAD);delay=round(r/343*SR);ir=.5*(sp.kernel(src,0,'free')+sp.kernel(src,0,'dry'));start=lo//ratio
  d,m,*_=radiation.sources(f,p[lo:hi],u,[lo_t,hi_t]);y=d+.35*m;bassmono[start+delay:start+delay+len(y)]+=y/r
  for ear in range(2):
   z=fftconvolve(y,ir[:,ear]);end=min(N,start+len(z));bassroom[start:end,ear]+=z[:end-start]
  print('bass verification',n,flush=True)
 _,bass=read(AUDIO_ROOT/'v39/music_intermediate_bass.wav');errbass=np.max(abs(bass-GAIN*bassmono));_,old=read(AUDIO_ROOT/'v39/music_intermediate_room.wav');err=np.max(abs(old-GAIN*(oldroom+bassroom)));print('bass mono error',errbass,'old mix error',err,flush=True);assert errbass<1e-6 and err<1e-6
 new=old.astype(float)+GAIN*(newroom-oldroom);print('new music peak',np.max(abs(new)),flush=True)
 # If peak exceeds full scale, use same lower gain for both music comparisons.
 scale=min(1.,.98/max(np.max(abs(new)),np.max(abs(old))));write(ROOT/'music_room.wav',SR,(new*scale).astype('float32'));write(ROOT/'music_control_room.wav',SR,(old*scale).astype('float32'));write(ROOT/'music_treble.wav',SR,(GAIN*scale*newmono).astype('float32'))
 with open(ROOT/'music_verification.csv','w') as f:w=csv.writer(f);w.writerow(['legacy_mix_max_error','bass_mono_max_error','old_treble_rms','new_treble_rms','new_music_peak','gain']);w.writerow([err,errbass,np.std(oldmono),np.std(newmono),np.max(abs(new))*scale,GAIN*scale])
if __name__=='__main__':
 if '--music-only' in sys.argv:
  rows=list(csv.DictReader(open(ROOT/'scan_metrics.csv')));music({int(r['midi']):np.array([float(r['tune0']),float(r['tune1'])]) for r in rows})
 else:main()
