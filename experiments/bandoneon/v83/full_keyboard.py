"""Full pitch-set listening audit; independent reed pairs, direction is layout only."""
import argparse,csv,os,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.io.wavfile import write
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'v69'));os.environ.setdefault('V69_OUT','.')
_argv=sys.argv.copy()
from loading_experiment import sim,GAIN,ga
sys.argv=_argv
FS=192000; SR=48000
LAYOUT={('left','pull'):[n for n in range(36,70) if n!=37],('left','push'):[n for n in range(37,72) if n not in (39,69,70)],('right','pull'):[n for n in range(57,96) if n!=94],('right','push'):list(range(57,94))}
STYLES={'staccato_fast':(.22,.005,.38),'staccato_slow':(.22,.060,.38),'legato_fast':(.62,.005,.59),'legato_slow':(.62,.060,.59)}
P=(200,800); PRE=.08; TAIL=.12

def note(case):
 h,n,p,style=case; hold,opening,interval=STYLES[style]; dur=PRE+hold+TAIL
 t=np.arange(round(dur*FS))/FS; ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1))
 pressure=p*ramp(.005,.035); depth=.004*ramp(PRE,opening)*(1-ramp(PRE+hold,.012))
 y,x,dp,power,f=sim(h,n,pressure,ga.area_fraction(depth,ga.Keyboard()),FS,'C_reference')
 a=y[round((PRE+hold-.07)*SR):round((PRE+hold)*SR)]; b=x[:,:,round((PRE+hold-.07)*FS):round((PRE+hold)*FS)]
 row=dict(hand=h,midi=n,pressure_Pa=p,style=style,rms_dBFS=float(20*np.log10(max(np.std(a)*GAIN,1e-30))),peak=float(np.max(abs(y))*GAIN),B1_rms_um=float(np.std(b[0,0])*1e6),octave_B1_rms_um=float(np.std(b[1,0])*1e6))
 return case,(y[round(PRE*SR):]*GAIN).astype(np.float32),row

def mix(events,clips,duration):
 y=np.zeros(round(duration*SR),np.float32)
 for start,key in events:
  a=clips[key]; i=round(start*SR); y[i:min(i+len(a),len(y))]+=a[:max(0,len(y)-i)]
 assert np.isfinite(y).all() and np.max(abs(y))<1
 return y

def main(out,workers,style_filter):
 out.mkdir(exist_ok=True,parents=True); cache=out/'cache';cache.mkdir(exist_ok=True)
 pitches=sorted({(h,n) for (h,d),ns in LAYOUT.items() for n in ns});cases=[(h,n,p,s) for h,n in pitches for p in P for s in STYLES if s in style_filter]
 cases.sort(key=lambda c:(list(STYLES).index(c[3]),c[2],c[0],c[1]));clips={};rows=[];start=time.monotonic()
 with ProcessPoolExecutor(max_workers=workers) as pool:
  for f in as_completed([pool.submit(note,c) for c in cases]):
   case,y,row=f.result();clips[case]=y;rows.append(row);np.save(cache/('_'.join(map(str,case))+'.npy'),y)
   if len(rows)%20==0:print(len(rows),len(cases),round(time.monotonic()-start,1),flush=True)
 with (out/('metrics_'+'-'.join(style_filter)+'.csv')).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(sorted(rows,key=lambda r:(r['hand'],r['midi'],r['pressure_Pa'],r['style'])))
 for (h,d),ns in LAYOUT.items():
  for p in P:
   for s,(_,_,interval) in STYLES.items():
    if s not in style_filter:continue
    keys=[(h,n,p,s) for n in ns];y=mix([(i*interval,k) for i,k in enumerate(keys)],clips,(len(keys)-1)*interval+len(clips[keys[-1]])/SR+.2);write(out/f'{h}_{d}_{p}_{s}.wav',SR,y)
 if 'legato_fast' in style_filter:
  progressions=[('C major',[48,55,60],[64,67,72]),('A minor',[45,52,57],[60,64,69]),('D minor',[50,57,62],[65,69,74]),('G7',[43,50,59],[65,67,71])]
  events=[];t=0.;schedule=[]
  for p in P:
   for label,L,R in progressions:
    for part,ns in [('left',[('left',n) for n in L]),('right',[('right',n) for n in R]),('both',[('left',n) for n in L]+[('right',n) for n in R])]:
     for h,n in ns:events.append((t,(h,n,p,'legato_fast')))
     schedule.append([t,p,label,part,' '.join(str(n) for h,n in ns)]);t+=.95
   t+=.5
  write(out/'chords.wav',SR,mix(events,clips,t))
  with (out/'chord_timeline.csv').open('w',newline='') as f:w=csv.writer(f);w.writerow(['start_s','pressure_Pa','chord','hand','midi']);w.writerows(schedule)
 print('done',len(rows),time.monotonic()-start,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--styles',nargs='+',default=list(STYLES));a=p.parse_args();main(a.out,a.workers,a.styles)
