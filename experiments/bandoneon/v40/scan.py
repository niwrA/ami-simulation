from pathlib import Path
import sys,re,csv
import numpy as np
from scipy.io.wavfile import write
from scipy.signal import resample_poly
ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT.parent/'v39'))
import radiation as r
c=r.c; FS=r.FS; SR=r.SR
# Transcription of niwrA/tango-arranger src/bandoneonLayout.ts, sha f56a41f9.
LEFT='Gis/Gis Ais/Ais cis/dis f/dis1 gis1/g1 E/D A/d g/ais dis/c1 f1/cis ais/c F/Fis d/G a/g c1/h e1/d1 c/f1 G/fis e/A gis/e h/a d1/cis1 fis1/e1 cis1/gis Fis/H D/E H/e g1/fis1 a1/gis1 dis1/h1 fis/f Dis/Cis C/F'
RIGHT='h3/a3 gis3/gis3 g3/fis3 f3/f3 cis1/c1 a3/g3 fis3/ais2 e3/c3 dis3/dis3 c1/d1 d1/cis1 g1/gis1 ais2/ais1 c3/c2 d3/d3 h/h e1/fis1 cis2/fis2 fis1/g1 a1/h1 c2/d2 e2/g2 a/a f1/f1 ais1/e1 gis1/a1 h1/cis2 d2/e2 gis2/a2 h2/cis3 ais/ais dis1/dis1 f2/f2 dis2/e2 fis2/gis2 a2/h2 cis3/e3 g2/dis2'
def midi(s):
 m=re.fullmatch(r'([ACDEFGHacdefgh])(is)?([1-3])?',s);return (36 if m[1].isupper() else 48)+dict(c=0,d=2,e=4,f=5,g=7,a=9,h=11)[m[1].lower()]+bool(m[2])+12*int(m[3] or 0)
def layout():
 for h,raw in [('left',LEFT),('right',RIGHT)]:
  for i,pair in enumerate(raw.split()):
   for j,d in enumerate(['pull','push']):yield h,d,i+1,midi(pair.split('/')[j])
def simulate(h,n):
 f=440*2**((n-69)/12); t=np.arange(int(1.05*FS))/FS; u=c.a.valve(t,[(.03,.13),(.36,.86)]);p=np.full_like(t,500.)
 if h=='left':
  L,W,H,P,M,_=c.b.geometry(f,'profile');rest=L*.01;rest[0]*=2;k,v0,_=c.a.calibration(); tunes=np.loadtxt(ROOT.parent/'v37/music_tuning.csv',delimiter=',',skiprows=1);scale=np.array([np.interp(n,tunes[:,0],tunes[:,j]) for j in [2,3]])
  # Include the separately calibrated lowest D2 anchor.
  anchors=np.vstack(([38,73.416,*np.loadtxt(ROOT.parent/'v37/tuning.csv',delimiter=',',skiprows=1)[0,1:],0,0],tunes));scale=np.array([np.interp(n,anchors[:,0],anchors[:,j]) for j in [2,3]])
  args=(rest,np.array([k,k]),np.array([2*v0,v0]),c.a.thresholded_drag,np.array([2.,1.]),scale);g=.35
 else:
  L,W,H,P,M=c.a.music.uniform(f,.00022);args=(np.full(2,.00025),np.zeros(2),np.zeros(2),c.a.no_extra_loss,np.ones(2),np.ones(2));g=c.b.BALANCE
 mom,x,qo,dp,flows=c.solve_with_strategy(p,u,FS,f,L,W,H,P,M,120e-6,10e-6,100e-6,*args)
 y=resample_poly(np.gradient(mom.sum(axis=0))*FS/(4*np.pi*343)+g*1.2*np.gradient(qo)*FS/(4*np.pi),1,2)
 sl=slice(int(.62*FS),int(.83*FS)); measured=[c.peak(x[j,sl],f*(j+1),FS) for j in range(2)]; cents=1200*np.log2(np.array(measured)/[f,2*f]);return y,np.array([n,f,*cents,r.rms(y[int(.03*SR):int(.25*SR)]),r.rms(y[int(.62*SR):int(.83*SR)]),np.std(x[0,sl]),np.std(x[1,sl])])
if __name__=='__main__':
 mode=sys.argv[1] if len(sys.argv)>1 else 'assemble'; rows=list(layout());cache=ROOT/'cache';cache.mkdir(exist_ok=True)
 if mode!='assemble':
  for h,n in sorted(set((h,n) for h,d,i,n in rows)):
   if h!=mode:continue
   path=cache/f'{h}_{n}.npz'
   if not path.exists():
    y,m=simulate(h,n);np.savez(path,y=y,m=m);print(h,n,m[2:4],flush=True)
 else:
  gain=float(np.genfromtxt(c.a.ROOT/'music_levels.csv',delimiter=',',names=True,dtype=None,encoding=None)['gain'][0]); metrics=[];manifest=[]; tracks={}
  for h in ['left','right']:
   for d in ['pull','push']:
    group=sorted([(n,i) for hh,dd,i,n in rows if (hh,dd)==(h,d)]);
    for art,step,start,end in [('staccato',.32,0,.32),('legato',.50,.33,1.05)]:
     track=np.zeros(round((len(group)*step+.3)*SR));
     for j,(n,i) in enumerate(group):
      with np.load(cache/f'{h}_{n}.npz') as z:y=z['y'];m=z['m']
      clip=y[round(start*SR):round(end*SR)].copy();clip[-240:]*=np.linspace(1,0,240);a=round(j*step*SR);track[a:a+len(clip)]+=clip
      manifest.append([h,d,art,i,n,round(j*step+.03,3)]);metrics.append([h,d,art,i,*m])
     tracks[f'{h}_{d}_{art}']=track
  peak=max(np.max(abs(y)) for y in tracks.values());gain=min(gain,.95/peak)
  for name,y in tracks.items():write(ROOT/f'{name}.wav',SR,(gain*y).astype('float32'))
  for name,header,data in [('manifest.csv',['hand','direction','articulation','button_index','midi','onset_s'],manifest),('metrics.csv',['hand','direction','articulation','button_index','midi','hz','lower_cents','upper_cents','tap_rms','sustain_rms','lower_displacement_sd','upper_displacement_sd'],metrics)]:
   with open(ROOT/name,'w') as f:w=csv.writer(f);w.writerow(header);w.writerows(data)
  print('gain',gain,'peak',peak,'buttons',len(rows),'tests',len(manifest))
