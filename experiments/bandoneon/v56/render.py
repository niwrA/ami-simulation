from pathlib import Path
import sys,csv
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from numba import njit
ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT.parent/'v44'))
import sweep
import geometry as g
src=(ROOT.parent/'v37/tuned_kernel.py').read_text().replace('shape,tuning):','shape,tuning,gap_root,gap_end,ratios,active,split):').replace('np.array([pitch,2*pitch])*tuning','pitch*ratios*tuning').replace('area[r]=W[r]*dx[r]*np.sum(P[r])','area[r]=active[r]*W[r]*dx[r]*np.sum(P[r])').replace('q=np.zeros((2,n))','q=np.zeros((2,n+1))').replace('for r in range(2):\n            force','for r in range(2):\n            if active[r]==0:continue\n            force').replace('gap=35e-6+(gap_tip-35e-6)*s[j]','gap=gap_root+(gap_tip-gap_root)*s[j]').replace('if j==n-1:gap=(width*gap+w*150e-6)/(width+w);width+=w','if j==n-1 and not split:gap=(width*gap+w*gap_end)/(width+w);width+=w')
src=src.replace('force-=.32*w*dx[r]*phi*.5*rho*jet*abs(jet);momentum+=rho*q[r,j]*abs(jet);fr+=q[r,j]', '''force-=.32*w*dx[r]*phi*.5*rho*jet*abs(jet)*(width/(width+w) if split and j==n-1 else 1.);momentum+=rho*q[r,j]*abs(jet);fr+=q[r,j]
                if split and j==n-1:
                    ze=x[r]+rest[r];ov=max(0.,min(0.,ze+h)-max(-.0025,ze));sep=max(0.,ze,-.0025-ze-h);ge=np.sqrt(gap_end**2+sep**2);ae=w*ge;ie=rho*.004/ae;re=12*mu*max(gap_end,ov)/(w*ge**3);ke=rho/(2*(cd*ae)**2)
                    zz=q[r,n]+dt*pressure/ie;li=1+dt*re/ie;qu=dt*ke/ie;q[r,n]=2*zz/(li+np.sqrt(li*li+4*qu*abs(zz)))
                    je=q[r,n]/(cd*ae);force-=.32*w*dx[r]*phi*.5*rho*je*abs(je)*w/(width+w);momentum+=rho*q[r,n]*abs(je);fr+=q[r,n]''')
exec(src)
FS=192000; SR=48000; GAIN=1.4052506140398087

def run(n,split=False,ratio=2.,single=False,tuning=(1.,1.),pressure=500.,seconds=1.05,articulation=True):
 f=440*2**((n-69)/12);L,W,H,P,M=g.c.a.music.uniform(f,.00022)
 if ratio!=2:
  geom=g.c.a.music.uniform(f*ratio/2,.00022)
  for a,b in zip((L,W,H,P,M),geom):a[1]=b[1]
 rest=np.clip(.01*L,60e-6,250e-6);t=np.arange(round(seconds*FS))/FS;u=g.c.a.valve(t,[(.03,.13),(.36,.86)] if articulation else [(.03,seconds-.04)])
 mom,x,qo,dp,flows=solve_with_strategy(np.full_like(t,float(pressure)),u,FS,f,L,W,H,P,M,120e-6,10e-6,40e-6,rest,np.zeros(2),np.zeros(2),g.c.a.no_extra_loss,np.ones(2),np.array(tuning),25e-6,75e-6,np.array([1.,ratio]),np.array([1.,0. if single else 1.]),split)
 y=resample_poly(np.gradient(mom.sum(axis=0))*FS/(4*np.pi*343)+g.c.b.BALANCE*1.2*np.gradient(qo)*FS/(4*np.pi),1,4)
 a,b=(.62,.83) if articulation else (seconds-.16,seconds-.05);sl=slice(int(a*FS),int(b*FS));sd=np.std(x[:,sl],axis=1);hz=np.full(2,np.nan)
 for r in range(2):
  if sd[r]>1e-7:hz[r]=g.c.peak(x[r,sl],f*(1 if r==0 else ratio),FS)
 cents=1200*np.log2(hz/(f*np.array([1.,ratio])));ys=y[int(a*SR):int(b*SR)];rms=np.sqrt(np.mean(ys**2));tap=np.sqrt(np.mean(y[1440:12000]**2))
 return y, [n,split,ratio,single,pressure,*tuning,*sd,*hz,*cents,tap,rms]
HEADER=['midi','split','ratio','single','pressure','tune0','tune1','sd0','sd1','hz0','hz1','cents0','cents1','tap_rms','sustain_rms']
if __name__=='__main__':
 y0,_=sweep.run(81,1,1,1,seconds=1.05,articulation=True);y1,_=run(81); print('baseline error',np.max(abs(y0-y1)),flush=True);assert np.max(abs(y0-y1))<1e-10
 rows=[];clips={k:[] for k in ('reference','separate','tuned','single','unison')}
 for n in [66,72,81,84,88,92,95]:
  for k,sp,ra,si in [('reference',False,2.,False),('separate',True,2.,False),('tuned',True,2.,False),('single',True,2.,True),('unison',True,1.,False)]:
   tune=np.ones(2)
   if k=='tuned':
    for i in range(3):
     _,m=run(n,sp,ra,si,tune);c=np.array(m[11:13]);good=np.isfinite(c);tune[good]*=2**(-c[good]/1200);tune=np.clip(tune,.92,1.08)
     if not good.any() or np.nanmax(abs(c))<1:break
   y,m=run(n,sp,ra,si,tune);rows.append([k,*m]);clips[k].append(np.pad(y,(0,SR*3//2-len(y))));print(k,n,m[7:],flush=True)
   with open(ROOT/'metrics.csv','w') as f:w=csv.writer(f);w.writerow(['case',*HEADER]);w.writerows(rows)
 for k,v in clips.items():
  y=np.concatenate(v)*GAIN;assert np.max(abs(y))<1;write(ROOT/f'{k}.wav',SR,y.astype('float32'))
