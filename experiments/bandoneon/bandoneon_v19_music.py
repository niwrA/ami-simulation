"""Re-render v18 score with measured-literature pressure range and alternate bass geometries.
Treble, score, position, radiation balance, and room are identical between cases.
Requires v19b/c and spatial renderer with external KEMAR SOFA dataset.
"""
from pathlib import Path
import csv
import numpy as np
from scipy.signal import fftconvolve
from scipy.io.wavfile import write
import bandoneon_v19b as b
from bandoneon_v19c import solve
import bandoneon_spatial as sp
ROOT=Path(__file__).parent
FS=b.FS;SR=b.SR;N=22*SR

def uniform(pitch,h,n=16):
 f=pitch*np.array([1.,2.]);L=np.sqrt(1.875104**2/(2*np.pi*f)*h*np.sqrt(b.E/(12*b.STEEL)));W=np.full(2,.003);H=np.full((2,n),h)
 s=(np.arange(n)+.5)/n;a=1.875104;sig=(np.cosh(a)+np.cos(a))/(np.sinh(a)+np.sin(a));phi=(np.cosh(a*s)-np.cos(a*s)-sig*(np.sinh(a*s)-np.sin(a*s)))/2;P=np.tile(phi,(2,1));M=b.STEEL*W*h*L/n*np.sum(phi**2)
 return L,W,H,P,M

def main():
 with open(ROOT/'bandoneon_v18_score.csv') as f:ev=[(r['hand'],int(r['midi']),float(r['open_s']),float(r['close_s'])) for r in csv.DictReader(f)]
 t=np.arange(FS*20)/FS;p=480+60*np.sin(2*np.pi*t/2.1)
 for a in sorted(set(a for h,n,a,e in ev if e-a<.11)):
  z=t-a;p+=260*np.exp(-np.where(z<0,-z/.018,z/.04))
 p+=190*np.exp(-((t-16.95)/.19)**2);p*=1-.55*(.5-.5*np.cos(np.pi*np.clip((t-18.7)/.75,0,1)));p=np.clip(p,200,800)
 cases=['control','one_percent','two_percent']; names=['R']+cases; mono={k:np.zeros(N) for k in names}; room={k:np.zeros((N,2)) for k in names}; rows=[]
 for h,n in sorted(set((h,n) for h,n,a,e in ev)):
  intervals=[(a,e) for hh,nn,a,e in ev if (hh,nn)==(h,n)];lo=max(0,int((min(a for a,e in intervals)-.1)*FS)//2*2);hi=min(len(t),int((max(e for a,e in intervals)+.5)*FS)//2*2);ts=t[lo:hi];u=np.zeros(len(ts))
  for a,e in intervals:
   ramp=lambda start:.5-.5*np.cos(np.pi*np.clip((ts-start)/.005,0,1));u=np.maximum(u,ramp(a)*(1-ramp(e)))
  pitch=440*2**((n-69)/12);src=np.array([2+(-.27 if h=='L' else .27),2.76+((n%4)-1.5)*.018,.77+((n%5)-2)*.012]);r=np.linalg.norm(src-sp.HEAD);delay=round(r/343*SR);ir=.5*(sp.kernel(src,0,'free')+sp.kernel(src,0,'dry'));start=lo//2
  for kind in (cases if h=='L' else ['R']):
   if kind in ['R','control']:
    L,W,H,P,M=uniform(pitch,.00022 if h=='R' else .0005);rest=np.full(2,.00025)
   else:
    L,W,H,P,M,tip=b.geometry(pitch,'profile');rest=L*(.01 if kind=='one_percent' else .02)
   mom,x,qo,dp,flows=solve(p[lo:hi],u,FS,pitch,L,W,H,P,M,120e-6,10e-6,100e-6,rest)
   y=b.sound(mom,qo);assert np.isfinite(y).all() and np.isfinite(x).all();mono[kind][start+delay:start+delay+len(y)]+=y/r
   for ear in range(2):
    z=fftconvolve(y,ir[:,ear]);end=min(N,start+len(z));room[kind][start:end,ear]+=z[:end-start]
   rows.append([h,n,kind,float(np.max(abs(x))),float(np.sqrt(np.mean(y*y)))]);print(rows[-1],flush=True)
 outs={}
 for k in cases:
  outs[k+'_room']=room['R']+room[k];outs[k+'_mono']=mono['R']+mono[k];outs[k+'_bass']=mono[k]
 outs['treble']=mono['R'];gain=.85/max(np.max(abs(y)) for y in outs.values());print('gain',gain,'pressure range',p.min(),p.max(),flush=True)
 for k,y in outs.items():
  assert np.isfinite(y).all();write(ROOT/f'bandoneon_v19_music_{k}.wav',SR,(gain*y).astype(np.float32));print(k,'RMS',np.sqrt(np.mean(y*y)),'peak',np.max(abs(y))*gain,flush=True)
 with open(ROOT/'bandoneon_v19_music_metrics.csv','w') as f:w=csv.writer(f);w.writerow(['hand','midi','case','peak_displacement_m','rms_raw']);w.writerows(rows)
 with open(ROOT/'bandoneon_v19_music_mix.csv','w') as f:
  w=csv.writer(f);w.writerow(['case','bass_rms','treble_rms','bass_to_treble_db','bass_to_control_db','common_gain']);base=np.sqrt(np.mean(mono['control']**2));tr=np.sqrt(np.mean(mono['R']**2))
  for k in cases:
   a=np.sqrt(np.mean(mono[k]**2));w.writerow([k,a,tr,20*np.log10(a/tr),20*np.log10(a/base),gain])

if __name__=='__main__':main()
