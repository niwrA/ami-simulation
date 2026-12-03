"""Render a local event CSV and a shared prescribed pressure CSV using v69 C_reference.
Score-derived inputs are deliberately not committed. All audio is newly synthesized.
"""
import os,sys,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.io.wavfile import write
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'v69'));os.environ.setdefault('V69_OUT','.')
from loading_experiment import sim,GAIN,ga
FS=192000; SR=48000

def render_group(args):
 n,rows,kt,kp,N=args; yall=np.zeros(N); chunks=[]
 for e in rows:
  if chunks and e['start']-chunks[-1][-1]['end']<.35:chunks[-1].append(e)
  else:chunks.append([e])
 for ch in chunks:
  lo=max(0,round((ch[0]['start']-ch[0]['advance_ms']/1000-.08)*SR)); hi=min(N,round((ch[-1]['end']+.35)*SR));t=lo/SR+np.arange((hi-lo)*4)/FS;depth=np.zeros_like(t)
  for i,e in enumerate(ch):
   a=e['start']-e['advance_ms']/1000; z=e['end']-.012;o=e['opening_ms']/1000;r=e['release_ms']/1000
   if i+1<len(ch):z=min(z,ch[i+1]['start']-ch[i+1]['advance_ms']/1000-r-.012)
   u=.004*(.5-.5*np.cos(np.pi*np.clip((t-a)/o,0,1)))*(.5+.5*np.cos(np.pi*np.clip((t-z)/r,0,1)));depth=np.maximum(depth,u)
  y,*_=sim('right',n,np.interp(t,kt,kp),ga.area_fraction(depth,ga.Keyboard()),FS,'C_reference');yall[lo:hi]+=y
 return yall

def main():
 out=Path(os.environ['V82_OUT']);rows=pd.read_csv(os.environ['V82_EVENTS']).to_dict('records');p=pd.read_csv(os.environ['V82_PRESSURE']);N=round(float(os.environ.get('V82_DURATION','26'))*SR)
 groups={};[groups.setdefault(int(e['midi']),[]).append(e) for e in rows]
 sim('right',74,np.full(2000,500.),np.ones(2000),FS,'C_reference')
 with ProcessPoolExecutor(max_workers=4) as pool:
  for variant in [k for k in p.columns if k!='time']:
   a=sum(pool.map(render_group,[(n,g,p.time.to_numpy(),p[variant].to_numpy(),N) for n,g in groups.items()]))*GAIN
   assert np.isfinite(a).all() and abs(a).max()<1
   write(out/f'oblivion_v82_{variant}.wav',SR,a.astype(np.float32));print(variant,len(rows),abs(a).max(),float(np.std(a)),flush=True)
if __name__=='__main__':main()
