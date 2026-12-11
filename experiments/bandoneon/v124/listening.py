"""Make level-comparable dry and illustrative stereo-room listening copies.
No measured room response; the same deterministic impulse responses are used for each model.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.signal import fftconvolve
from scipy.io.wavfile import read,write
CASES=['C_D2_only','C_base','B_parallel','C_valve']
SR=48000

def response(side,channel):
 rng=np.random.default_rng(8731+side*2+channel)
 t=np.arange(round(1.45*SR))/SR
 h=np.zeros_like(t)
 h[0]=1. if side==channel else .72
 for k,(delay,gain) in enumerate([(0.017,.14),(.034,.12),(.061,.08)]):
  h[round((delay+.002*(side!=channel))*SR)]=gain*(1. if (k+side+channel)%2==0 else -.8)
 z=rng.normal(size=len(t))*np.exp(-np.log(1000)*t/1.2)*np.minimum(1,np.maximum(0,(t-.045)/.020))
 h+=.30*z/np.linalg.norm(z)
 return h

def main():
 p=argparse.ArgumentParser();p.add_argument('renders',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 dry=[];wet=[]
 for name in CASES:
  sr,x=read(a.renders/f'{name}.wav');assert sr==SR
  stems=[read(a.renders/f'{name}_{h}.wav')[1].astype(float) for h in ('left','right')]
  np.testing.assert_allclose(sum(stems),x,atol=2e-7,rtol=0.)
  dry.append(np.column_stack([x,x]))
  wet.append(np.column_stack([sum(fftconvolve(stems[side],response(side,ch)) for side in range(2)) for ch in range(2)]))
 peak=max(np.max(abs(y)) for y in dry+wet);gain=min(20.,.90/peak)
 # Common linear gain only; all cases and both conditions retain their relative levels.
 def pcm(x):return np.rint(np.clip(x*gain,-1,1)*32767).astype(np.int16)
 def series(xs):
  clips=[]
  for y in xs:clips.extend([y,np.zeros((int(.65*SR),2))])
  return np.concatenate(clips[:-1],axis=0)
 for mode,xs in [('dry',dry),('room',wet)]:
  write(a.out/f'{mode}_comparison.wav',SR,pcm(series(xs)))
  for name,y in zip(CASES,xs):write(a.out/f'{name}_{mode}.wav',SR,pcm(y))
 (a.out/'listening.json').write_text(json.dumps(dict(order=CASES,common_linear_gain=float(gain),common_gain_db=float(20*np.log10(gain)),room='synthetic shared stereo IR; nominal 1.2 s amplitude-decay RT60; not fitted',dry_clip_seconds=len(dry[0])/SR,room_clip_seconds=len(wet[0])/SR,gap_seconds=.65,peak_before_gain=float(peak)),indent=2))
if __name__=='__main__':main()
