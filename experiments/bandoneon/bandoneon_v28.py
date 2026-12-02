"""Prescribed-motion transverse half-section CFD, resumable in wall-clock chunks.
Uses v27 geometry and v26 projection solver; reports full mirrored width.
Not a longitudinally integrated reed force or validated 3-D solution.
"""
from pathlib import Path
import numpy as np
import csv, time, argparse, os
from bandoneon_v27_wide import Wide
from bandoneon_v22_projection import NU
ROOT=Path(__file__).parent
HEADER=['amplitude_mm','pressure_pa','dx_um','eta_us','cycle','full_reaction_work_uJ_m','full_corrected_work_uJ_m','full_mean_flow_m2_s','full_alternating_flow_rms_m2_s','mean_slip_m_s','steps']

def atomic_npz(path, **data):
 tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**data);os.replace(tmp,path)

def measure(a,amp,dp,dx,eta,c):
 v=-a[:,3];dt=a[:,1];q=np.average(a[:,7],weights=dt)
 work=np.sum(v*a[:,4]*dt);corr=np.sum(v*np.gradient(a[:,5],a[:,0])*dt)
 return [amp,dp,dx,eta,c,2e6*work,2e6*(work+corr),2*q,2*np.sqrt(np.average((a[:,7]-q)**2,weights=dt)),np.average(a[:,6],weights=dt),len(a)]

def run(amp=.25,dp=500.,dx=50.,eta=.0125,cycles=3,seconds=12.,startup=False):
 h=dx*1e-6;s=Wide(h,dp);A=amp*1e-3;w=2*np.pi*147;T=1/147;t=0.;c=1;hist=[]
 name=f'v28_{amp:g}mm_{dp:g}Pa_{dx:g}um_{eta:g}us';state=ROOT/(name+'_state.npz');path=ROOT/(name+'.csv')
 if state.exists():
  with np.load(state) as st:
   s.u=st['u'];s.v=st['v'];s.p=st['p'];t=float(st['t']);c=int(st['cycle']);hist=st['history'].tolist()
 elif startup:
  assert (amp,dp,dx,eta)==(.25,500.,50.,.0125)
  with np.load(ROOT/'v27_Wide_startup.npz') as st:
   s.u=st['u'];s.v=st['v'];s.p=st['p'];t=.0005;hist=st['history'].tolist()
 start=time.monotonic();steps=0
 while c<=cycles and time.monotonic()-start<seconds:
  end=c*T;dt=min(.32*h/max(abs(s.u).max(),abs(s.v).max(),1),.18*h*h/NU,end-t);tm=t+dt/2;z=A*np.sin(w*tm);vel=A*w*np.cos(w*tm)
  r,m,slip=s.advance(dt,z,vel,eta*1e-6);hist.append([tm,dt,z,vel,r,m,slip,h*s.v[0].sum()]);t+=dt;steps+=1
  if not np.isfinite(r):raise RuntimeError('nonfinite force')
  if t>=end-1e-14:
   a=np.array(hist);row=measure(a,amp,dp,dx,eta,c);print('cycle',row,flush=True)
   atomic_npz(ROOT/(name+f'_cycle{c}.npz'),history=a)
   rows=[]
   if path.exists():
    with path.open() as f:rows=list(csv.reader(f))[1:]
   rows=[r for r in rows if int(r[4])!=c]
   with path.open('w') as f:
    cw=csv.writer(f);cw.writerow(HEADER);cw.writerows(rows);cw.writerow(row)
   c+=1;hist=[]
 atomic_npz(state,u=s.u,v=s.v,p=s.p,t=t,cycle=c,history=np.array(hist).reshape(-1,8))
 print(f'{name}: t={1000*t:.4f} ms, next cycle={c}, {steps} steps in {time.monotonic()-start:.2f} s',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--amp',type=float,default=.25);p.add_argument('--dp',type=float,default=500);p.add_argument('--dx',type=float,default=50);p.add_argument('--eta',type=float,default=.0125);p.add_argument('--cycles',type=int,default=3);p.add_argument('--seconds',type=float,default=12);p.add_argument('--startup',action='store_true');run(**vars(p.parse_args()))
