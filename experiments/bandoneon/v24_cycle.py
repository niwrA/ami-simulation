from bandoneon_v24 import Coupled
from bandoneon_v23 import RHO,NU
import numpy as np,csv,time
from pathlib import Path
ROOT=Path(__file__).parent
# Explicitly diagnostic force estimate: reaction plus fictitious fluid momentum correction.
# Mask transport and interface traction convergence remain unverified.
with open(ROOT/'bandoneon_v24_cycles.csv','w') as f:
 wri=csv.writer(f);wri.writerow(['pressure_pa','eta_us','cycle','reaction_work_uJ_m','momentum_corrected_work_uJ_m','mean_slip_m_s','mean_inflow_m2_s','steps','elapsed_s'])
 for dp,eta in [(0,.0125e-6),(500,.05e-6),(500,.0125e-6)]:
  h=50e-6;s=Coupled(h,dp);A=.00025;freq=147;T=1/freq;omega=2*np.pi*freq;t=0;hist=[];step=0;start=time.time()
  # One full cycle with a known startup transient; no periodicity claim.
  while t<T:
   dt=min(.32*h/max(abs(s.u).max(),abs(s.v).max(),1),.18*h*h/NU,T-t);tm=t+dt/2;z=A*np.sin(omega*tm);vel=A*omega*np.cos(omega*tm)
   r,m,slip=s.advance(dt,z,vel,eta);hist.append([tm,dt,z,vel,r,m,slip,h*s.v[0].sum()]);t+=dt;step+=1
  a=np.array(hist); work=np.sum(-a[:,3]*a[:,4]*a[:,1]); corrected=work+np.sum(-a[:,3]*np.gradient(a[:,5],a[:,0])*a[:,1]);row=[dp,eta*1e6,1,work*1e6,corrected*1e6,np.average(a[:,6],weights=a[:,1]),np.average(a[:,7],weights=a[:,1]),step,time.time()-start];wri.writerow(row);f.flush();print(row,flush=True);np.savez_compressed(ROOT/f'v24_cycle_{dp}_{eta*1e6:g}.npz',history=a)
