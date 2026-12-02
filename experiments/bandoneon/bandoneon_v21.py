"""Prescribed-motion audit of v19b aerodynamic closure, not CFD. Other reed held at rest."""
import numpy as np, csv, inspect
from pathlib import Path
from numba import njit
import bandoneon_v19b as b
ROOT=Path(__file__).parent
src=inspect.getsource(b.solve.py_func)
src=src.replace('gap_tip,rest):','gap_tip,rest,active,amp):').replace('rest+x[r]','rest[r]+x[r]')
src=src.replace('for i in range(len(p)):', '''wp=np.zeros(len(p)); wj=wp.copy(); wd=wp.copy(); power=wp.copy()
    for i in range(len(p)):
        x[active]=amp*np.sin(2*np.pi*f[active]*i*dt)
        v[active]=amp*2*np.pi*f[active]*np.cos(2*np.pi*f[active]*i*dt)''')
src=src.replace('v[r]=(v[r]+dt*(force-area[r]*pressure-k[r]*x[r])/M[r])/(1+dt*c[r]/M[r]);x[r]+=dt*v[r];','''if r==active:
                wp[i]=-area[r]*pressure*v[r]; wj[i]=force*v[r]; wd[i]=c[r]*v[r]**2
            ''').replace('out[i]=qo;dp[i]=pressure','out[i]=qo;dp[i]=pressure;power[i]=p[i]*qi').replace('return mom,xx,out,dp,flows','return wp,wj,wd,power,flows,dp')
exec(src)
def main():
 rows=[]
 for pitch in [73.416,146.832]:
  L,W,H,P,M,tip=b.geometry(pitch,'profile')
  for active in [0,1]:
   f=pitch*2**active
   for pressure in [200,500,800]:
    for fs in [96000,192000]:
     n=int(36*fs/f); start=int(24*fs/f); p=np.full(n,float(pressure)); u=np.ones(n)
     for mm in [.05,.1,.25,.5,1,2,3,4,6]:
      wp,wj,wd,power,flow,dp=solve(p,u,fs,pitch,L,W,H,P,M,120e-6,10e-6,100e-6,L*.01,active,mm*.001)
      s=slice(start,None); a,j,d,e=[np.mean(z[s])/f*1e6 for z in [wp,wj,wd,power]]
      rows.append([pitch,active,f,pressure,fs,mm,a,j,d,a+j-d,e,np.mean(flow[:,s].sum(axis=0))*1000,np.std(flow[active,s])*1000]); assert np.isfinite(rows[-1]).all()
 with open(ROOT/'bandoneon_v21_work.csv','w') as o:
  w=csv.writer(o);w.writerow(['base_hz','reed','hz','pa','fs','amplitude_mm','pressure_work_uJ','jet_work_uJ','loss_uJ','net_work_uJ','supply_work_uJ','mean_flow_L_s','reed_ac_flow_L_s']);w.writerows(rows)
 print(len(rows), 'runs')
if __name__=='__main__':main()
