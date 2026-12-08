"""Full-cycle penalty sensitivity, common initial field, no fitted coefficients."""
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parent
rows=[];energy=[];H=np.arange(1,25)
for e in [.5,1,2]:
 path=ROOT/f'dx50_seeded_eta{e:g}';d=pd.read_csv(path/'history.csv');w=d.dt.to_numpy();a=d.period.to_numpy();assert abs(a[-1]-1)<1e-8 and d.t.is_monotonic_increasing and d.t.is_unique and np.isfinite(d).all().all()
 with np.load(path/'initial.npz') as z:init=z['plane']
 r=dict(eta_scale=e,steps=len(d),mean_bend_work_mW_m=1000*np.average(d.force_N_m*d.bend_velocity_m_s,weights=w),slip_max_m_s=d.slip_m_s.max(),odd_end_m_s=d.odd_rms_m_s.iloc[-1],odd_rms_over_cycle_m_s=np.sqrt(np.average(d.odd_rms_m_s**2,weights=w)),mean_inlet_m2_s=np.average(d.inlet_m2_s,weights=w),max_budget_res_N_m=max(abs(d[f'{a}_{b}_residual_N_m']).max() for a,b in [(200,1000),(1000,2000)]));rows.append(r)
 for i,y in enumerate([200,500,1000,2000,2600,3500]):
  row=dict(eta_scale=e,y_um=y)
  for name,signal,s0 in [('momentum',d[f'momentum_{y}um_N_m'],init[i]),('combined',d[f'momentum_{y}um_N_m']+d[f'pressure_{y}um_N_m'],init[i]+init[i+12])]:
   z=2*np.exp(-1j*H[:,None]*2*np.pi*(a-.5*w/w.sum()))@np.diff(np.r_[s0,signal])/(2*np.pi);row[name+'_H8_24_energy']=np.sum(abs(z[7:])**2)
  energy.append(row)
pd.DataFrame(rows).to_csv(ROOT/'penalty_summary.csv',index=False);d=pd.DataFrame(energy)
for col in ['momentum','combined']:
 base=d[d.eta_scale==1].set_index('y_um')[col+'_H8_24_energy'];d[col+'_H8_24_change_dB']=10*np.log10(d[col+'_H8_24_energy']/d.y_um.map(base))
d.to_csv(ROOT/'penalty_source.csv',index=False)
