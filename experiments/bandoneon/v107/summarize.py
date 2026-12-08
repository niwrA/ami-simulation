"""Summarize controlled perturbations, energy budgets and diagnostic forced torsion."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.linalg import expm
ROOT=Path(__file__).resolve().parent
T=11/6407.3;omega=2*np.pi*6407.3;mass=7800*.003*.00022/3
configs={'donor_small':(50,1,1e-4,'shared cycle7'),'limited_small':(50,1,1e-4,'shared cycle7'),'limited_large':(50,1,.01,'shared cycle7'),'limited_half':(50,.5,1e-4,'shared cycle7'),'limited_zero':(50,1,0.,'shared cycle7'),'fine_small':(25,1,1e-4,'fine cycle8'),'matched_coarse':(50,1,1e-4,'restricted fine cycle8')}
rows=[];ph=[];tors=[]
for name,(dx,scale,amp,source) in configs.items():
 d=pd.read_csv(ROOT/name/'history.csv');end=d.period.to_numpy();dt=d.dt.to_numpy();start=end-dt/T
 assert np.max(abs(start[1:]-end[:-1]),initial=0)<1e-10
 for phase in [.125,.25,.5,.75,1,1.5,2]:
  if end[-1]>=phase-1e-10:ph.append(dict(case=name,period=phase,odd_rms_m_s=np.interp(phase,np.r_[0,end],np.r_[amp,d.odd_rms_m_s])))
 for cycle in range(1,int(round(end[-1]))+1):
  w=np.maximum(0,np.minimum(end,cycle)-np.maximum(start,cycle-1))*T
  assert abs(w.sum()-T)<1e-12
  rows.append(dict(case=name,dx_um=dx,dt_scale=scale,initial_odd_rms_m_s=amp,source=source,cycle=cycle,mean_bend_work_mW_m=1000*np.average(d.force_N_m*d.bend_velocity_m_s,weights=w),torsional_generalized_force_rms_N_m=np.sqrt(np.average(d.torsion_generalized_N_m**2,weights=w)),mean_flow_m2_s=np.average(d.flow_m2_s,weights=w),odd_rms_at_cycle_end_m_s=np.interp(cycle,end,d.odd_rms_m_s),max_div_per_s=d.div_per_s.max()))
 # Illustrative isolated strip torsional response, one-way applied force; no feedback.
 for Q in [30,100,300]:
  A=np.array([[0,1],[0,-omega/Q]],float);A[1,0]=-omega**2
  state=np.zeros(2);max_e=0.;e=[]
  # exact constant-force step using damped harmonic oscillator closed form
  alpha=omega/(2*Q);wd=np.sqrt(omega**2-alpha**2)
  for h,g in zip(dt,d.torsion_generalized_N_m):
   eq=g/(mass*omega**2);x=state[0]-eq;v=state[1];co=np.cos(wd*h);si=np.sin(wd*h);dec=np.exp(-alpha*h)
   state=np.array([eq+dec*(x*co+(v+alpha*x)/wd*si),dec*(v*co-(alpha*v+omega**2*x)/wd*si)])
   max_e=max(max_e,abs(state[0]));e.append(state[0])
  tors.append(dict(case=name,Q=Q,frequency_Hz=6407.3,mass_per_span_kg_m=mass,peak_edge_displacement_um=1e6*max_e,rms_edge_displacement_um=1e6*np.sqrt(np.average(np.array(e)**2,weights=dt))))
pd.DataFrame(rows).to_csv(ROOT/'cycle_summary.csv',index=False);pd.DataFrame(ph).to_csv(ROOT/'matched_phases.csv',index=False);pd.DataFrame(tors).to_csv(ROOT/'forced_torsion_diagnostic.csv',index=False)
rows=[]
for p in sorted(list(ROOT.glob('budget*/energy.csv'))+list(ROOT.glob('*/flux_split.csv'))):
 d=pd.read_csv(p); cols=[k for k in d if k.endswith('_J_m') and k not in ['E_before_J_m','E_after_J_m']];row=dict(case=p.parent.name,first_period_start=d.period.iloc[0]-d.dt.iloc[0]/T,last_period_end=d.period.iloc[-1],initial_energy_J_m=d.E_before_J_m.iloc[0],final_energy_J_m=d.E_after_J_m.iloc[-1],max_abs_closure_J_m=d.total_closure_J_m.abs().max());row.update({k:d[k].sum() for k in cols});rows.append(row)
pd.DataFrame(rows).to_csv(ROOT/'energy_summary.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(tors).query('Q==100').to_string(index=False))
