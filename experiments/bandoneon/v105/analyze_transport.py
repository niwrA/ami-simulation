"""Summarize completed cycles and matched early-time comparisons; no partial-cycle power estimates."""
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).parent
T=11/6407.3
cases=[('dx50_donor_s1',8),('dx50_limited_s1',8),('dx50_limited_s1',9),('dx50_blend_s1',8),('dx50_limited_s0.5',8),('dx25_donor_s1',8)]
rows=[];ph=[];data={}
for name,cy in cases:
 p=ROOT/name/f'cycle{cy}.csv'
 if not p.exists():continue
 d=pd.read_csv(p);w=d.dt.to_numpy();duration=w.sum();complete=abs(duration-T)<1e-12
 d['phase_deg']=(d.t/T-cy+1)*360
 if cy==8:data[name]=d
 vals=dict(case=name,cycle=cy,steps=len(d),fraction_period=duration/T,complete=complete,peak_speed_m_s=d.vmax.max(),max_div_s=d['div'].max(),max_pressure_closure_N_m=d.filter(regex='_closure$').abs().max().max())
 if complete:
  vals.update(force_work_mW_m=1000*np.average(d.force*d.velocity,weights=w),mean_inflow_m2_s=np.average(d.inflow,weights=w),mean_enstrophy_m2_s2=np.average(d.enstrophy,weights=w),edge_enstrophy_share=np.average(d.edge_enstrophy,weights=w)/np.average(d.enstrophy,weights=w))
  for k in ['pressure','unsteady','convection','kinetic_gradient','rotational','upwind_remainder','viscous']:
   a=d[f'center_100_{k}']+d[f'edge_100_{k}'];a=a-np.average(a,weights=w);vals[k+'_work_mW_m']=1000*np.average(a*d.velocity,weights=w)
  for start in range(0,360,45):
   mask=(d.phase_deg>=start)&(d.phase_deg<start+45)
   pp=d.center_100_pressure+d.edge_100_pressure;pp=pp-np.average(pp,weights=w)
   ph.append(dict(case=name,cycle=cy,phase_start_deg=start,downstream_work_mW_m=1000*np.sum(w[mask]*pp[mask]*d.velocity[mask])/duration,mean_enstrophy=np.average(d.enstrophy[mask],weights=w[mask])))
 rows.append(vals)
pd.DataFrame(rows).to_csv(ROOT/'comparison.csv',index=False)
pd.DataFrame(ph).to_csv(ROOT/'phase_comparison.csv',index=False)
# Compare identical physical times after scheme switch. No averaging of different partial phases.
res=[]
for name,d in data.items():
 for angle in [5,10,20,30]:
  if angle>d.phase_deg.max():continue
  res.append(dict(case=name,phase_deg=angle,force_N_m=np.interp(angle,d.phase_deg,d.force),downstream_pressure_N_m=np.interp(angle,d.phase_deg,d.center_100_pressure+d.edge_100_pressure),enstrophy=np.interp(angle,d.phase_deg,d.enstrophy),inflow_m2_s=np.interp(angle,d.phase_deg,d.inflow)))
pd.DataFrame(res).to_csv(ROOT/'early_phase_comparison.csv',index=False)
print(pd.DataFrame(rows).round(5).to_string(index=False));print(pd.DataFrame(res).round(5).to_string(index=False))
