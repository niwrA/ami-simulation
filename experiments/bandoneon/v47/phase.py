"""Recompute phase projections from local raw v46/v47 cycle histories."""
import numpy as np,csv
from pathlib import Path
r=Path(__file__).resolve().parent; old=r.parent/'v46';paths=[old/'f3520_dx50_g100_w2_t0.22_o75_a20_p500_cycle3.npz',old/'f3520_dx25_g100_w2_t0.22_o75_a20_p500_cycle3.npz',r/'dx25_dt0.5_p500_banded_cycle2.npz',r/'dx12.5_dt1_p500_banded_cycle1.npz'];rows=[]
for label,p in zip(['50um','25um','25um_half_dt','12.5um_warm_start'],paths):
 a=np.load(p)['history'];dt=a[:,1];v=-a[:,3];F=2*(a[:,4]+np.gradient(a[:,5],a[:,0]));phi=2*np.pi*3520*a[:,0];T=dt.sum();fv=-2*np.sum(F*np.cos(phi)*dt)/T;fx=2*np.sum(F*np.sin(phi)*dt)/T;work=np.sum(v*F*dt)*1e6;rows.append([label,len(a),work,fv,fx,np.hypot(fv,fx),np.degrees(np.arctan2(fv,fx)),np.average(a[:,6],weights=dt)])
with (r/'phase.csv').open('w') as f:w=csv.writer(f);w.writerow(['case','steps','work_uJ_m','force_in_velocity_phase_N_m','force_in_sin_displacement_phase_N_m','first_harmonic_force_amplitude_N_m','angle_from_sin_displacement_deg','slip_m_s']);w.writerows(rows)
