"""Audit cycle work, first harmonic force projection and wall-slip history."""
import csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent

def audit():
    groups={'limited_dt1':ROOT/'reference'/'limited_dx25_dt1','limited_dt0.5':ROOT/'limited_dx25_dt0.5','upwind_dt1':ROOT/'upwind_dx25_dt1'}
    rows=[]
    for label,prefix in groups.items():
        for c in range(1,5):
            a=np.load(f'{prefix}_cycle{c}.npz')['history'];t,dt,v,r,m,slip,q,vmax=a.T
            force=-(r+np.gradient(m,t));w=np.sum(force*v*dt)*1e9
            raw=-np.sum(r*v*dt)*1e9;corr=w-raw
            # Positive coordinate corresponds to increasing elevation. Projection uses time weights.
            f_v=np.sum(force*v*dt)/np.sum(v*v*dt)*(20e-6*2*np.pi*3520)
            f_x=np.sum(force*np.sin(2*np.pi*3520*t)*dt)/np.sum(np.sin(2*np.pi*3520*t)**2*dt)
            rows.append([label,c,w,raw,corr,f_v,f_x,np.average(slip,weights=dt),vmax.max(),(t[vmax.argmax()]*3520)%1,len(a)])
    with (ROOT/'force_phase_audit.csv').open('w') as f:
        wr=csv.writer(f);wr.writerow(['strategy','cycle','work_nJ','raw_work_nJ','momentum_correction_nJ','force_in_velocity_phase_N','force_in_displacement_phase_N','mean_slip_m_s','peak_velocity_m_s','phase_at_peak_velocity_cycles','steps']);wr.writerows(rows)
    for r in rows:print(r)
if __name__=='__main__':audit()
