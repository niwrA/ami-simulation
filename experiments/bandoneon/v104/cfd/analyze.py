"""Matched physical-distance pressure probes, complex H1 and phase work.
Work is per axial metre. Probe estimates are not additive to force budget.
"""
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).parent
probe=[]; phase=[]; harmonic=[]; cycles=[]
for folder,h in [('coarse',100),('fine',50)]:
    p=root/folder/f'dx{h}_p800_s1'
    d=pd.read_csv(str(p)+'_history.csv'); sm=pd.read_csv(str(p)+'_summary.csv'); sm['grid_um']=h; cycles.append(sm)
    t=d.t.to_numpy(); dt=d.dt.to_numpy(); v=d.velocity.to_numpy(); T=dt.sum(); f=6407.3/11; angle=2*np.pi*f*t; deg=np.rad2deg(angle)%360
    def work(a):return float(1000*np.sum(a*v*dt)/T)
    for distance in (100,200,300):
        suffix=f'_{distance//h}h'
        u=d['up_center'+suffix]+d['up_edge'+suffix]; dn=d['down_center'+suffix]+d['down_edge'+suffix]; edge=d['down_edge'+suffix]
        probe.append(dict(grid_um=h,distance_um=distance,cycle=int(sm.cycle.iloc[-1]),up_mW_m=work(u),down_mW_m=work(dn),down_edge_mW_m=work(edge),down_up_ratio=work(dn)/work(u),down_edge_share_pct=100*work(edge)/work(dn)))
        components={'force':d.force,'pressure_budget':d.pressure,'fractional_penalty':d.fractional_penalty,'up':u,'down':dn,'down_edge':edge,'down_center':d['down_center'+suffix]}
        for name,a in components.items():
            a=np.asarray(a); a=a-np.average(a,weights=dt); z=2*np.sum(a*np.exp(-1j*angle)*dt)/T
            harmonic.append(dict(grid_um=h,distance_um=distance,component=name,H1_real_N_m=z.real,H1_imag_N_m=z.imag,H1_amplitude_N_m=abs(z),H1_phase_relative_velocity_deg=np.angle(z,deg=True),power_mW_m=work(a)))
            for lo in range(0,360,45):
                k=(deg>=lo)&(deg<lo+45)
                phase.append(dict(grid_um=h,distance_um=distance,component=name,phase_start_deg=lo,power_contribution_mW_m=1000*np.sum(a[k]*v[k]*dt[k])/T))
pd.DataFrame(probe).to_csv(root/'matched_probes.csv',index=False)
pd.DataFrame(phase).to_csv(root/'phase_work.csv',index=False)
pd.DataFrame(harmonic).to_csv(root/'harmonics.csv',index=False)
pd.concat(cycles,ignore_index=True).to_csv(root/'cycles.csv',index=False)
print(pd.DataFrame(probe).round(5).to_string(index=False))
a=pd.DataFrame(harmonic);print(a[a.distance_um==100].round(5).to_string(index=False))
b=pd.DataFrame(phase);print(b[(b.distance_um==100)&(b.component.isin(['up','down','force']))].pivot(index='phase_start_deg',columns=['grid_um','component'],values='power_contribution_mW_m').round(4).to_string())
