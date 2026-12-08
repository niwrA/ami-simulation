"""Pressure and axial validation for reciprocal model, archived CFD only for axial sweep."""
from pathlib import Path
import pandas as pd,numpy as np
from reciprocal import run,OMEGA
out=Path(__file__).parent
ref=pd.read_csv(out/'cfd_reference.csv');amp=200e-6*ref.B1.iloc[0]
rows=[]
for pressure in [0.,100.,200.,350.,500.,650.,800.]:
    for topo in ['diagonal','plenum']:
        r,t,d=run(amp,n=2048,pressure=pressure,topology=topo);rows.append(r)
        print(pressure,topo,r['work_W_m'],r['mean_residual_W_m'],flush=True)
pd.DataFrame(rows).to_csv(out/'pressure_audit.csv',index=False)
assert all(r['work_W_m']<=0 for r in rows if r['pressure_Pa']==0)
ax=pd.read_csv(out/'axial_cfd_reference.csv');rs=[]
for i,g in ax.groupby('strip'):
    h=g[g.harmonic==1].iloc[0];h0=g[g.harmonic==0].iloc[0];amp=200e-6*h.B1
    r,_,_=run(amp,n=2048);r.update(strip=i,s=h.s,B1=h.B1,cfd_work_W_m=amp*OMEGA/2*h.force_real_N_m,cfd_force_mean_N_m=h0.force_real_N_m,cfd_F1_re=h.force_real_N_m,cfd_F1_im=h.force_imag_N_m,cfd_Q1_re=h.flow_real_m2_s,cfd_Q1_im=h.flow_imag_m2_s)
    rs.append(r)
pd.DataFrame(rs).to_csv(out/'axial_audit.csv',index=False)
