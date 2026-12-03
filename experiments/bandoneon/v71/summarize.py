"""Rebuild cycle work from full saved histories, independent of incremental CSVs."""
import re,sys
from pathlib import Path
import numpy as np,pandas as pd
p=Path(sys.argv[1]); FT=6407.3; rows=[]
for f in sorted(p.glob('dx*_history.npz')):
 m=re.fullmatch(r'dx(\d+)_p(\d+)_b(\d+)_e(\d+)_ph(\d+)_dt([\d.]+)_history.npz',f.name); assert m
 dx,dp,b,e,ph=map(int,m.groups()[:5]);scale=float(m[6]);z=np.load(f);h=z['history'];cycles=np.floor(h[:,0]*FT).astype(int)+1
 assert len(np.unique(cycles))==22
 for c in range(1,23):
  a=h[cycles==c];F,G,M,J=a[:,6:10].T;Gc=G+np.gradient(J,a[:,0]);Fc=F+np.gradient(M,a[:,0]);w=a[:,1]
  rows.append(dict(dx_um=dx,pressure_Pa=dp,bend_peak_um=b,edge_peak_um=e,phase_deg=ph,dt_scale=scale,cycle=c,bend_period=(c-1)//11+1,phase_mid_deg=((c-.5)*360/11)%360,cells=int(z['fluid'].sum()),steps=len(a),torsion_raw_uJ_m=np.sum(G*a[:,3]*w)*1e6,torsion_corrected_uJ_m=np.sum(Gc*a[:,3]*w)*1e6,bend_corrected_uJ_m=np.sum(Fc*a[:,5]*w)*1e6,torque_rms_N_m=np.sqrt(np.average(G**2,weights=w)),slip_m_s=np.average(a[:,10],weights=w),inflow_m2_s=np.average(a[:,11],weights=w),max_div_per_s=a[:,12].max()))
d=pd.DataFrame(rows);d.to_csv(p/'cycles_verified.csv',index=False)
keys=['dx_um','pressure_Pa','bend_peak_um','edge_peak_um','phase_deg','dt_scale','bend_period'];s=d.groupby(keys,as_index=False).agg(torsion_mean=('torsion_corrected_uJ_m','mean'),torsion_raw_mean=('torsion_raw_uJ_m','mean'),torsion_min=('torsion_corrected_uJ_m','min'),torsion_max=('torsion_corrected_uJ_m','max'),bend_total=('bend_corrected_uJ_m','sum'),torque_max=('torque_rms_N_m','max'),div_max=('max_div_per_s','max'))
s.to_csv(p/'period_summary.csv',index=False);print(s[s.bend_period==2].round(5).to_string(index=False));print('Phase windows:');print(d[(d.dx_um==50)&(d.pressure_Pa==800)&(d.bend_period==2)][['phase_mid_deg','torsion_corrected_uJ_m']].round(4).to_string(index=False))
