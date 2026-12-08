"""Analyze plane flux and its first 24 harmonic projections (not audio)."""
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent
rows=[];harm=[];sumrows=[]
for p in (500,800):
    ds={c:pd.read_csv(ROOT/f'planes_p{p}_{c}/history.csv') for c in ('control','seeded')}
    for c,d in ds.items():
        assert d.t.is_monotonic_increasing and d.t.is_unique and np.isfinite(d).all().all() and abs(d.period.iloc[-1]-1)<1e-8
        w=d.dt.to_numpy();sumrows.append(dict(pressure_Pa=p,case=c,cycle=3,odd_end_m_s=d.odd_rms_m_s.iloc[-1],mean_bend_work_mW_m=1000*np.average(d.force_N_m*d.bend_velocity_m_s,weights=w),torsion_rms_N_m=np.sqrt(np.average(d.torsion_generalized_N_m**2,weights=w)),mean_inlet_m2_s=np.average(d.inlet_m2_s,weights=w)))
    a,b=ds['control'],ds['seeded'];valid=(b.period>=a.period.iloc[0])&(b.period<=a.period.iloc[-1]);w=b.dt[valid];
    for j in ('inlet_m2_s','force_N_m'):
        y=np.interp(b.period[valid],a.period,a[j]);z=b[j][valid];sumrows[-1][j+'_relative_ac_difference_pct']=100*np.sqrt(np.average((z-y)**2,weights=w))/max(np.sqrt(np.average((y-np.average(y,weights=w))**2,weights=w)),1e-300)
    for y_um in (200,500,1000,2000,2600,3500):
        j=round((y_um*1e-6+.0015)/50e-6);r=dict(pressure_Pa=p,y_um=y_um)
        for c,d in ds.items():
            col=f'momentum_{y_um}um_N_m';w=d.dt.to_numpy();s=d[col].to_numpy();phi=2*np.pi*(d.period.to_numpy()-.5*w/w.sum());H=np.arange(1,25)
            with np.load(ROOT/f'p{p}_dx50_fluxlimited/{c}.npz') as cp:v=cp['v'][j].copy()
            if c=='control':v=.5*(v+v[::-1])
            s0=1.2*50e-6*np.sum(v**2);diff=np.diff(np.r_[s0,s]);z=2*np.exp(-1j*H[:,None]*phi)@diff/(2*np.pi)
            r[c+'_mean_N_m']=np.average(s,weights=w);r[c+'_ac_rms_N_m']=np.sqrt(np.average((s-r[c+'_mean_N_m'])**2,weights=w));r[c+'_derivative_h8_24_pct']=100*np.sum(abs(z[7:])**2)/max(np.sum(abs(z)**2),1e-300)
            r[c+'_left_right_imbalance_rms_pct_of_mean']=100*np.sqrt(np.average(d[f'left_minus_right_{y_um}um_N_m']**2,weights=w))/r[c+'_mean_N_m']
            for k,zz in zip(H,z):harm.append(dict(pressure_Pa=p,y_um=y_um,case=c,harmonic=k,derivative_complex_re=zz.real,derivative_complex_im=zz.imag))
        w=b.dt[valid];s=np.interp(b.period[valid],a.period,a[col]);r['relative_ac_difference_pct']=100*np.sqrt(np.average((b[col][valid]-s)**2,weights=w))/max(np.sqrt(np.average((s-np.average(s,weights=w))**2,weights=w)),1e-300)
        rows.append(r)
for name,records in [('plane_summary',rows),('plane_harmonics',harm),('third_cycle_summary',sumrows)]:pd.DataFrame(records).to_csv(ROOT/f'{name}.csv',index=False)
print(pd.DataFrame(rows).round(5).to_string(index=False));print(pd.DataFrame(sumrows).round(6).to_string(index=False))
