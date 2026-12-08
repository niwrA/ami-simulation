"""Matched-phase diagnostics. Flow derivatives are compact-source proxies,
not calibrated radiated pressure. Fourier integration of flow derivative
uses the endpoint correction for nonperiodic histories.
"""
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parent
rows=[];harm=[];phases=[]
for p in (0,200,500,800):
    folder=ROOT/f'p{p}_dx50_fluxlimited'
    data={c:pd.read_csv(folder/f'{c}.csv') for c in ('control','seeded')}
    for c,d in data.items():
        assert d.t.is_monotonic_increasing and d.t.is_unique and np.isfinite(d).all().all()
    count=min(int(round(d.period.iloc[-1])) for d in data.values())
    for cycle in range(count):
        pairs={c:d[(d.period>cycle+1e-10)&(d.period<=cycle+1+1e-10)].copy() for c,d in data.items()}
        for c,d in pairs.items():
            dt=d.dt.to_numpy(); phi=(d.period.to_numpy()-cycle-.5*dt/dt.sum())*2*np.pi
            row={'pressure_Pa':p,'cycle':cycle+1,'case':c,'steps':len(d),'end_odd_m_s':d.odd_rms_m_s.iloc[-1],'mean_work_mW_m':1000*np.average(d.force_N_m*d.bend_velocity_m_s,weights=dt),'torsion_rms_N_m':np.sqrt(np.average(d.torsion_generalized_N_m**2,weights=dt)),'mean_inlet_m2_s':np.average(d.inlet_m2_s,weights=dt),'max_div_per_s':d.div_per_s.max()}
            for name in ('inlet_m2_s','outlet_m2_s'):
                y=d[name].to_numpy();H=np.arange(1,25);z=2*np.exp(-1j*H[:,None]*phi)@(y*dt)/dt.sum(); derivative=abs(z)*H
                # Flux values are end-of-step samples. Use the exact initial
                # boundary flux from the conditioned checkpoint; the compact
                # initial disturbance is zero at both reservoir faces.
                previous=data[c][data[c].period<=cycle+1e-10]
                if len(previous):y0=float(previous[name].iloc[-1])
                else:
                    with np.load(folder/'conditioned.npz') as cp:y0=50e-6*cp['v'][0 if name=='inlet_m2_s' else -1].sum()
                phase_mid=2*np.pi*(d.period.to_numpy()-cycle-.5*dt/dt.sum()); dy=np.diff(np.r_[y0,y]); zd=2*np.exp(-1j*H[:,None]*phase_mid)@dy/(2*np.pi)
                row[name+'_derivative_h8_24_pct']=100*np.sum(derivative[7:]**2)/max(np.sum(derivative**2),1e-300)
                row[name+'_actual_derivative_h8_24_pct']=100*np.sum(abs(zd[7:])**2)/max(np.sum(abs(zd)**2),1e-300)
                row[name+'_endpoint_jump_over_ac_rms']=abs(y[-1]-y0)/max(np.sqrt(np.average((y-np.average(y,weights=dt))**2,weights=dt)),1e-300)
                for k,v,v2 in zip(H,z,zd):harm.append({'pressure_Pa':p,'cycle':cycle+1,'case':c,'flow':name,'harmonic':k,'real_m2_s':v.real,'imag_m2_s':v.imag,'periodic_derivative_relative_to_H1_dB':20*np.log10(max(abs(v)*k,1e-300)/max(abs(z[0]),1e-300)),'actual_derivative_relative_to_H1_dB':20*np.log10(max(abs(v2),1e-300)/max(abs(zd[0]),1e-300))})
            rows.append(row)
        a,b=pairs['control'],pairs['seeded']
        for phase in (.25,.5,.75,1.):
            phases.append(dict(pressure_Pa=p,cycle=cycle+1,phase=phase,control_odd_rms_m_s=np.interp(cycle+phase,a.period,a.odd_rms_m_s),seeded_odd_rms_m_s=np.interp(cycle+phase,b.period,b.odd_rms_m_s),gain=np.interp(cycle+phase,b.period,b.odd_rms_m_s)/1e-4))
        a_mid=a.period-.5*a.dt/a.dt.sum();b_mid=b.period-.5*b.dt/b.dt.sum()
        valid=(b_mid>=a_mid.iloc[0])&(b_mid<=a_mid.iloc[-1]);w=b.dt[valid];
        for name in ['inlet_m2_s','outlet_m2_s','force_N_m']:
            y=np.interp(b_mid[valid],a_mid,a[name]);z=b[name][valid];diff=np.sqrt(np.average((z-y)**2,weights=w));ref=np.sqrt(np.average((y-np.average(y,weights=w))**2,weights=w));rows[-1][name+'_relative_ac_difference_pct']=100*diff/max(ref,1e-300)
for name,records in [('summary',rows),('harmonics',harm),('matched_phases',phases)]:pd.DataFrame(records).to_csv(ROOT/f'{name}.csv',index=False)
cols=['pressure_Pa','cycle','case','end_odd_m_s','mean_work_mW_m','torsion_rms_N_m','inlet_m2_s_relative_ac_difference_pct','force_N_m_relative_ac_difference_pct','inlet_m2_s_derivative_h8_24_pct','inlet_m2_s_actual_derivative_h8_24_pct','inlet_m2_s_endpoint_jump_over_ac_rms']
print(pd.DataFrame(rows)[cols].round(6).to_string(index=False))
