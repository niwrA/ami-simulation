"""Analyze complete cycles separately from common initial-phase windows."""
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent
levels=(200,500,1000,2000,2600,3500)
slabs=((200,1000),(1000,2000))
H=np.arange(1,25)

def coeff(d,col,s0):
    w=d.dt.to_numpy(); phi=2*np.pi*(d.period.to_numpy()-.5*w/w.sum()) # complete cycle only
    return 2*np.exp(-1j*H[:,None]*phi)@np.diff(np.r_[s0,d[col].to_numpy()])/(2*np.pi)
def wrms(x,w):return np.sqrt(np.average(np.asarray(x)**2,weights=w))
def ac(x,w):return wrms(x-np.average(x,weights=w),w)
def db(a,b):return 10*np.log10(max(a,1e-300)/max(b,1e-300))
archives=pd.read_csv(ROOT/'prior/plane_harmonics.csv');archives['energy']=archives.derivative_complex_re**2+archives.derivative_complex_im**2
rows=[]
for (p,y),d in archives.groupby(['pressure_Pa','y_um']):
    a=d.groupby('case').energy.sum();b=d[d.harmonic>=8].groupby('case').energy.sum()
    rows.append(dict(pressure_Pa=p,y_um=y,absolute_H8_24_change_dB=db(b.seeded,b.control),all_harmonics_change_dB=db(a.seeded,a.control),control_H8_24_energy=b.control,seeded_H8_24_energy=b.seeded))
pd.DataFrame(rows).to_csv(ROOT/'absolute_archived_harmonics.csv',index=False)
sets={};summary=[];harm=[];budget=[];replay=[]
for dx in (50,25):
    for c in ('control','seeded'):
        folder=ROOT/f'dx{dx}_{c}_eta1';d=pd.read_csv(folder/'history.csv');assert d.t.is_monotonic_increasing and d.t.is_unique and np.isfinite(d).all().all()
        sets[dx,c]=d;w=d.dt.to_numpy();frac=d.period.iloc[-1]
        summary.append(dict(dx_um=dx,case=c,completed_periods=frac,steps=len(d),odd_end_m_s=d.odd_rms_m_s.iloc[-1],mean_bending_work_over_recorded_interval_mW_m=1000*np.average(d.force_N_m*d.bend_velocity_m_s,weights=w),max_div_per_s=d.div_per_s.max(),max_slip_m_s=d.slip_m_s.max()))
        if abs(frac-1)>1e-8:continue
        with np.load(folder/'initial.npz') as z:initial=z['plane']
        prior=pd.read_csv(ROOT/f'prior/planes_p800_{c}/history.csv')
        for i,y in enumerate(levels):
            m=f'momentum_{y}um_N_m';p=f'pressure_{y}um_N_m';mz=coeff(d,m,initial[i]);pz=coeff(d,p,initial[i+12]);
            for k,zz,pp in zip(H,mz,pz):harm.append(dict(dx_um=dx,case=c,y_um=y,harmonic=k,momentum_re=zz.real,momentum_im=zz.imag,pressure_re=pp.real,pressure_im=pp.imag,combined_re=(zz+pp).real,combined_im=(zz+pp).imag))
            ref=np.interp(d.period,prior.period,prior[m]);replay.append(dict(case=c,y_um=y,replay_relative_ac_rms_error_pct=100*wrms(d[m]-ref,w)/ac(ref,w),original_mean_N_m=np.average(prior[m],weights=prior.dt),new_mean_N_m=np.average(d[m],weights=w)))
        for a,b in slabs:
            prefix=f'{a}_{b}_';r=dict(dx_um=dx,case=c,slab_start_um=a,slab_end_um=b)
            for k in ['storage','convection','viscosity','pressure','residual']:
                x=d[prefix+k+'_N_m'];r[k+'_mean_N_m']=np.average(x,weights=w);r[k+'_ac_rms_N_m']=ac(x,w)
            r['max_abs_residual_N_m']=abs(d[prefix+'residual_N_m']).max();budget.append(r)
for name,records in [('run_summary',summary),('harmonics',harm),('budget',budget),('replay',replay)]:pd.DataFrame(records).to_csv(ROOT/f'{name}.csv',index=False)
# Equal recorded initial-phase window, no spectral claims on this partial period.
end=min(.25,min(d.period.iloc[-1] for d in sets.values()));phase=np.linspace(0.002,end,1000)
rows=[]
for (dx,c),d in sets.items():
    for y in levels:
        m=f'momentum_{y}um_N_m';p=f'pressure_{y}um_N_m';a=np.interp(phase,d.period,d[m]);b=np.interp(phase,d.period,d[p]);r=dict(dx_um=dx,case=c,y_um=y,phase_start=phase[0],phase_end=phase[-1],momentum_mean_N_m=a.mean(),momentum_ac_rms_N_m=a.std(),pressure_ac_rms_N_m=b.std(),combined_ac_rms_N_m=(a+b).std(),odd_end_m_s=np.interp(phase[-1],d.period,d.odd_rms_m_s));rows.append(r)
pd.DataFrame(rows).to_csv(ROOT/'matched_phase.csv',index=False)
h=pd.DataFrame(harm);rows=[]
for y,d in h.groupby('y_um'):
    r=dict(y_um=y)
    for col in ['momentum','pressure','combined']:
        e=d[col+'_re']**2+d[col+'_im']**2
        for c in ['control','seeded']:
            z=e[d.case==c];high=e[(d.case==c)&(d.harmonic>=8)].sum();r[f'{col}_{c}_high_energy']=high;r[f'{col}_{c}_high_share_pct']=100*high/z.sum() if z.sum()>0 else np.nan
        r[col+'_high_change_dB']=db(r[f'{col}_seeded_high_energy'],r[f'{col}_control_high_energy']) if r[f'{col}_control_high_energy']>0 else np.nan
    rows.append(r)
pd.DataFrame(rows).to_csv(ROOT/'source_balance.csv',index=False)
print('RUNS\n',pd.DataFrame(summary).round(6).to_string(index=False));print('BUDGET\n',pd.DataFrame(budget).round(7).to_string(index=False));print('HARMONICS\n',pd.DataFrame(rows)[['y_um','momentum_high_change_dB','pressure_high_change_dB','combined_high_change_dB']].round(3).to_string(index=False));print('MATCHED\n',pd.read_csv(ROOT/'matched_phase.csv').query('y_um in [200,1000]').round(5).to_string(index=False));print('REPLAY\n',pd.DataFrame(replay).round(4).to_string(index=False))
