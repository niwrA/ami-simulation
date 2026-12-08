"""Summarize actual completed cycles and phase-resolved mean-subtracted work."""
from pathlib import Path
import pandas as pd,numpy as np
out=Path(__file__).parent
rows=[];phases=[]
for path in sorted(out.glob('**/*_history.csv')):
    d=pd.read_csv(path); dt=d.dt.to_numpy(); v=d.velocity.to_numpy();T=dt.sum(); phase=(d.t*6407.3/11%1)*360
    r=pd.read_csv(str(path).replace('_history.csv','_summary.csv')).iloc[-1].to_dict();r['run']=str(path.relative_to(out));r['upstream_proxy_power_mW_m']=1000*np.sum(-.003*d.pressure_upstream*v*dt)/T;r['downstream_proxy_power_mW_m']=1000*np.sum(.003*d.pressure_downstream*v*dt)/T;rows.append(r)
    for lo in range(0,360,45):
        sel=(phase>=lo)&(phase<lo+45); z=dict(run=r['run'],cycle=r['cycle'],phase_start_deg=lo)
        for c in ['force','pressure','fractional_penalty']:
            f=d[c].to_numpy(); f=f-np.average(f,weights=dt);z[c+'_power_mW_m']=1000*np.sum(f[sel]*v[sel]*dt[sel])/T
        phases.append(z)
pd.DataFrame(rows).to_csv(out/'completed_runs.csv',index=False);pd.DataFrame(phases).to_csv(out/'phase_work.csv',index=False)
