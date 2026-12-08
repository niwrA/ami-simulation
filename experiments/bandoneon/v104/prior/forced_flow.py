"""Pressure proxy driven by measured CFD inlet flux, not predictive FSI.
Separates errors in the simplified pressure map from flow prediction errors.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import dual,stepped
from reciprocal import W,OMEGA
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);a=p.parse_args();refs=dual.references(a.reference)
    M,c,probes,res,N=stepped.solve(12.5);rows=[];k=1j*OMEGA*np.arange(1,13)
    for g,d in refs.items():
        t=d.t.to_numpy();dt=d.dt.to_numpy();q=d.inflow.to_numpy()+W*d.velocity.to_numpy();v=d.velocity.to_numpy();X=np.stack([k*dual.harmonics(t,dt,q),k*dual.harmonics(t,dt,v)],axis=1)
        for di,dist in enumerate([100,200,300]):
            for ri,region in enumerate(['center','edge','total']):
                cc=probes[di,ri] if ri<2 else probes[di].sum(axis=0)
                pred=X@cc;field=d[f'down_{region}_{dist//g}h'] if ri<2 else d[f'down_center_{dist//g}h']+d[f'down_edge_{dist//g}h']
                ref=dual.harmonics(t,dt,field.to_numpy())
                rows.append(dict(cfd_grid_um=g,distance_um=dist,region=region,H1_error_pct=100*abs(pred[0]-ref[0])/abs(ref[0]),H1_H12_error_pct=100*np.linalg.norm(pred-ref)/np.linalg.norm(ref),pred_work_mW_m=1000*.5*dual.BAMP*OMEGA*pred[0].real,ref_work_mW_m=1000*.5*dual.BAMP*OMEGA*ref[0].real,pred_phase_deg=np.angle(pred[0],deg=True),ref_phase_deg=np.angle(ref[0],deg=True)))
    out=Path(__file__).parent
    pd.DataFrame(rows).to_csv(out/'forced_flow.csv',index=False)
    print(pd.DataFrame(rows).query('cfd_grid_um==50 and distance_um==100').round(3).to_string(index=False))
    def replacement(b,topology,depth,modes):return np.tile([M[0,0],M[0,1],M[1,1]],(len(b),1)),-c
    dual.downstream=replacement
    rr=[]
    for pressure in [0,200,500,800]:
        r,_=dual.run('slot',pressure,n=4096,modes=256);r['potential_grid_um']=12.5;rr.append(r)
    pd.DataFrame(rr).to_csv(out/'stepped_pressure.csv',index=False)
    print(pd.DataFrame(rr)[['pressure_Pa','power_mW_m','mean_residual_mW_m','rms_residual_mW_m']].round(5).to_string(index=False))
