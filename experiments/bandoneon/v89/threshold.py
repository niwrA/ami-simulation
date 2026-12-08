"""Bracket damping sensitivity of hypothetical lagged jet model (not measured leather Q)."""
from transport import Lagged
from pathlib import Path
import argparse,json,csv
import numpy as np
from scipy.linalg import eig,expm
from scipy.optimize import brentq
from scipy.integrate import solve_ivp

def main(out,inventory):
    inv=json.loads(inventory.read_text())['model_pairs'];rows=[];unstable=[]
    for key in ['left:48','right:67','right:84']:
        d=inv[key];h=.0005 if key.startswith('left') else .0003
        for voice in range(2):
            L=d['length_m'][voice]+.001;W=d['width_m'][voice]+.001
            for opening in [.05,.15,.30]:
                for p in [100,200,350,500,650,800]:
                    for travel in [0.,.25,1.]:
                        m=Lagged(L,W,h,p,opening,1.,Q=3.,travel_fraction=travel);y=m.equilibrium()
                        if y is None:continue
                        gap,ratio=m.diagnostic(y)
                        if gap<=0 or ratio>.2:continue
                        damp=m.mass*2*np.pi*m.freq
                        def growth(Q):
                            m.damp=damp/Q;return max(eig(m.jac(y),left=False,right=False).real)
                        qs=[3.,10.,30.,40.,60.,100.];gs=[growth(q) for q in qs]
                        crosses=[i for i in range(len(qs)-1) if gs[i]<0 and gs[i+1]>0]
                        crit=brentq(growth,qs[crosses[0]],qs[crosses[0]+1],xtol=1e-7) if crosses else None
                        row=dict(key=key,voice=voice,pressure_Pa=p,inlet_area_fraction=opening,travel_fraction=travel,max_lift_over_length=ratio,first_bracketed_Q=crit,**{f'growth_Q{int(q)}_s_inv':g for q,g in zip(qs,gs)})
                        rows.append(row)
                        if gs[-1]>0:unstable.append((row,m,y,gs[-1]))
    with (out/'damping_thresholds.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    results=[]
    if unstable:
        row,m,y,_=min(unstable,key=lambda c:c[0]['first_bracketed_Q'] or 1e99)
        # Diagnostic Q=60 or 100: smallest grid value that produced growth.
        Q=next(q for q in [40,60,100] if row[f'growth_Q{q}_s_inv']>0)
        m.damp=m.mass*2*np.pi*m.freq/Q
        J=m.jac(y);ev,vec=eig(J);i=np.argmax(ev.real);lam=ev[i]
        v=vec[:,i].real if np.linalg.norm(vec[:,i].real[:2])>=np.linalg.norm(vec[:,i].imag[:2]) else vec[:,i].imag
        v*=.1e-6/max(np.max(abs(v[:2]*m.sc[:2])),1e-30)
        duration=min(.25,2/max(abs(lam.real),1.));t=np.linspace(0,duration,401)
        a=solve_ivp(m.rhs,(0,duration),y+v,method='Radau',rtol=2e-9,atol=2e-12,t_eval=t);b=solve_ivp(m.rhs,(0,duration),y-v,method='Radau',rtol=2e-9,atol=2e-12,t_eval=t)
        assert a.success and b.success
        pred=expm(J*duration)@v;obs=(a.y[:,-1]-b.y[:,-1])/2
        results.append(dict(**row,Q=Q,growth_s_inv=lam.real,frequency_Hz=abs(lam.imag)/(2*np.pi),duration_s=duration,predicted_envelope_ratio=np.exp(lam.real*duration),scaled_state_relative_error=np.linalg.norm(obs-pred)/np.linalg.norm(pred),min_gap_um=min(m.diagnostic(z)[0] for z in np.column_stack([a.y,b.y]).T)*1e6,max_lift_over_length_during_trial=max(m.diagnostic(z)[1] for z in np.column_stack([a.y,b.y]).T)))
    (out/'growing_perturbation.json').write_text(json.dumps(results,indent=2,default=lambda x:float(x))+'\n')
    print('valid cases',len(rows),'positive at Q100',len(unstable),'bracketed',sum(r['first_bracketed_Q'] is not None for r in rows));print(results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--inventory',type=Path,required=True);a=p.parse_args();main(a.out,a.inventory)
