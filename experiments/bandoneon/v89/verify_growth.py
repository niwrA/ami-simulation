"""Independent time-domain validation of the three bracketed instability cases."""
from transport import Lagged
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.linalg import eig
from scipy.integrate import solve_ivp

def main(out,inventory):
    inv=json.loads(inventory.read_text())['model_pairs'];rows=[];traces=[]
    cases=list(csv.DictReader((out/'damping_thresholds.csv').open()))
    for r in cases:
        if not r['first_bracketed_Q']:continue
        key=r['key'];d=inv[key];voice=int(r['voice']);p=float(r['pressure_Pa']);opening=float(r['inlet_area_fraction']);travel=float(r['travel_fraction']);h=.0005 if key.startswith('left') else .0003
        L=d['length_m'][voice]+.001;W=d['width_m'][voice]+.001
        for Q in [40.]:
            m=Lagged(L,W,h,p,opening,1.,Q=Q,travel_fraction=travel);y=m.equilibrium();J=m.jac(y);ev,le,re=eig(J,left=True,right=True);i=np.argmax(ev.real);lam=ev[i];left=le[:,i];right=re[:,i]
            # Aperture-fixed control retains the equilibrium pressure, motion and jet response.
            m.freeze=True;fixed=max(eig(m.jac(y),left=False,right=False).real);m.freeze=False
            v=right.real if np.linalg.norm(right.real[:2])>=np.linalg.norm(right.imag[:2]) else right.imag;v=v.copy();v*=.1e-6/np.max(abs(v[:2]*m.sc[:2]))
            duration=.08;t=np.linspace(0,duration,301)
            obs=[]
            for tol in [2e-8,2e-9]:
                a=solve_ivp(m.rhs,(0,duration),y+v,method='Radau',rtol=tol,atol=tol*1e-3,t_eval=t);b=solve_ivp(m.rhs,(0,duration),y-v,method='Radau',rtol=tol,atol=tol*1e-3,t_eval=t)
                assert a.success and b.success
                diff=(a.y-b.y)/2;projection=np.abs(left.conj()@diff);ratio=projection/projection[0];fit=np.polyfit(t,np.log(ratio),1)[0];obs.append((fit,ratio[-1]))
                min_gap=min(m.diagnostic(z)[0] for z in np.column_stack([a.y,b.y]).T);max_lift=max(m.diagnostic(z)[1] for z in np.column_stack([a.y,b.y]).T)
                assert min_gap>0 and max_lift<.2
            rows.append(dict(key=key,voice=voice,pressure_Pa=p,Q=Q,frequency_Hz=abs(lam.imag)/(2*np.pi),predicted_growth_s_inv=lam.real,observed_growth_s_inv=obs[-1][0],fixed_aperture_growth_s_inv=fixed,fit_difference_s_inv=abs(obs[-1][0]-obs[0][0]),duration_s=duration,predicted_ratio=np.exp(lam.real*duration),observed_ratio=obs[-1][1],min_gap_um=min_gap*1e6,max_lift_over_length=max_lift))
            for tt,rr in zip(t,ratio):traces.append(dict(key=key,voice=voice,pressure_Pa=p,Q=Q,t_s=tt,amplitude_ratio=rr,linear_ratio=np.exp(lam.real*tt)))
            print(rows[-1],flush=True)
    for filename,data in [('verified_growth.csv',rows),('growth_traces.csv',traces)]:
        with (out/filename).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--inventory',type=Path,required=True);a=p.parse_args();main(a.out,a.inventory)
