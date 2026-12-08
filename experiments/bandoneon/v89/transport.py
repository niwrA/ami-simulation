"""Sensitivity to finite jet response time, retaining reciprocal work coupling.
A first-order relaxation of jet speed is a hypothetical closure, not resolved CFD.
"""
from stability import Flap,RHO,CD,C,G
from pathlib import Path
import argparse,json,csv
import numpy as np
from scipy.linalg import eig,expm
from scipy.integrate import solve_ivp
class Lagged(Flap):
    def __init__(self,*args,travel_fraction,**kwargs):
        super().__init__(*args,**kwargs);self.travel_fraction=travel_fraction;self.tau=None
    def equilibrium(self):
        y=super().equilibrium()
        if y is None:return None
        if self.travel_fraction==0:return y
        x,v,pm,qi,qo=np.split(y*self.sc,5);a=self.aperture(x)
        speed=qo/(CD*a);self.speed_scale=np.sqrt(2*self.p/RHO)
        self.tau=self.travel_fraction*self.L/np.maximum(speed,.001)
        return np.r_[y,speed/self.speed_scale]
    def rhs(self,t,y):
        if self.travel_fraction==0:return super().rhs(t,y)
        x,v,pm,qi,qo=np.split(y[:10]*self.sc,5);a=self.fixed if self.freeze else self.aperture(x)
        speed=y[10:]*self.speed_scale;gj=self.jet*RHO*speed[None,:]*self.A.T/self.face
        F=self.A.T@pm+gj@qo
        raw=np.r_[v,(F-self.k*x-self.damp*v)/self.mass,(qi-qo-self.A@v-G*(pm-pm[::-1]))/C,(self.p-pm-RHO/(2*(CD*self.ai)**2)*qi*abs(qi))/(RHO*.004/self.ai),(pm-RHO/(2*(CD*a)**2)*qo*abs(qo)-gj.T@v)/(RHO*.001/a)]/self.sc
        return np.r_[raw,(np.maximum(qo,0)/(CD*a)-speed)/self.tau/self.speed_scale]
def main(out,inventory):
    inv=json.loads(inventory.read_text())['model_pairs'];rows=[];valid=[]
    for key in ['left:48','right:67','right:84']:
        d=inv[key];h=.0005 if key.startswith('left') else .0003
        for voice in range(2):
            L=d['length_m'][voice]+.001;W=d['width_m'][voice]+.001
            for opening in [.05,.15,.30]:
                for p in [100,200,350,500,650,800]:
                    for Q in [3.,10.,30.]:
                        for travel in [0.,.25,1.]:
                            m=Lagged(L,W,h,p,opening,1.,Q=Q,travel_fraction=travel);y=m.equilibrium()
                            if y is None:continue
                            gap,ratio=m.diagnostic(y);J=m.jac(y);ev,vec=eig(J);i=np.argmax(ev.real);lam=ev[i]
                            fine=eig(m.jac(y,5e-7))[0];fine_lam=fine[np.argmax(fine.real)]
                            row=dict(key=key,voice=voice,pressure_Pa=p,inlet_area_fraction=opening,Q=Q,travel_fraction=travel,tau_root_ms=0 if m.tau is None else m.tau[0]*1000,tau_tip_ms=0 if m.tau is None else m.tau[1]*1000,open_valid=bool(gap>0 and ratio<=.2),max_lift_over_length=ratio,growth_s_inv=lam.real,frequency_Hz=abs(lam.imag)/(2*np.pi),equilibrium_rate_residual=float(np.max(abs(m.rhs(0,y)))),jacobian_growth_difference=abs(lam.real-fine_lam.real))
                            rows.append(row)
                            if row['open_valid']:valid.append((row,m,y,lam,vec[:,i]))
    with (out/'transport.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    selected=max(valid,key=lambda c:c[0]['growth_s_inv']);row,m,y,lam,vec=selected
    v=vec.real if np.linalg.norm(vec.real[:2])>=np.linalg.norm(vec.imag[:2]) else vec.imag
    v*=.1e-6/max(np.max(abs(v[:2]*m.sc[:2])),1e-30)
    duration=min(.12,3/max(abs(lam.real),1.));ts=np.linspace(0,duration,301)
    pos=solve_ivp(m.rhs,(0,duration),y+v,method='Radau',rtol=2e-9,atol=2e-12,t_eval=ts);neg=solve_ivp(m.rhs,(0,duration),y-v,method='Radau',rtol=2e-9,atol=2e-12,t_eval=ts)
    assert pos.success and neg.success
    expected=expm(m.jac(y)*duration)@v;observed=(pos.y[:,-1]-neg.y[:,-1])/2
    result=dict(**row,duration_s=duration,predicted_envelope_ratio=np.exp(lam.real*duration),scaled_state_relative_error=np.linalg.norm(observed-expected)/np.linalg.norm(expected),min_gap_um=min(m.diagnostic(z)[0] for z in np.column_stack([pos.y,neg.y]).T)*1e6,max_lift_over_length_during_trial=max(m.diagnostic(z)[1] for z in np.column_stack([pos.y,neg.y]).T))
    (out/'transport_perturbation.json').write_text(json.dumps(result,indent=2,default=lambda x:float(x))+'\n')
    print(len(rows),len(valid),sum(c[0]['growth_s_inv']>0 for c in valid),result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--inventory',type=Path,required=True);a=p.parse_args();main(a.out,a.inventory)
