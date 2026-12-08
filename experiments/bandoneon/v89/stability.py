"""Open flap stability, isolated from periodic steel reed forcing. SI units.
Continuous-time reduction of v88's local pressure/jet equations, not its full solver.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.integrate import solve_ivp
from scipy.linalg import eig
RHO=1.2; CD=.75; C=.125e-6/(RHO*343**2); G=2e-6
ROOTS=np.array([1.875104068711961,4.694091132974174])
def modes(s):
    s=np.asarray(s)[...,None]; a=ROOTS
    c=(np.cosh(a)+np.cos(a))/(np.sinh(a)+np.sin(a))
    return (np.cosh(s*a)-np.cos(s*a)-c*(np.sinh(s*a)-np.sin(s*a)))/(np.cosh(a)-np.cos(a)-c*(np.sinh(a)-np.sin(a)))
class Flap:
    def __init__(self,L,W,h,p,opening,jet,freeze=False,Q=3.):
        self.L=L; self.W=W;self.p=p;self.jet=jet;self.freeze=freeze
        self.face=L*W/2; self.ai=self.face*opening
        self.phi=modes((np.arange(32)+.5)/32)
        self.A=L*W*np.stack([self.phi[:16].mean(axis=0),self.phi[16:].mean(axis=0)])/2
        self.leak=(W+2*L)*10e-6/2
        self.mass=850*h*L*W*np.mean(modes((np.arange(4096)+.5)/4096)**2,axis=0)
        self.freq=ROOTS**2/(2*np.pi*L**2)*h*np.sqrt(100e6/(12*850))
        self.k=self.mass*(2*np.pi*self.freq)**2;self.damp=self.mass*2*np.pi*self.freq/Q
        self.flow_scale=CD*self.face*np.sqrt(2*p/RHO);self.sc=np.r_[np.full(2,L),L*2*np.pi*self.freq,np.full(2,p),np.full(4,self.flow_scale)]
        self.fixed=None
    def gaps(self,x): return np.r_[self.phi@(x+[.0002,0]),.0002+x.sum()]
    def aperture(self,x):
        g=np.maximum(0,self.gaps(x));return np.minimum(self.face,self.leak+np.array([2*self.L/32*g[:16].sum(),2*self.L/32*g[16:32].sum()+self.W*g[-1]]))
    def gjet(self,q,a): return self.jet*RHO*np.maximum(q,0)[None,:]/(CD*a)[None,:]*self.A.T/self.face
    def rhs(self,t,y):
        x,v,pm,qi,qo=np.split(y*self.sc,5);a=self.fixed if self.freeze else self.aperture(x)
        gj=self.gjet(qo,a)
        F=self.A.T@pm+gj@qo
        return np.r_[v,(F-self.k*x-self.damp*v)/self.mass,(qi-qo-self.A@v-G*(pm-pm[::-1]))/C,(self.p-pm-RHO/(2*(CD*self.ai)**2)*qi*abs(qi))/(RHO*.004/self.ai),(pm-RHO/(2*(CD*a)**2)*qo*abs(qo)-gj.T@v)/(RHO*.001/a)]/self.sc
    def equilibrium(self):
        # Solve static force and two-zone mass conservation; inlet/outlet flow from quadratic losses.
        def calc(z):
            x=z[:2]*self.L;pm=z[2:]*self.p;a=self.aperture(x)
            qi=CD*self.ai*np.sqrt(2*np.maximum(self.p-pm,0)/RHO);qo=CD*a*np.sqrt(2*np.maximum(pm,0)/RHO)
            F=self.A.T@pm+self.gjet(qo,a)@qo
            return x,pm,qi,qo,F
        def fun(z):
            x,pm,qi,qo,F=calc(z)
            return np.r_[(F-self.k*x)/(self.k*self.L),(qi-qo-G*(pm-pm[::-1]))/self.flow_scale]
        # Bound local pressure; equilibrium may not be physically admissible if flap touches.
        for pp in [.01,.05,.2,.5,.9]:
            x0=np.clip(self.A.T@np.full(2,self.p*pp)/self.k/self.L,-9.,9.)
            fit=least_squares(fun,np.r_[x0,pp,pp],bounds=([-10,-10,0,0],[10,10,1,1]),xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=300)
            if np.max(abs(fun(fit.x)))<1e-8: break
        x,pm,qi,qo,F=calc(fit.x)
        self.fixed=self.aperture(x)
        if np.max(abs(fun(fit.x)))>=1e-8: return None
        return np.r_[x,[0,0],pm,qi,qo]/self.sc
    def jac(self,y,step=1e-6):
        d=np.eye(len(y))*step
        return np.column_stack([(self.rhs(0,y+a)-self.rhs(0,y-a))/(2*step) for a in d])
    def diagnostic(self,y):
        x=y[:2]*self.sc[:2];g=self.gaps(x);return g.min(),g.max()/self.L

def main(out,inventory):
    out.mkdir(exist_ok=True,parents=True)
    inv=json.loads(inventory.read_text())['model_pairs'];rows=[];cases=[];failed=[]
    for key in ['left:48','right:67','right:84']:
        d=inv[key];h=.0005 if key.startswith('left') else .0003
        for voice in range(2):
            L=d['length_m'][voice]+.001;W=d['width_m'][voice]+.001
            for opening in [.05,.15,.30]:
                for p in [100,200,350,500,650,800]:
                    for jet in [0.,1.]:
                        m=Flap(L,W,h,p,opening,jet); y=m.equilibrium()
                        if y is None:
                            failed.append(dict(key=key,voice=voice,pressure_Pa=p,inlet_area_fraction=opening,jet_fraction=jet));continue
                        gap,ratio=m.diagnostic(y)
                        J=m.jac(y); vals,vec=eig(J);idx=np.argmax(vals.real);lam=vals[idx];
                        m.freeze=True;fixed=eig(m.jac(y))[0];m.freeze=False
                        fine=eig(m.jac(y,5e-7))[0];fine_lam=fine[np.argmax(fine.real)]
                        # Quantify consistency of leading eigenvalue rather than imply full CFD convergence.
                        row=dict(key=key,voice=voice,pressure_Pa=p,inlet_area_fraction=opening,jet_fraction=jet,length_mm=L*1e3,width_mm=W*1e3,thickness_mm=h*1e3,B1_Hz=m.freq[0],B2_Hz=m.freq[1],min_gap_um=gap*1e6,max_lift_over_length=ratio,open_valid=bool(gap>0 and ratio<=.2),equilibrium_rate_residual=float(np.max(abs(m.rhs(0,y)))),growth_s_inv=lam.real,frequency_Hz=abs(lam.imag)/(2*np.pi),fixed_aperture_growth_s_inv=max(fixed.real),jacobian_growth_difference=abs(lam.real-fine_lam.real))
                        rows.append(row)
                        if row['open_valid']:cases.append((row,m,y,lam,vec[:,idx]))
    with (out/'stability.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (out/'failed_equilibria.json').write_text(json.dumps(failed,indent=2)+'\n')
    # Most weakly damped or unstable admissible case, and one 800 Pa case per register.
    chosen=[max(cases,key=lambda c:c[0]['growth_s_inv'])]
    for key in ['left:48','right:67','right:84']:
        c=[c for c in cases if c[0]['key']==key and c[0]['pressure_Pa']==800 and c[0]['jet_fraction']==1 and c[0]['voice']==0]
        if c:chosen.append(max(c,key=lambda c:c[0]['growth_s_inv']))
    trials=[]
    for row,m,y,lam,vec in chosen:
        # Perturb in leading eigenvector direction, with displacement normalized to 0.1 um.
        v=vec.real if np.linalg.norm(vec.real[:2])>=np.linalg.norm(vec.imag[:2]) else vec.imag
        v=v*(.1e-6/max(np.max(abs(v[:2]*m.sc[:2])),1e-30))
        duration=min(.12,4/max(abs(lam.real),1.))
        # Bound perturbations for growing modes and check linear prediction with paired nonlinear solves.
        ts=np.linspace(0,duration,301)
        pos=solve_ivp(m.rhs,(0,duration),y+v,method='Radau',rtol=2e-9,atol=2e-12,t_eval=ts)
        neg=solve_ivp(m.rhs,(0,duration),y-v,method='Radau',rtol=2e-9,atol=2e-12,t_eval=ts)
        assert pos.success and neg.success
        from scipy.linalg import expm
        J=m.jac(y); expected=expm(J*duration)@v; observed=(pos.y[:,-1]-neg.y[:,-1])/2
        err=np.linalg.norm(observed-expected)/max(np.linalg.norm(expected),1e-30)
        trials.append(dict(**row,duration_s=duration,initial_displacement_um=.1,predicted_envelope_ratio=np.exp(lam.real*duration),scaled_state_relative_error=err,observed_scaled_norm_ratio=np.linalg.norm(observed)/np.linalg.norm(v),linear_scaled_norm_ratio=np.linalg.norm(expected)/np.linalg.norm(v)))
    (out/'perturbations.json').write_text(json.dumps(trials,indent=2,default=lambda x:float(x))+'\n')
    print('cases',len(rows),'valid',len(cases),'unstable valid',sum(r['growth_s_inv']>0 for r,m,y,l,v in cases));print('most weakly damped',chosen[0][0]);print('perturbations',[(r['key'],r['growth_s_inv'],r['scaled_state_relative_error']) for r in trials])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--inventory',type=Path,required=True);a=p.parse_args();main(a.out,a.inventory)
