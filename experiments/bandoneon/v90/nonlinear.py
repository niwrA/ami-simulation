"""v90 nonlinear saturation and aperture-closure sensitivity.
Uses unchanged v89 isolated flap equations except explicit alternative aperture laws.
"""
import argparse,json,os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eig
from scipy.integrate import solve_ivp
from numba import njit
from transport import Lagged
from stability import RHO,CD,C,G

@njit
def rhs_compiled(t,y,sc,phi,L,W,face,leak,A,mass,k,damp,p,ai,tau,speed_scale,jet):
    raw=y[:10]*sc
    x=raw[:2];v=raw[2:4];pm=raw[4:6];qi=raw[6:8];qo=raw[8:10]
    gaps=phi@(x+np.array([.0002,0.]))
    a=np.empty(2)
    a[0]=min(face,leak+2*L/32*np.maximum(gaps[:16],0.).sum())
    a[1]=min(face,leak+2*L/32*np.maximum(gaps[16:],0.).sum()+W*max(0.,.0002+x.sum()))
    speed=y[10:]*speed_scale
    gj=jet*RHO*speed.reshape(1,2)*A.T/face
    F=A.T@pm+gj@qo
    ans=np.empty(12)
    ans[:2]=v
    ans[2:4]=(F-k*x-damp*v)/mass
    ans[4:6]=(qi-qo-A@v-G*(pm-pm[::-1]))/C
    ans[6:8]=(p-pm-RHO/(2*(CD*ai)**2)*qi*np.abs(qi))/(RHO*.004/ai)
    ans[8:10]=(pm-RHO/(2*(CD*a)**2)*qo*np.abs(qo)-gj.T@v)/(RHO*.001/a)
    ans[:10]/=sc
    ans[10:]=(np.maximum(qo,0)/(CD*a)-speed)/tau/speed_scale
    return ans


def model_for(key,voice,pres,Q,opening=.15,travel=1.):
    d=inv[key];h=.0005 if key.startswith('left') else .0003
    return Lagged(d['length_m'][voice]+.001,d['width_m'][voice]+.001,h,pres,opening,1.,Q=Q,travel_fraction=travel)

def compiled(m):
    args=(m.sc,m.phi,m.L,m.W,m.face,m.leak,m.A,m.mass,m.k,m.damp,m.p,m.ai,m.tau,m.speed_scale,m.jet)
    return lambda t,y:rhs_compiled(t,y,*args)

def run_case(key,voice,pres,Q,initial_um=10,duration=3,tol=2e-8):
    m=model_for(key,voice,pres,Q); y=m.equilibrium()
    ev,left,right=eig(m.jac(y),left=True,right=True);i=np.argmax(ev.real);lam=ev[i]
    v=right[:,i].real if np.linalg.norm(right[:,i].real[:2])>=np.linalg.norm(right[:,i].imag[:2]) else right[:,i].imag
    v=v.copy()*initial_um*1e-6/max(abs(v[:2]*m.sc[:2]))
    fun=compiled(m)
    err=np.max(abs(fun(0,y+v)-m.rhs(0,y+v)))
    # Stop at geometric validity boundary; not a contact or nonlinear shell model.
    def contact(t,y):return m.gaps(y[:2]*m.sc[:2]).min()
    def limit(t,y):return .2-m.gaps(y[:2]*m.sc[:2]).max()/m.L
    contact.terminal=True;contact.direction=-1;limit.terminal=True;limit.direction=-1
    t=np.linspace(0,duration,int(duration*1000)+1)
    sol=solve_ivp(fun,(0,duration),y+v,method='LSODA',rtol=tol,atol=tol*1e-3,t_eval=t,events=[contact,limit])
    assert sol.success,sol.message
    amp=np.abs(left[:,i].conj()@(sol.y-y[:,None]));ratio=amp/amp[0]
    disp=(sol.y[:2]-y[:2,None])*m.sc[:2,None]*1e6
    end=sol.t[-1];status='contact_limit' if len(sol.t_events[0]) else 'deflection_limit' if len(sol.t_events[1]) else 'completed'
    growth=np.polyfit(sol.t[-max(10,len(sol.t)//5):],np.log(np.maximum(ratio[-max(10,len(sol.t)//5):],1e-30)),1)[0]
    row=dict(key=key,voice=voice,pressure_Pa=pres,Q=Q,initial_um=initial_um,tolerance=tol,duration_s=end,status=status,predicted_growth_s_inv=lam.real,frequency_Hz=abs(lam.imag)/(2*np.pi),final_amplitude_ratio=ratio[-1],late_growth_s_inv=growth,max_displacement_um=np.max(abs(disp)),max_gap_over_L=max(m.diagnostic(q)[1] for q in sol.y.T),rhs_max_difference=err,nfev=sol.nfev)
    return row,sol.t,ratio,disp

def run_case_refined(key,voice,pres,Q,initial_um=10,duration=3,tol=2e-8):
    m=model_for(key,voice,pres,Q); y=m.equilibrium()
    ev,left,right=eig(m.jac(y),left=True,right=True);i=np.argmax(ev.real);lam=ev[i]
    v=right[:,i].real if np.linalg.norm(right[:,i].real[:2])>=np.linalg.norm(right[:,i].imag[:2]) else right[:,i].imag
    v=v.copy()*initial_um*1e-6/max(abs(v[:2]*m.sc[:2]))
    fun=compiled(m)
    err=np.max(abs(fun(0,y+v)-m.rhs(0,y+v)))
    # Stop at geometric validity boundary; not a contact or nonlinear shell model.
    def contact(t,y):return m.gaps(y[:2]*m.sc[:2]).min()
    def limit(t,y):return .2-m.gaps(y[:2]*m.sc[:2]).max()/m.L
    contact.terminal=True;contact.direction=-1;limit.terminal=True;limit.direction=-1
    t=np.linspace(0,duration,int(duration*1000)+1)
    sol=solve_ivp(fun,(0,duration),y+v,method='Radau',rtol=tol,atol=tol*1e-3,t_eval=t,events=[contact,limit])
    assert sol.success,sol.message
    amp=np.abs(left[:,i].conj()@(sol.y-y[:,None]));ratio=amp/amp[0]
    disp=(sol.y[:2]-y[:2,None])*m.sc[:2,None]*1e6
    end=sol.t[-1];status='contact_limit' if len(sol.t_events[0]) else 'deflection_limit' if len(sol.t_events[1]) else 'completed'
    growth=np.polyfit(sol.t[-max(10,len(sol.t)//5):],np.log(np.maximum(ratio[-max(10,len(sol.t)//5):],1e-30)),1)[0]
    row=dict(key=key,voice=voice,pressure_Pa=pres,Q=Q,initial_um=initial_um,tolerance=tol,duration_s=end,status=status,predicted_growth_s_inv=lam.real,frequency_Hz=abs(lam.imag)/(2*np.pi),final_amplitude_ratio=ratio[-1],late_growth_s_inv=growth,max_displacement_um=np.max(abs(disp)),max_gap_over_L=max(m.diagnostic(q)[1] for q in sol.y.T),rhs_max_difference=err,nfev=sol.nfev)
    return row,sol.t,ratio,disp


def uncapped(m,x):
    g=np.maximum(0,m.gaps(x))
    return (m.leak+np.array([2*m.L/32*g[:16].sum(),2*m.L/32*g[16:32].sum()+m.W*g[-1]]))/m.face

class SmoothLagged(Lagged):
    def __init__(self,*args,exponent,**kwargs):
        self.exponent=exponent
        super().__init__(*args,**kwargs)
    def aperture(self,x):
        raw=uncapped(self,x)*self.face
        if np.isinf(self.exponent):return np.minimum(raw,self.face)
        # overflow-safe expression of (raw^-p+face^-p)^(-1/p)
        low=np.minimum(raw,self.face);high=np.maximum(raw,self.face)
        return low/(1+(low/high)**self.exponent)**(1/self.exponent)

def smooth_model(key,voice,pres,Q,exponent):
    d=inv[key];h=.0005 if key.startswith('left') else .0003
    return SmoothLagged(d['length_m'][voice]+.001,d['width_m'][voice]+.001,h,pres,.15,1.,Q=Q,travel_fraction=1.,exponent=exponent)

def main(out):
    global inv
    out.mkdir(parents=True,exist_ok=True)
    inv=json.loads((Path(__file__).parent/'geometry.json').read_text())['model_pairs']
    runs=[run_case('right:67',1,350,100,10,3),
          run_case_refined('right:67',1,350,100,50,1.5,2e-6),
          run_case_refined('left:48',1,200,100,50,2.,2e-6),
          run_case_refined('right:84',0,500,100,50,2.,2e-6)]
    summary=[];traces=[]
    for row,tt,aa,dd in runs:
        m=model_for(row['key'],row['voice'],row['pressure_Pa'],row['Q']);eq=m.equilibrium()
        raw=np.array([uncapped(m,eq[:2]*m.sc[:2]+q*1e-6) for q in dd.T])
        tail=tt>=tt[-1]-.5
        rr=dict(row,tail_peak_B1_um=float(np.max(abs(dd[0,tail]))),tail_peak_B2_um=float(np.max(abs(dd[1,tail]))),tail_root_cap_fraction=float(np.mean(raw[tail,0]>=1)),tail_tip_cap_fraction=float(np.mean(raw[tail,1]>=1)),tail_raw_tip_min=float(raw[tail,1].min()),tail_raw_tip_max=float(raw[tail,1].max()))
        summary.append(rr)
        for ti,ai,xi,ap in zip(tt,aa,dd.T,raw):
            traces.append(dict(key=row['key'],voice=row['voice'],pressure_Pa=row['pressure_Pa'],Q=row['Q'],initial_um=row['initial_um'],t_s=ti,amplitude_ratio=ai,B1_um=xi[0],B2_um=xi[1],root_raw_area_fraction=ap[0],tip_raw_area_fraction=ap[1]))
    pd.DataFrame(summary).to_csv(out/'nonlinear_summary.csv',index=False)
    pd.DataFrame(traces).to_csv(out/'nonlinear_traces.csv',index=False)
    pressure_rows=[];srows=[]
    for key,voice in [('left:48',1),('right:67',1),('right:84',0)]:
        for pres in [100,200,350,500,650,800]:
            for Q in [3.,40.,100.]:
                m=model_for(key,voice,pres,Q);y=m.equilibrium()
                if y is not None:
                    gap,ratio=m.diagnostic(y);ev=eig(m.jac(y),left=False,right=False);lam=ev[np.argmax(ev.real)]
                    pressure_rows.append(dict(key=key,voice=voice,pressure_Pa=pres,Q=Q,min_gap_um=gap*1e6,max_gap_over_L=ratio,valid=bool(gap>0 and ratio<.2),growth_s_inv=lam.real,frequency_Hz=abs(lam.imag)/(2*np.pi)))
                for exponent in [2.,8.,32.,np.inf]:
                    m=smooth_model(key,voice,pres,Q,exponent);y=m.equilibrium()
                    if y is None:
                        srows.append(dict(key=key,voice=voice,pressure_Pa=pres,Q=Q,exponent=exponent,valid=False,status='no_equilibrium'));continue
                    gap,ratio=m.diagnostic(y);ev=eig(m.jac(y),left=False,right=False);lam=ev[np.argmax(ev.real)]
                    srows.append(dict(key=key,voice=voice,pressure_Pa=pres,Q=Q,exponent=exponent,valid=bool(gap>0 and ratio<.2),status='ok',growth_s_inv=lam.real,frequency_Hz=abs(lam.imag)/(2*np.pi),max_gap_over_L=ratio,raw_tip_aperture_over_face=uncapped(m,y[:2]*m.sc[:2])[1]))
    pd.DataFrame(pressure_rows).to_csv(out/'pressure_map.csv',index=False)
    pd.DataFrame(srows).to_csv(out/'aperture_sensitivity.csv',index=False)
    m=smooth_model('right:67',1,350,100,2.);y=m.equilibrium()
    ev,left,right=eig(m.jac(y),left=True,right=True);i=np.argmax(ev.real);lam=ev[i]
    v=right[:,i].real if np.linalg.norm(right[:,i].real[:2])>=np.linalg.norm(right[:,i].imag[:2]) else right[:,i].imag
    v=v.copy()*50e-6/max(abs(v[:2]*m.sc[:2]))
    ts=np.linspace(0,.22,221)
    sol=solve_ivp(m.rhs,(0,.22),y+v,method='Radau',rtol=2e-6,atol=2e-9,t_eval=ts)
    assert sol.success
    amp=np.abs(left[:,i].conj()@(sol.y-y[:,None]));ratio=amp/amp[0]
    fit=np.polyfit(ts,np.log(ratio),1)[0]
    smooth_check=dict(key='right:67',voice=1,pressure_Pa=350,Q=100,exponent=2,initial_um=50,duration_s=.22,predicted_growth_s_inv=float(lam.real),observed_growth_s_inv=float(fit),final_ratio=float(ratio[-1]),minimum_gap_um=float(min(m.diagnostic(q)[0] for q in sol.y.T)*1e6),max_gap_over_L=float(max(m.diagnostic(q)[1] for q in sol.y.T)))
    (out/'smooth_verification.json').write_text(json.dumps(smooth_check,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args().out)
