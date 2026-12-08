"""Continue perturbation histories with centered-vs-reconstruction work split.
The centered flux is a diagnostic only, never used to advance the state.
"""
from energy_budget import Audited
from perturbation import *
from conservative import speeds
import pandas as pd

def centered(s,component):
    a,mask=(s.u,s.iu) if component=='u' else (s.v,s.iv)
    a=np.where(mask,a,0.);cx,cy=speeds(s.u,s.v,component)
    fx=np.zeros_like(cx);fy=np.zeros_like(cy)
    fx[:,1:-1]=cx[:,1:-1]*.5*(a[:,:-1]+a[:,1:]);fy[1:-1]=cy[1:-1]*.5*(a[:-1]+a[1:]);fy[0]=cy[0]*a[0];fy[-1]=cy[-1]*a[-1]
    dy=fy[1:]-fy[:-1]
    if component=='v':dy[[0,-1]]*=2
    return (fx[:,1:]-fx[:,:-1]+dy)/s.h*mask

def run(name,dx,seconds):
    s=Audited(dx*1e-6,800.);s.scheme='fluxlimited';s.w=np.ones_like(s.v);s.w[[0,-1]]=.5
    folder=ROOT/name;chk=folder/'checkpoint.npz'
    with np.load(chk) as z:s.u=z['u'];s.v=z['v'];s.p=z['p'];t=float(z['t']);M=float(z['M']);J=float(z['J'])
    with np.load(WORK/'dx25_fluxlimited_s1/checkpoint.npz') as z:t0=float(z['t'])
    end=t0+T;start=time.monotonic();rows=[];hist=[]
    while t<end-1e-14 and time.monotonic()-start<seconds:
        dt=min(.25*s.h/max(abs(s.u).max(),abs(s.v).max(),1),.14*s.h*s.h/NU,1/FT/256,end-t);tm=t+dt/2;vel=B*WB*np.cos(WB*tm)
        center=-dt*s.inner(s.u,s.v,centered(s,'u'),centered(s,'v'))
        F,G,M1,J1,slip,q,div=s.advance(dt,0.,0.,B*np.sin(WB*tm),vel);t+=dt;E=s.energy(s.u,s.v);mask=E-s.Eproj;closure=E-s.E0-sum(s.parts[:4])-mask
        rows.append([(t-t0)/T,dt,s.E0,E,center,s.parts[0]-center,*s.parts,mask,closure,odd(s)])
        hist.append([tm,dt,(t-t0)/T,odd(s),rms(s.u,s.v,s),F+(M1-M)/dt,G+(J1-J)/dt,vel,q,div,slip]);M,J=M1,J1
    cols=['period','dt','E_before_J_m','E_after_J_m','centered_transport_J_m','reconstruction_correction_J_m','advection_J_m','viscous_J_m','explicit_time_J_m','first_projection_J_m','predictor_closure_J_m','mask_and_second_projection_J_m','total_closure_J_m','odd_rms_m_s']
    file=folder/'flux_split.csv';pd.DataFrame(rows,columns=cols).to_csv(file,mode='a',header=not file.exists(),index=False)
    file=folder/'history.csv';pd.DataFrame(hist,columns=['t','dt','period','odd_rms_m_s','total_rms_m_s','force_N_m','torsion_generalized_N_m','bend_velocity_m_s','flow_m2_s','div_per_s','slip_m_s']).to_csv(file,mode='a',header=False,index=False)
    np.savez_compressed(chk,u=s.u,v=s.v,p=s.p,M=M,J=J,t=t);print(name,'end',(t-t0)/T,'steps',len(rows),flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),float(sys.argv[3]))
