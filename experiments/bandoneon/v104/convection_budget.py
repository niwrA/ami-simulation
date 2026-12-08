"""Vertical discrete momentum pressure budget, using unchanged v102 solver."""
import os,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
os.environ['V71_OUT']=str(ROOT)
sys.path.insert(0,str(ROOT/'cfd/solver/v71'))
from combined import Full,RHO,NU,FB,FT,WB
names=['pressure','unsteady','convection','kinetic_gradient','rotational','upwind_remainder','viscous','penalty','closure','convection_closure']
distances=[100,200,300,600,1000,2000]
columns=['t','dt','bend','velocity','force','inflow','div']+[f'{r}_{d}_{k}' for r in ['center','edge'] for d in distances for k in names]
def run(limit=600):
 s=Full(50e-6,800.);h=s.h;T=1/FB;B=148.5018e-6
 chk=ROOT/'cycle7_checkpoint.npz'; csv=ROOT/'cycle7_budget.csv'
 source=chk if chk.exists() else ROOT/'cycle6_checkpoint.npz'
 with np.load(source) as z:
  s.u=z['u'];s.v=z['v'];s.p=z['p'];M=float(z['M']);t=float(z['t'])
 end=7*T;rows=[];wall=time.monotonic()
 weights=np.clip((s.half-np.abs(s.x)+h/2)/h,0,1)*h
 regions=[weights*(np.abs(s.x)<s.half/2),weights*(np.abs(s.x)>=s.half/2)]
 def primitive(a):
  z=np.empty_like(s.p);z[-1]=.5*a[-1]*RHO*h
  z[:-1]=z[-1]+RHO*h*np.cumsum(a[1:-1][::-1],axis=0)[::-1]
  return z
 while t<end-1e-14 and len(rows)<limit:
  dt=min(.25*h/max(abs(s.u).max(),abs(s.v).max(),1),.14*h*h/NU,1/FT/256,end-t)
  tm=t+.5*dt;b=B*np.sin(WB*tm);vel=B*WB*np.cos(WB*tm)
  v0=s.v.copy();u0=s.u
  uv=np.zeros_like(v0);uv[1:-1]=.25*(u0[:-1,:-1]+u0[:-1,1:]+u0[1:,:-1]+u0[1:,1:]);uv[0]=.5*(u0[0,:-1]+u0[0,1:]);uv[-1]=.5*(u0[-1,:-1]+u0[-1,1:])
  e=s.neighbor(v0,s.iv,1,1,True);w=s.neighbor(v0,s.iv,1,-1,True);ss=s.neighbor(v0,s.iv,0,1,False,True);nn=s.neighbor(v0,s.iv,0,-1,False,True)
  adv=-(uv*np.where(uv>=0,v0-w,e-v0)+v0*np.where(v0>=0,v0-nn,ss-v0))/h*s.iv
  visc=NU*(e+w+ss+nn-4*v0)/h**2*s.iv
  cv=s.masks(0.,b)[1]
  F,G,Mnew,J,slip,q,div=s.advance(dt,0.,0.,b,vel)
  pen=cv*(-vel-s.v)/s.eta
  # Central product-form identity: (u.d/dx+v.d/dy)v = d_y(speed^2/2)+u*omega.
  # The kinetic derivative uses product-form differences, not an exact discrete
  # derivative of squared velocity. The rotational term is a centered estimate.
  us=np.vstack((uv[1:],uv[-1:]));un=np.vstack((uv[:1],uv[:-1]))
  gy=(us-un)/(2*h);gx=(e-w)/(2*h);vy=(ss-nn)/(2*h)
  kinetic=(uv*gy+v0*vy)*s.iv;rot=uv*(gx-gy)*s.iv
  upwind=-adv-kinetic-rot
  conv=primitive(-adv);unsteady=primitive((s.v-v0)/dt);vis=primitive(-visc);penalty=primitive(-pen)
  kin=primitive(kinetic);rotp=primitive(rot);up=primitive(upwind)
  terms=[s.p,unsteady,conv,kin,rotp,up,vis,penalty,s.p-unsteady-conv-vis-penalty,conv-kin-rotp-up]
  vals=[]
  for reg in regions:
   profiles=[a@reg for a in terms]
   for d in distances:
    y=-.0001-b+d*1e-6
    vals.extend(np.interp(y,s.y,pr) for pr in profiles)
  rows.append([tm,dt,b,vel,F+(Mnew-M)/dt,q,div]+vals);M=Mnew;t+=dt
 if rows:
  d=pd.DataFrame(rows,columns=columns);d.to_csv(csv,mode='a',header=not csv.exists(),index=False)
  np.savez_compressed(chk,u=s.u,v=s.v,p=s.p,M=M,t=t)
 print('progress',round(100*(t-6*T)/T,3),'steps',len(rows),'seconds',time.monotonic()-wall,flush=True)
 if t>=end-1e-14:
  d=pd.read_csv(csv);W=d.dt.to_numpy();v=d.velocity.to_numpy();out=[]
  assert abs(W.sum()-T)<1e-12
  for r in ['center','edge','total']:
   for dist in distances:
    for name in names:
     a=(d[f'center_{dist}_{name}']+d[f'edge_{dist}_{name}']).to_numpy() if r=='total' else d[f'{r}_{dist}_{name}'].to_numpy()
     a0=a-np.average(a,weights=W);z=2*np.average(a0*np.exp(-1j*WB*d.t),weights=W)
     out.append(dict(region=r,distance_um=dist,component=name,mean_N_m=np.average(a,weights=W),work_mW_m=1000*np.average(a0*v,weights=W),H1_real=z.real,H1_imag=z.imag,H1_phase_deg=np.angle(z,deg=True),rms_N_m=np.sqrt(np.average(a0*a0,weights=W))))
  pd.DataFrame(out).to_csv(ROOT/'convection_summary.csv',index=False)
  print('force work',1000*np.average(d.force*v,weights=W),'max closure',d.filter(regex='_closure$').abs().max().max())
  print(pd.DataFrame(out).query("region=='total' and distance_um in [100,300,1000]").round(5).to_string(index=False))
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 600)
