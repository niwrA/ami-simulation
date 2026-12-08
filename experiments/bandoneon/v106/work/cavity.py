"""Closed square cavity benchmark using the actual conservative flux code.
Different boundary/projection implementation from the reed solver; validates
transport in a fixed, smooth-walled recirculating flow, not reed forces.
Reference: Ghia et al JCP 48 (1982) 387-411, Table I Re=100.
"""
import os,sys
from pathlib import Path
os.environ.setdefault('V71_OUT','.')
sys.path.insert(0,str(Path(__file__).parent/'cfd/solver/v71'))
import numpy as np,pandas as pd
from scipy.fft import dctn,idctn
from conservative import flux_div,speeds
ref=np.array([[1,1],[.9766,.84123],[.9688,.78871],[.9609,.73722],[.9531,.68717],[.8516,.23151],[.7344,.00332],[.6172,-.13641],[.5,-.20581],[.4531,-.21090],[.2813,-.15662],[.1719,-.10150],[.1016,-.06434],[.0703,-.04775],[.0625,-.04192],[.0547,-.03717],[0,0]])
def solve(n,limited,t_end=20.):
 h=1/n;nu=.01;dt=min(.2*h*h/nu,.25*h);u=np.zeros((n,n+1));v=np.zeros((n+1,n));um=np.ones_like(u,dtype=bool);um[:,[0,-1]]=False;vm=np.ones_like(v,dtype=bool);vm[[0,-1]]=False
 k=-4*np.sin(np.pi*np.arange(n)/(2*n))**2/h**2;lap=k[:,None]+k[None,:];lap[0,0]=1
 t=0.;last=0.;change=np.inf;steps=0
 while t<t_end-1e-12:
  ds=min(dt,t_end-t);cx,cy=speeds(u,v,'u');advu=flux_div(u,um,cx,cy,h,limited)[0];cx,cy=speeds(u,v,'v');advv=flux_div(v,vm,cx,cy,h,limited,True)[0]
  # y grows upward, lid is top row, u is tangential there
  du=np.zeros_like(u);du[:,1:-1]=u[:,2:]+u[:,:-2]-2*u[:,1:-1];du+=np.vstack([u[1:],2-u[-1:]])+np.vstack([-u[:1],u[:-1]])-2*u
  dv=np.zeros_like(v);dv[1:-1]=v[2:]+v[:-2]-2*v[1:-1];dv+=np.hstack([v[:,1:],-v[:,-1:]])+np.hstack([-v[:,:1],v[:,:-1]])-2*v
  us=np.where(um,u+ds*(nu*du/h**2-advu),0);vs=np.where(vm,v+ds*(nu*dv/h**2-advv),0)
  div=(us[:,1:]-us[:,:-1]+vs[1:]-vs[:-1])/h;rhs=dctn(div/ds,norm='ortho');rhs[0,0]=0;p=idctn(rhs/lap,norm='ortho');us[:,1:-1]-=ds*(p[:,1:]-p[:,:-1])/h;vs[1:-1]-=ds*(p[1:]-p[:-1])/h
  change=max(abs(us-u).max(),abs(vs-v).max())/ds;u,v=us,vs;t+=ds;steps+=1
  if change<1e-7:break
 y=np.r_[0,(np.arange(n)+.5)*h,1];profile=np.r_[0,u[:,n//2],1];est=np.interp(ref[:,0],y,profile);err=est-ref[:,1];d=(u[:,1:]-u[:,:-1]+v[1:]-v[:-1])/h
 out=dict(n=n,limited=limited,steps=steps,t=t,max_velocity_rate=change,rms_error=float(np.sqrt(np.mean(err**2))),max_error=float(abs(err).max()),center_u=float(np.interp(.5,y,profile)),max_divergence=float(abs(d).max()))
 df=pd.DataFrame({'y':ref[:,0],'ghia_u':ref[:,1],'model_u':est,'error':err});df.to_csv(f'../cavity_{n}_{int(limited)}.csv',index=False);pd.DataFrame([out]).to_csv(f'../cavity_summary_{n}_{int(limited)}.csv',index=False);print(out,flush=True)
if __name__=='__main__':solve(int(sys.argv[1]),bool(int(sys.argv[2])))
