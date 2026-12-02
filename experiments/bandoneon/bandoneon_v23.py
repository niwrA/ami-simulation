"""Exploratory 2D moving immersed reed edge, split Brinkman projection.
Prescribed translation, not a complete reed. Force per unit span.
"""
from pathlib import Path
import argparse,csv,time
import numpy as np
from bandoneon_v22_projection import Solver,RHO,NU
ROOT=Path(__file__).parent
class Moving(Solver):
 def __init__(self,h,dp):
  nx=round(.0012/h);ny=round(.006/h)
  self.x=(np.arange(nx)+.5-nx/2)*h;self.y=(np.arange(ny)+.5)*h-.002
  X,Y=np.meshgrid(self.x,self.y);fluid=~((X>=50e-6)&(Y>=0)&(Y<.0025));fluid[:,[0,-1]]=False
  super().__init__(fluid,h,dp)
  self.Xv,self.Yv=np.meshgrid(self.x,np.arange(ny+1)*h-.002)
  self.Xu,self.Yu=np.meshgrid(np.arange(nx+1)*h-nx*h/2,self.y)
 def masks(self,z):
  def frac(X,Y):
   h=self.h;fx=np.clip((-50e-6-X+h/2)/h,0,1)
   fy=np.maximum(0,np.minimum(Y+h/2,-z)-np.maximum(Y-h/2,-z-.0004))/h
   return fx*fy
  return frac(self.Xu,self.Yu)*self.iu,frac(self.Xv,self.Yv)*self.iv
 def advance(self,dt,z,zdot,eta):
  super().step(dt)
  h=self.h;u=self.u;v=self.v;cu,cv=self.masks(z);target=-zdot
  du=-u*(dt*cu/eta)/(1+dt*cu/eta);dv=(target-v)*(dt*cv/eta)/(1+dt*cv/eta)
  u+=du;v+=dv;reaction=-RHO*h*h*dv.sum()/dt
  div=(u[:,1:]-u[:,:-1]+v[1:]-v[:-1])/h
  p=np.zeros_like(self.p);p[self.fluid]=self.factor.solve(-RHO*h*h/dt*div[self.fluid])
  u[:,1:-1]-=dt/RHO/h*(p[:,1:]-p[:,:-1])*self.iu[:,1:-1]
  v[1:-1]-=dt/RHO/h*(p[1:]-p[:-1])*self.iv[1:-1]
  v[0]-=2*dt/RHO/h*p[0]*self.iv[0];v[-1]+=2*dt/RHO/h*p[-1]*self.iv[-1]
  self.p+=p
  momentum=RHO*h*h*np.sum(cv*v)
  slip=np.sqrt(np.sum(cv*(v-target)**2)/max(cv.sum(),1))
  return reaction,momentum,slip

def run(h,A,f,cycles,dp,eta,offset):
 s=Moving(h,dp);t=0;T=1/f;duration=cycles*T;hist=[];step=0;sample=0;start=time.time();w=2*np.pi*f
 while t<duration:
  dt=min(.32*h/max(abs(s.u).max(),abs(s.v).max(),1),.18*h*h/NU,duration-t)
  tm=t+dt/2;z=offset+A*np.sin(w*tm);zdot=A*w*np.cos(w*tm)
  force,mom,slip=s.advance(dt,z,zdot,eta);t+=dt;step+=1
  if t>=sample or t>=duration:
   hist.append((tm,z,zdot,force,mom,slip,h*s.v[0].sum(),h*s.v[-1].sum(),max(abs(s.u).max(),abs(s.v).max())))
   sample+=T/400
  if not np.isfinite(force):raise RuntimeError('unstable')
 a=np.array(hist); a=np.column_stack([a,a[:,3]+np.gradient(a[:,4],a[:,0])]); name=f'v23_{h*1e6:g}um_{A*1e3:g}mm_{f:g}Hz_{dp:g}Pa_{eta*1e6:g}us_{offset*1e3:g}offset'
 np.savez_compressed(ROOT/(name+'.npz'),history=a,x=s.x,y=s.y,p=s.p,u=s.u,v=s.v,fluid=s.fluid)
 rows=[]
 for i in range(int(cycles)):
  tt=np.linspace(i*T,(i+1)*T,401);force=np.interp(tt,a[:,0],a[:,9]);vel=-A*w*np.cos(w*tt);work=np.trapz(force*vel,tt)
  mask=(a[:,0]>=i*T)&(a[:,0]<(i+1)*T)
  rows.append([name,i+1,work,np.mean(force),np.mean(a[mask,5]),np.mean(a[mask,6]),np.max(a[mask,8]),step,time.time()-start])
 with (ROOT/'bandoneon_v23_metrics.csv').open('a') as out:
  cw=csv.writer(out)
  if out.tell()==0:cw.writerow(['case','cycle','work_J_per_m','mean_force_N_per_m','mean_slip_m_s','mean_inflow_m2_s','max_face_velocity_m_s','steps','elapsed_s'])
  cw.writerows(rows)
 print(rows,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dx',type=float,default=50);p.add_argument('--amp',type=float,default=.25);p.add_argument('--freq',type=float,default=147);p.add_argument('--cycles',type=float,default=2);p.add_argument('--dp',type=float,default=500);p.add_argument('--eta',type=float,default=.2);p.add_argument('--offset',type=float,default=0);a=p.parse_args();run(a.dx*1e-6,a.amp*1e-3,a.freq,a.cycles,a.dp,a.eta*1e-6,a.offset*1e-3)
