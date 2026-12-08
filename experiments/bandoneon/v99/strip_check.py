"""Prescribed-motion check against v75 archived transverse strip harmonics.
Not a new CFD run. Matching reed width, thickness, clearance, rest and motion.
"""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
from numba import njit
from numpy.polynomial.legendre import leggauss
@njit
def run(nstep,periods,B,flowmodel,edge_power,outer,table,lmin,lstep):
 rho=1.2;mu=1.81e-5;W=.003;half=W/2;h=.00022;plate=.0025;g0=.0001;cd=.75;P=800.;f=6407.3/11;omega=2*np.pi*f;dt=1/f/nstep
 q=0.;lastV=0.;data=np.zeros((nstep,8));oldcycle=np.zeros_like(data);err=0.
 for n in range(periods*nstep):
  t=(n+.5)*dt;b=B*np.sin(omega*t);bv=B*omega*np.cos(omega*t);z=.0001+b
  overlap=max(0.,min(0.,z+h)-max(-plate,z));sep=max(0.,z,-plate-z-h);g=(g0**edge_power+sep**edge_power)**(1/edge_power)
  inert=rho*.004/g if flowmodel==0 else rho*(overlap/g+np.log1p(2*outer/g)/np.pi)
  res=12*mu*max(g0,overlap)/g**3;loss=rho/(2*(cd*g)**2);oldq=q;zz=q+dt*P/inert;linear=1+dt*res/inert;quad=dt*loss/inert;q=2*zz/(linear+np.sqrt(linear*linear+4*quad*abs(zz)))
  V=q/g;Vdot=(V-lastV)/dt;qdot=(q-oldq)/dt;lastV=V
  idx=max(0.,min((np.log(g/half)-lmin)/lstep,len(table)-1.000001));ii=int(idx);frac=idx-ii;vals=table[ii]*(1-frac)+table[ii+1]*frac
  K0=np.log1p(2*outer/g)/np.pi
  base=-W*P;legacy=base-.32*W*.5*rho*(q/(cd*g))*abs(q/(cd*g))
  steady=base+rho*.5*V*V*vals[0]/np.pi**2*W
  unsteady=steady+rho*(Vdot*half*vals[1]/np.pi-qdot*(vals[2]/np.pi-K0))*W
  k=n%nstep
  if n>=(periods-2)*nstep and n<(periods-1)*nstep:oldcycle[k]=np.array([t,b,bv,2*q,2*q-W*bv,legacy,steady,unsteady])
  if n>=(periods-1)*nstep:data[k]=np.array([t,b,bv,2*q,2*q-W*bv,legacy,steady,unsteady])
 err=np.max(np.abs(data[:,1:]-oldcycle[:,1:]))
 return data,err

def main():
 p=argparse.ArgumentParser();p.add_argument('--coarse',type=Path,required=True);p.add_argument('--fine',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
 d=pd.concat([pd.read_csv(a.coarse),pd.read_csv(a.fine)],ignore_index=True);d=d[(d.n_strips==8)&(d.strip==6)&(d.period==5)].copy();B=200e-6*d.B1.iloc[0]
 d.to_csv(a.out/'cfd_reference.csv',index=False)
 lmin=np.log(1e-4);lmax=np.log(100.);N=4097;step=(lmax-lmin)/(N-1);x,w=leggauss(48);t=(x+1)*.5;s=t**3;wt=w*.5*3*t*t;r=np.exp(np.linspace(lmin,lmax,N))[:,None];lg=np.log(s/(s+r));table=np.stack([(lg**2)@wt,((r+s)*lg)@wt,np.log(2*s/r)@wt],axis=1)
 rows=[];summ=[];f=6407.3/11;omega=2*np.pi*f
 for nstep in [1024,2048,4096]:
  for flowmodel in [0,1]:
   for edge_power in [2.,8.]:
    arr,err=run(nstep,20,B,flowmodel,edge_power,.004,table,lmin,step)
    t=arr[:,0];factor=np.r_[1,np.full(24,2)]/nstep;ph=np.exp(-1j*np.arange(25)[:,None]*omega*t[None,:]);z=factor[:,None]*(ph@arr[:,3:])
    for i,term in enumerate(['q_gap','q_total','F_legacy','F_steady','F_unsteady']):
     for k,v in enumerate(z[:,i]):rows.append(dict(nstep=nstep,flowmodel=flowmodel,edge_power=edge_power,term=term,harmonic=k,real=v.real,imag=v.imag))
     if i>=2:summ.append(dict(nstep=nstep,flowmodel=flowmodel,edge_power=edge_power,term=term,mean_force_N_m=z[0,i].real,F1_real_N_m=z[1,i].real,F1_imag_N_m=z[1,i].imag,work_W_m=np.mean(arr[:,2]*arr[:,i+3]),cycle_difference_max=err))
 pd.DataFrame(rows).to_csv(a.out/'strip_harmonics.csv',index=False);pd.DataFrame(summ).to_csv(a.out/'strip_summary.csv',index=False)
 for (dx,scale),group in d.groupby(['dx_um','dt_scale']):
  x=group[group.harmonic==1].iloc[0];y=group[group.harmonic==0].iloc[0];print('CFD',dx,scale,'mean',y.force_real_N_m,'F1',x.force_real_N_m,x.force_imag_N_m,'power',B*omega/2*x.force_real_N_m,'Q1',x.flow_real_m2_s,x.flow_imag_m2_s)
 print(pd.DataFrame(summ).query('nstep==4096').round(6).to_string(index=False))
if __name__=='__main__':main()
