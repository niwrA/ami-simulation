"""Compare phase-sensitive reduced force over archived 16-strip coarse CFD.
No optimization; tests same fixed geometry and closure as strip_check.
"""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
from numpy.polynomial.legendre import leggauss
from strip_check import run

def main():
 p=argparse.ArgumentParser();p.add_argument('--coarse',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 d=pd.read_csv(a.coarse);d=d[(d.n_strips==16)&(d.dx_um==100)&(d.dt_scale==1)&(d.period==5)].copy();assert d.strip.nunique()==16
 lmin=np.log(1e-4);lmax=np.log(100.);N=4097;step=(lmax-lmin)/(N-1);x,w=leggauss(48);t=(x+1)*.5;s=t**3;wt=w*.5*3*t*t;r=np.exp(np.linspace(lmin,lmax,N))[:,None];lg=np.log(s/(s+r));table=np.stack([(lg**2)@wt,((r+s)*lg)@wt,np.log(2*s/r)@wt],axis=1)
 rows=[];f=6407.3/11;omega=2*np.pi*f;nstep=4096
 for i,g in d.groupby('strip'):
  B=200e-6*g.B1.iloc[0];F=g[g.harmonic==1].iloc[0];F1=F.force_real_N_m+1j*F.force_imag_N_m;mean=g[g.harmonic==0].force_real_N_m.iloc[0]
  for fm in [0,1]:
   arr,err=run(nstep,20,B,fm,8.,.004,table,lmin,step);ph=np.exp(-1j*omega*arr[:,0]);z=2/nstep*ph@arr[:,5:8]
   for j,term in enumerate(['legacy','steady','unsteady']):
    rows.append(dict(strip=i,s=F.s,B1=F.B1,drift=F.drift,flowmodel=fm,term=term,CFD_F1_real_N_m=F1.real,CFD_F1_imag_N_m=F1.imag,CFD_mean_N_m=mean,pred_F1_real_N_m=z[j].real,pred_F1_imag_N_m=z[j].imag,pred_mean_N_m=arr[:,5+j].mean(),CFD_work_W_m=B*omega/2*F1.real,pred_work_W_m=B*omega/2*z[j].real))
 df=pd.DataFrame(rows);df.to_csv(a.out/'axial_force_comparison.csv',index=False)
 for (m,t),g in df.groupby(['flowmodel','term']):
  ref=g.CFD_F1_real_N_m+1j*g.CFD_F1_imag_N_m;pred=g.pred_F1_real_N_m+1j*g.pred_F1_imag_N_m
  print(m,t,'complex RMS error',np.sqrt(np.mean(abs(pred-ref)**2)),'mean load MAE',np.mean(abs(g.pred_mean_N_m-g.CFD_mean_N_m)),'summed work ratio',g.pred_work_W_m.sum()/g.CFD_work_W_m.sum(),'positive work strips',sum(g.pred_work_W_m>0),'CFD positive',sum(g.CFD_work_W_m>0))
 print('CFD max drift',df.drift.max())
if __name__=='__main__':main()
