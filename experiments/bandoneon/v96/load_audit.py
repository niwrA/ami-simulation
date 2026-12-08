"""Estimate pressure back-loading of candidate cavity if driven by original outlet AC flow.
Diagnostic one-way replay only. No reed re-solution, no DC loss prediction.
"""
import sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.signal import resample_poly
# arguments: v69 directory, results dir, extracted v95 source dir
out=Path(sys.argv[2]);sys.path.insert(0,sys.argv[3]);import experiment as e
fit=pd.read_csv(out/'two_cavity_summary.csv');fit=fit[(fit.criterion=='best_training_fit')&(fit.Q_cap==10)].sort_values('train_error_dB').iloc[0]
rho=1.2;c=343.
def params(k):
 C=fit[f'V{k}_cm3']*1e-6/(rho*c*c);I=rho*fit[f'L{k}_mm']*1e-3/(fit[f'A{k}_mm2']*1e-6);R=np.sqrt(I/C)/fit[f'Q{k}'];return C,I,R
C1,I1,R1=params(1);C2,I2,R2=params(2)
rows=[]
for p in [500,800]:
 row,y,result,args=e.case(38,p,fit.variant);mom,xx,q,dp,pow=result;F=e.FS
 sl=slice(round(.85*F),round(1.28*F));a=q[sl];d=dp[sl];t=np.arange(len(a))/F;freq=row['f0_Hz']*np.arange(1,25);win=np.hanning(len(a));s=2j*np.pi*freq
 H=2*np.exp(-s[:,None]*t)@((a-a.mean())*win)/win.sum()
 Z2=R2+s*I2;Z1=R1+s*I1;Zin=(Z1+Z2/(1+s*C2*Z2))/(1+s*C1*(Z1+Z2/(1+s*C2*Z2)))
 assert np.min(Zin.real)>=0
 hp=Zin*H
 rows.append(dict(pressure_Pa=p,mean_reed_dp_Pa=d.mean(),reed_dp_rms_Pa=d.std(),mean_outlet_L_s=a.mean()*1000,outlet_ac_rms_L_s=a.std()*1000,estimated_additional_pressure_rms_Pa=np.sqrt(np.sum(abs(hp)**2)/2),max_pressure_harmonic_Pa=max(abs(hp)),max_pressure_harmonic_Hz=freq[np.argmax(abs(hp))],min_real_impedance=Zin.real.min()))
 print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv(out/'load_audit.csv',index=False)
