"""Passive two-cavity acoustic ladder: common volume-flow transmission.
Grid calibration on first non-overlapping group of real windows; held-out later group.
"""
from pathlib import Path
import sys,itertools
import numpy as np,pandas as pd
from scipy.signal import bilinear,sosfilt,tf2sos,sosfreqz
from scipy.io.wavfile import read,write
from zipfile import ZipFile
from io import BytesIO
archive=Path(sys.argv[1]);out=Path(sys.argv[2]);rho=1.2;c=343.
with ZipFile(archive) as z:
 data=pd.read_csv(z.open('all_metrics.csv'));real=pd.read_csv(z.open('real_reanalysis.csv'));fs,audio=read(BytesIO(z.read('D2_geometry_comparison.wav')))
G=np.array(list(itertools.product([5,10,20,40],[40,80,120,160],[4,8,16],[1,3,5,10])),float)
C=G[:,0]*1e-6/(rho*c*c);I=rho*G[:,2]*1e-3/(G[:,1]*1e-6);R=np.sqrt(I/C)/G[:,3];i,j=np.indices((len(G),len(G))).reshape(2,-1)
# p2=Z2*qout, q12=(1+s*C2*Z2)*qout, p1=p2+Z1*q12,
# qin=q12+s*C1*p1. Zj=Rj+s*Ij.
# qout/qin=1/(1+s*(C1+C2)*Z2+s*C1*Z1+s^2*C1*C2*Z1*Z2).
c1,c2=C[i],C[j];r1,r2=R[i],R[j];l1,l2=I[i],I[j]
D=np.stack([np.ones(len(i)),(c1+c2)*r2+c1*r1,(c1+c2)*l2+c1*l1+c1*c2*r1*r2,c1*c2*(r1*l2+r2*l1),c1*c2*l1*l2],axis=1)
# Positive R,L,C: continuous energy dE/dt=p1*qin-R1*q12^2-R2*qout^2.
# Audit polynomial stability independently using Routh-Hurwitz for quartic.
assert np.all(D>0) and np.all(D[:,3]*D[:,2]>D[:,4]*D[:,1]) and np.all(D[:,3]*D[:,2]*D[:,1]>D[:,4]*D[:,1]**2+D[:,3]**2*D[:,0])
cols=[f'H{k}_dB' for k in range(1,25)]
def targets(r):return np.array([r[r.channel==ch][cols].median().to_numpy() for ch in [0,1]])
train=targets(real[real.start_s<=8.375]);test=targets(real[real.start_s>=8.625]);alltarget=targets(real)
print('train/test windows per channel',len(real[real.start_s<=8.375])//2,len(real[real.start_s>=8.625])//2)
def db(h):return 20*np.log10(np.maximum(abs(h),1e-30)/np.maximum(abs(h[...,0:1]),1e-30))
def share(h):return 100*np.sum(abs(h[...,7:])**2,axis=-1)/np.sum(abs(h)**2,axis=-1)
def error(h,t):return np.sqrt(np.mean((db(h)[:,None,:]-t[None,:,:])**2,axis=-1)).mean(axis=-1)
def response(f):
 s=2j*np.pi*f;return 1/(D@np.stack([s**k for k in range(5)]))
rows=[];best=[]
for _,r in data[(data.midi==38)&(data.fs==192000)&(data.pressure_Pa==800)&(data.variant.isin(['reference','aperture_sharp','gap_half']))].iterrows():
 h=10**(r[[f'total_H{k}_dB' for k in range(1,25)]].to_numpy(float)/20);H=h*response(r.f0_Hz*np.arange(1,25));sh=share(H);er=error(H,train);et=error(H,test)
 for cap in [3,5,10]:
  elig=np.flatnonzero((G[i,3]<=cap)&(G[j,3]<=cap));a=elig[np.argmin(er[elig])];b=elig[np.argmax(sh[elig])]
  for label,k in [('best_training_fit',a),('max_high_share',b)]:
   row=dict(variant=r.variant,Q_cap=cap,criterion=label,train_error_dB=er[k],heldout_error_dB=et[k],high_pct=sh[k],H10_dB=db(H[k])[9],H22_dB=db(H[k])[21],V1_cm3=G[i[k],0],A1_mm2=G[i[k],1],L1_mm=G[i[k],2],Q1=G[i[k],3],V2_cm3=G[j[k],0],A2_mm2=G[j[k],1],L2_mm=G[j[k],2],Q2=G[j[k],3],index=k)
   rows.append(row)
S=pd.DataFrame(rows);S.to_csv(out/'two_cavity_summary.csv',index=False);fit=S[(S.criterion=='best_training_fit')&(S.Q_cap==10)].sort_values('train_error_dB').iloc[0];print('best',fit.to_dict())
print(S[(S.criterion=='best_training_fit')&(S.variant=='aperture_sharp')].to_string(index=False))
k=int(fit['index']);den=D[k];roots=np.roots(den[::-1]);assert np.all(roots.real<0)
# Matched single-note segments from v95 combined audio. 3 clips per pressure; each 1.5s, gap .25s, group gap .5s.
parts=[];fixed=[];b,a=bilinear([1],den[::-1],fs=fs);sos=tf2sos(b,a)
for p in [200,500,800]:
 r=data[(data.midi==38)&(data.fs==192000)&(data.pressure_Pa==p)&(data.variant==fit.variant)].iloc[0]
 h=10**(r[[f'total_H{n}_dB' for n in range(1,25)]].to_numpy(float)/20);H=h*response(r.f0_Hz*np.arange(1,25))[k]
 fixed.append(dict(pressure_Pa=p,high_pct=share(H),baseline_high_pct=share(h),train_error_dB=error(H[None,:],train)[0],heldout_error_dB=error(H[None,:],test)[0],H10_dB=db(H)[9],H22_dB=db(H)[21]))
 start=round(((p==500)*5.75+(p==800)*11.5+['reference','gap_half','aperture_sharp'].index(fit.variant)*1.75)*fs);x=audio[start:start+round(1.5*fs)];y=sosfilt(sos,x.astype(float));assert len(x)==round(1.5*fs) and np.isfinite(y).all() and np.max(abs(y))<1
 parts.extend([x,np.zeros(fs//4),y,np.zeros(fs//2)])
write(out/'D2_two_cavity_AB.wav',fs,np.concatenate(parts).astype(np.float32));pd.DataFrame(fixed).to_csv(out/'two_cavity_fixed.csv',index=False)
_,Hd=sosfreqz(sos,worN=73.85*np.arange(1,25),fs=fs);Ha=response(73.85*np.arange(1,25))[k];print('digital magnitude max error dB',max(abs(20*np.log10(abs(Hd/Ha)))));print('poles',roots);print(pd.DataFrame(fixed).to_string(index=False))
