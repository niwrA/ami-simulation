"""Passive cavity transmission sensitivity using archived v95 spectra and WAVs.
A common linear transfer stage, not coupled acoustic feedback or calibrated geometry.
"""
from pathlib import Path
import sys,itertools
import numpy as np,pandas as pd
from scipy.signal import bilinear,sosfilt,tf2sos
from scipy.io.wavfile import read,write
from zipfile import ZipFile
from io import BytesIO
archive=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
with ZipFile(archive) as z:
 data=pd.read_csv(z.open('all_metrics.csv'));real=pd.read_csv(z.open('real_reanalysis.csv'));fs,audio=read(BytesIO(z.read('D2_geometry_comparison.wav')));_,control=read(BytesIO(z.read('C3_geometry_comparison.wav')))
# Volume cm3, aperture mm2, effective neck length mm, Q; exploratory not measured.
G=np.array(list(itertools.product([5,10,20,40],[20,40,80,120,160],[4,8,12,20],[.7,1,2,3,5,10])),float)
rho=1.2;c=343.
C=G[:,0]*1e-6/(rho*c*c);I=rho*G[:,2]*1e-3/(G[:,1]*1e-6);w=1/np.sqrt(I*C);R=w*I/G[:,3]
# Pressure/volume flux circuit: qsource = C dp/dt + qout, p = I dqout/dt + R qout.
# qout/qsource = 1/(1+sRC+s^2 IC). No arbitrary source-specific weighting.
def response(f):
 s=2j*np.pi*np.asarray(f)[None,:];return 1/(1+s*(R*C)[:,None]+s*s*(I*C)[:,None])
def db(h):return 20*np.log10(np.maximum(abs(h),1e-30)/np.maximum(abs(h[...,0:1]),1e-30))
def share(h):return 100*np.sum(abs(h[...,7:])**2,axis=-1)/np.sum(abs(h)**2,axis=-1)
target=np.array([real[real.channel==ch][[f'H{i}_dB' for i in range(1,25)]].median().to_numpy() for ch in [0,1]])
rows=[];summ=[]
for _,r in data[(data.midi==38)&(data.fs==192000)&(data.variant.isin(['reference','aperture_sharp','gap_half']))].iterrows():
 h=10**(r[[f'total_H{i}_dB' for i in range(1,25)]].to_numpy(dtype=float)/20);H=h*response(r.f0_Hz*np.arange(1,25));sh=share(H);err=np.sqrt(np.mean((db(H)[:,None,:]-target[None,:,:])**2,axis=-1));er=err.mean(axis=1)
 for i,g in enumerate(G):rows.append(dict(variant=r.variant,pressure_Pa=r.pressure_Pa,V_cm3=g[0],A_mm2=g[1],L_mm=g[2],Q=g[3],resonance_Hz=w[i]/(2*np.pi),high_pct=sh[i],error_left_dB=err[i,0],error_right_dB=err[i,1],mean_error_dB=er[i],H10_dB=db(H[i])[9],H22_dB=db(H[i])[21]))
 i=np.argmax(sh);j=np.argmin(er);summ.append(dict(variant=r.variant,pressure_Pa=r.pressure_Pa,baseline_high_pct=share(h),baseline_error_dB=np.sqrt(np.mean((db(h)-target)**2,axis=-1)).mean(),max_high_pct=sh[i],max_f_Hz=w[i]/(2*np.pi),max_Q=G[i,3],min_error_dB=er[j],fit_high_pct=sh[j],fit_f_Hz=w[j]/(2*np.pi),fit_Q=G[j,3]))
D=pd.DataFrame(rows);D.to_csv(out/'transfer_grid.csv',index=False);pd.DataFrame(summ).to_csv(out/'transfer_summary.csv',index=False)
fit=D[D.pressure_Pa==800].sort_values('mean_error_dB').iloc[0];mx=D[D.pressure_Pa==800].sort_values('high_pct',ascending=False).iloc[0];print('best fit',fit.to_dict());print('max share',mx.to_dict())
# A second independently constrained screen: limit neck length and cavity dimensions
# to acoustic compactness at f=H24, and check illustrative nominal model geometry.
nom=G[(G[:,0]==10)&(G[:,1]==120)&(G[:,2]==8)];print('nominal resonance',c/(2*np.pi)*np.sqrt(120e-6/(10e-6*.008)))
# Apply exact digital causal filter to complete fixed-gain v95 listening suites.
g=np.array([fit.V_cm3,fit.A_mm2,fit.L_mm,fit.Q]);ci=g[0]*1e-6/(rho*c*c);ii=rho*g[2]*1e-3/(g[1]*1e-6);rr=np.sqrt(ii/ci)/g[3]
b,d=bilinear([1],[ii*ci,rr*ci,1],fs=fs);sos=tf2sos(b,d)
for name,x in [('D2',audio),('C3',control)]:
 y=sosfilt(sos,x.astype(float));assert np.isfinite(y).all() and np.max(abs(y))<1
 write(out/f'{name}_cavity_AB.wav',fs,np.r_[x,np.zeros(fs),y].astype(np.float32));print(name,'peak',np.max(abs(x)),np.max(abs(y)))
# Verify frequency response against exact discrete transform at 24 D2 harmonic frequencies.
from scipy.signal import sosfreqz
f=73.85*np.arange(1,25);_,Hd=sosfreqz(sos,worN=f,fs=fs);s=2j*np.pi*f;Ha=1/(1+s*rr*ci+s*s*ii*ci)
print('discretization max magnitude error dB',np.max(abs(20*np.log10(abs(Hd/Ha)))))
# Fixed geometry results across pressure and both microphone channels, no new fitting.
fixed=D[(D.variant==fit.variant)&(D.V_cm3==fit.V_cm3)&(D.A_mm2==fit.A_mm2)&(D.L_mm==fit.L_mm)&(D.Q==fit.Q)]
fixed.to_csv(out/'fixed_geometry.csv',index=False);print(fixed.to_string(index=False))
# Compare actual recorded channels: relative spectral balance and time variation.
paired=real.pivot(index='start_s',columns='channel',values=[f'H{i}_dB' for i in range(1,25)])
channel=[]
for n in range(1,25):
 a=paired[(f'H{n}_dB',0)];b=paired[(f'H{n}_dB',1)];delta=b-a
 channel.append(dict(harmonic=n,left_p10=a.quantile(.1),left_p90=a.quantile(.9),right_p10=b.quantile(.1),right_p90=b.quantile(.9),right_minus_left_median=delta.median(),right_minus_left_p10=delta.quantile(.1),right_minus_left_p90=delta.quantile(.9)))
pd.DataFrame(channel).to_csv(out/'channel_variation.csv',index=False)
print(pd.DataFrame(channel).loc[[9,21]].to_string(index=False))
