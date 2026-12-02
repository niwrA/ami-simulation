"""Matched register energy audit, SI units. No alteration to archived solver."""
from pathlib import Path
import sys,csv
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from numba import njit
ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT.parent/'v56'))
import render as r
import scan
FS=192000; SR=48000; a=r.g.c.a; b=r.g.c.b
src=r.src.replace('active,split):','active,split,length):').replace('rho*.004/A','rho*length/A').replace('rho*.004/ae','rho*length/ae')
src=src.replace('flows=xx.copy()','flows=xx.copy(); work=np.zeros((2,6,len(p))); inlet=np.zeros(len(p))')
src=src.replace('force=0.;momentum=0.;fr=0.;w=W[r]','force=0.;drag=0.;momentum=0.;fr=0.;w=W[r]')
src=src.replace('force+=extra_loss(v[r]*phi,coefficient[r],threshold[r])*dx[r]*phi;','localdrag=extra_loss(v[r]*phi,coefficient[r],threshold[r])*dx[r]*phi;force+=localdrag;drag+=localdrag;')
src=src.replace('v[r]=(v[r]+dt*(force-area[r]*pressure-k[r]*x[r])/M[r])/(1+dt*c[r]/M[r]);x[r]+=dt*v[r];','''oldx=x[r];oldv=v[r];v[r]=(v[r]+dt*(force-area[r]*pressure-k[r]*x[r])/M[r])/(1+dt*c[r]/M[r]);x[r]+=dt*v[r];
            work[r,0,i]=(force-drag)*v[r];work[r,1,i]=-area[r]*pressure*v[r];work[r,2,i]=drag*v[r];work[r,3,i]=-c[r]*v[r]**2;work[r,4,i]=(.5*M[r]*(v[r]**2-oldv**2)+.5*k[r]*(x[r]**2-oldx**2))/dt;work[r,5,i]=(.5*k[r]*(x[r]-oldx)**2-.5*M[r]*(v[r]-oldv)**2)/dt;''')
src=src.replace('out[i]=qo;dp[i]=pressure','out[i]=qo;dp[i]=pressure;inlet[i]=qi').replace('return mom,xx,out,dp,flows','return mom,xx,out,dp,flows,work,inlet')
exec(src)
TUNES={int(x['midi']):np.array([float(x['tune0']),float(x['tune1'])]) for x in csv.DictReader(open(ROOT.parent/'v56/scan_metrics.csv'))}
anchors=np.vstack(([38,73.416,*np.loadtxt(ROOT.parent/'v37/tuning.csv',delimiter=',',skiprows=1)[0,1:],0,0],np.loadtxt(ROOT.parent/'v37/music_tuning.csv',delimiter=',',skiprows=1)))
def args(hand,n):
 f=440*2**((n-69)/12)
 if hand=='left':
  L,W,H,P,M,_=b.geometry(f,'profile');rest=L*.01;rest[0]*=2;k,v0,_=a.calibration();tune=np.array([np.interp(n,anchors[:,0],anchors[:,j]) for j in [2,3]])
  return (f,L,W,H,P,M,120e-6,10e-6,100e-6,rest,np.array([k,k]),np.array([2*v0,v0]),a.thresholded_drag,np.array([2.,1.]),tune,35e-6,150e-6,np.array([1.,2.]),np.ones(2),False),.35
 L,W,H,P,M=a.music.uniform(f,.00022);rest=np.clip(.01*L,60e-6,250e-6)
 return (f,L,W,H,P,M,120e-6,10e-6,40e-6,rest,np.zeros(2),np.zeros(2),a.no_extra_loss,np.ones(2),TUNES.get(n,np.ones(2)),25e-6,75e-6,np.array([1.,2.]),np.ones(2),True),b.BALANCE

def rms(x):return np.sqrt(np.mean(x*x))
def run(hand,n,length=.004,fs=FS,pressure=500,seconds=1.05,drag_mode="legacy"):
 params,legacy=args(hand,n)
 if drag_mode!="legacy":
  pp=list(params);k,v0,_=a.calibration()
  if drag_mode=="off":pp[10]=np.zeros(2);pp[12]=a.no_extra_loss
  elif drag_mode=="bass_drag":pp[10]=np.array([k,k]);pp[11]=np.array([2*v0,v0]);pp[12]=a.thresholded_drag
  params=tuple(pp)
 f,L,W,H,P,M=params[:6];t=np.arange(round(seconds*fs))/fs;u=a.valve(t,[(.03,.13),(.36,.86)]);p=np.full_like(t,float(pressure));mom,x,qo,dp,flows,work,qi=solve_with_strategy(p,u,fs,*params,length)
 d=resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343),1,fs//SR);m=resample_poly(1.2*np.gradient(qo)*fs/(4*np.pi),1,fs//SR);sl=slice(int(.62*fs),int(.83*fs));sy=slice(int(.62*SR),int(.83*SR));xx=x[:,sl];ds=d[sy];ms=m[sy];w=work[:,:,sl].mean(axis=2);err=np.max(abs(w[:,4]-w[:,:4].sum(axis=1)-w[:,5]));assert err<1e-8,err
 vals=dict(hand=hand,midi=n,drag_mode=drag_mode,hz=f,length_mm=length*1000,fs=fs,pressure_pa=pressure,L0_mm=L[0]*1000,L1_mm=L[1]*1000,sd0_mm=xx[0].std()*1000,sd1_mm=xx[1].std()*1000,peak0_over_L=np.max(abs(xx[0]))/L[0],peak1_over_L=np.max(abs(xx[1]))/L[1],qin_mean_Ls=qi[sl].mean()*1000,pneumatic_mW=np.mean(p[sl]*qi[sl])*1000,slot_ac_Ls=flows[:,sl].sum(axis=0).std()*1000,outlet_ac_Ls=qo[sl].std()*1000,dp_mean_Pa=dp[sl].mean(),dp_ac_Pa=dp[sl].std(),dipole_rms=rms(ds),outlet_rms=rms(ms),corr=np.corrcoef(ds,ms)[0,1],legacy_mix=legacy,legacy_rms=rms(ds+legacy*ms),common_012_rms=rms(ds+b.BALANCE*ms),common_035_rms=rms(ds+.35*ms),common_100_rms=rms(ds+ms),mechanical_identity_error_W=err)
 for i in range(2):
  for j,key in enumerate(['jet','pressure','drag','linear_damping','energy_change','integration_residual']):vals[f'{key}{i}_mW']=w[i,j]*1000
  vals[f'cents{i}']=1200*np.log2(r.g.c.peak(xx[i],f*(i+1),fs)/(f*(i+1))) if xx[i].std()>1e-7 else np.nan
 return d,m,vals

def main():
 layout=set((h,n) for h,_,_,n in scan.layout()); notes=[36,48,57,60,64,67,69,71,81,88,90,93];cases=sorted((h,n) for h,n in layout if n in notes);rows=[];clips={k:[] for k in ['legacy','common_012','common_035','common_100']}
 for h,n in cases:
  d,m,v=run(h,n);rows.append(v);print(h,n,'baseline',v['legacy_rms'],v['sd0_mm'],flush=True)
  for key,g in [('legacy',v['legacy_mix']),('common_012',b.BALANCE),('common_035',.35),('common_100',1.)]:clips[key].append(d+g*m)
  with open(ROOT/'audit.csv','w') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 gain=min(r.GAIN,.95/max(np.max(abs(y)) for ys in clips.values() for y in ys));
 for name,ys in clips.items():write(ROOT/f'{name}.wav',SR,(gain*np.concatenate([np.pad(y,(0,SR*3//2-len(y))) for y in ys])).astype('float32'))
 with open(ROOT/'manifest.csv','w') as f:w=csv.writer(f);w.writerow(['hand','midi','start_s','gain']);w.writerows([[h,n,i*1.5,gain] for i,(h,n) in enumerate(cases)])
 print('gain',gain,'cases',len(cases),flush=True)
 for h,n in [('left',36),('left',60),('right',60),('right',69),('right',81),('right',90)]:
  if (h,n) not in layout:continue
  for length in [.002,.008]:
   d,m,v=run(h,n,length);rows.append(v);print(h,n,length,'rms',v['legacy_rms'],'sd',v['sd0_mm'],flush=True)
   with open(ROOT/'audit.csv','w') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
