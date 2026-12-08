import sys,os
from pathlib import Path
import numpy as np,pandas as pd
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from numpy.polynomial.legendre import leggauss
from pressure_kernel import run_pressure
from local_kernel import run_local
root=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True);os.environ['V69_OUT']=str(out);sys.path.insert(0,str(root))
from loading import parameters,ga
SR=48000;GAIN=ga.b.GAIN
LOG_MIN=np.log(1e-4);LOG_MAX=np.log(100.);NGRID=4097;STEP=(LOG_MAX-LOG_MIN)/(NGRID-1)
def integrals(ratio,order):
    x,w=leggauss(order);t=(x+1)*.5;w=w*.5
    s=t**3; weights=w*3*t*t
    r=np.asarray(ratio)[:,None];lg=np.log(s/(s+r));a=lg**2;b=(s+r)*lg;c=np.log(2*s/r)
    return np.stack([a@weights,b@weights,c@weights,(a*(1-s))@weights,(b*(1-s))@weights,(c*(1-s))@weights],axis=1)
def est(x,fs,nom):
 a=x-x.mean();N=2**int(np.ceil(np.log2(len(a)*4)));z=np.abs(np.fft.rfft(a*np.hanning(len(a)),N));hz=np.fft.rfftfreq(N,1/fs);ind=np.flatnonzero(abs(hz-nom)<.15*nom);j=ind[np.argmax(z[ind])];y=np.log(np.maximum(z[j-1:j+2],1e-30));return (j+np.clip(.5*(y[0]-y[2])/(y[0]-2*y[1]+y[2]),-.5,.5))*fs/N if a.std()>1e-10 else np.nan

def spectrum(a,fs,f0):
 a=a-a.mean();N=2**18;hz=np.fft.rfftfreq(N,1/fs);z=abs(np.fft.rfft(a*np.hanning(len(a)),N));h=np.array([z[abs(hz-k*f0)<max(3,.003*k*f0)].max() for k in range(1,25)]);return 20*np.log10(np.maximum(h,1e-30)/max(h[0],1e-30)),100*h*h/max(np.sum(h*h),1e-30)
TABLE=integrals(np.exp(np.linspace(LOG_MIN,LOG_MAX,NGRID)),48)

def case(hand,n,pres,label,fs=192000,duration=1.5):
 model,force_model={'legacy':(0,0),'steady':(0,1),'unsteady':(0,2),'spread_legacy':(1,0),'spread_unsteady':(1,2)}[label];pp,P,m,f=parameters(hand,n);t=np.arange(round(duration*fs))/fs
 ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1));p=pres*ramp(.005,.04);u=ga.area_fraction(.004*ramp(.10,.008)*(1-ramp(duration-.18,.012)),ga.Keyboard())
 args=(p,u,fs,pp[1],pp[2],pp[3],P,m,f,pp[9],pp[13],pp[15],pp[8],pp[16],pp[19],pp[6],pp[7],pp[10],pp[11],np.ones(3,dtype=np.int64),5e-6,.5,np.full((2,3),100.),False)
 res=run_pressure(*args,.0025,.004,8.,model,.004,force_model,TABLE,LOG_MIN,STEP);mom,x,q,dp,power,work,forces=res
 assert all(np.isfinite(v).all() for v in res)
 y=GAIN*resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)+.35*1.2*np.gradient(q)*fs/(4*np.pi),1,fs//SR);assert np.isfinite(y).all() and np.max(abs(y))<1
 sl=slice(round((duration-.65)*fs),round((duration-.22)*fs));sy=slice(round((duration-.65)*SR),round((duration-.22)*SR));f0=est(x[0,0,sl],fs,f[0,0]);f1=est(x[1,0,sl],fs,f[1,0]);sig=y[sy];rms=20*np.log10(max(sig.std(),1e-30));row=dict(hand=hand,midi=n,pressure_Pa=pres,model=label,fs=fs,rms_dBFS=rms,f0_Hz=f0,octave_mismatch_Hz=f1-2*f0,mean_dp_Pa=dp[sl].mean(),mean_flow_L_s=q[sl].mean()*1000,peak_B1_over_length=np.max(abs(x[0,0,sl]))/pp[1][0],split=bool(pp[19]))
 for voice in range(2):
  for mode in range(3):
   row[f'v{voice}_m{mode}_rms_um']=np.std(x[voice,mode,sl])*1e6
   for k,term in enumerate(['chamber','local_steady','local_unsteady','drag']):
    row[f'v{voice}_m{mode}_{term}_uW']=work[voice,mode,k,sl].mean()*1e6
    row[f'v{voice}_m{mode}_{term}_force_rms_mN']=forces[voice,mode,k,sl].std()*1000
 row['work_sum_residual_W']=np.max(abs(power-work.sum(axis=2)))
 if np.isfinite(f0) and rms>-80:
  h,e=spectrum(sig,SR,f0);row.update(H8_24_pct=e[7:].sum(),H10_dB=h[9],H22_dB=h[21]);row.update({f'H{i+1}_dB':v for i,v in enumerate(h)})
  J=mom[:,sl].sum(axis=0);row['jet_derivative_over_rms_per_cycle']=np.std(np.gradient(J)*fs)/(max(np.std(J),1e-30)*f0)
  hz=np.fft.rfftfreq(len(sig),1/SR);z=abs(np.fft.rfft((sig-sig.mean())*np.hanning(len(sig))))**2;k=np.round(hz/f0);b=(hz>=50)&(hz<=8000);mask=(k>=1)&(abs(hz-k*f0)<=12);row['off_harmonic_pct']=100*z[b&~mask].sum()/max(z[b].sum(),1e-30)
 return row,y.astype('float32'),res,args
if __name__=='__main__':
 ratios=np.geomspace(.0001,100,101);a=integrals(ratios,48);b=integrals(ratios,96);print('quadrature max abs difference',np.max(abs(a-b)),flush=True)
 row,y,res,args=case('left',38,800,'legacy',duration=.8);old=run_local(*args,.0025,.004,8.,0,.004);print('baseline exact',all(np.array_equal(a,b) for a,b in zip(old,res[:5])),'work residual',row['work_sum_residual_W'],flush=True)
 rows=[]
 tasks=[('left',n,p,l,192000) for n in [38,48] for p in [200,500,800] for l in ['legacy','steady','unsteady','spread_unsteady']]+[('left',38,800,l,384000) for l in ['unsteady','spread_unsteady']]+[('right',n,p,l,192000) for n in [84,93] for p in [500,800] for l in ['legacy','unsteady']]
 for hand,n,p,l,fs in tasks:
  try:
   r,y,_,_=case(hand,n,p,l,fs);rows.append(r);pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False);print(hand,n,p,l,fs,round(r['rms_dBFS'],2),round(r.get('H8_24_pct',-1),3),round(r['v0_m0_local_unsteady_uW'],2),flush=True)
   if fs==192000:write(out/f'{hand}_{n}_{p}_{l}.wav',SR,y)
  except Exception as e:print('FAILED',hand,n,p,l,fs,repr(e),flush=True)
