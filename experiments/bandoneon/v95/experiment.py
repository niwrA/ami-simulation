"""One factor reed geometry sensitivity. Run with V69 directory argument."""
import os,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.signal import resample_poly
from scipy.io.wavfile import read,write
root=Path(sys.argv[1]);out=Path(sys.argv[2]);os.environ['V69_OUT']=str(out);sys.path.insert(0,str(root))
from loading import parameters,run,ga
src=(root/'loading.py').read_text();src=src[:src.index('\ndef parameters(')].split('@njit\ndef run(')[1];src='from numba import njit\nimport numpy as np\n@njit\ndef run_geometry('+src
src=src.replace('modal_q,tip_exact):','modal_q,tip_exact,plate,path,edge_power):').replace('-.0025','-plate').replace('rho*.004/A','rho*path/A').replace('rho*.004/ae','rho*path/ae').replace('g=np.sqrt(gbase**2+sep**2)','g=(gbase**edge_power+sep**edge_power)**(1/edge_power)').replace('gg=np.sqrt(ge**2+se**2)','gg=(ge**edge_power+se**edge_power)**(1/edge_power)')
(out/'geometry_kernel.py').write_text(src);sys.path.insert(0,str(out));from geometry_kernel import run_geometry
FS=192000; SR=48000; GAIN=ga.b.GAIN
VAR={'reference':(2.5,1,1,4,2),'plate_1p5':(1.5,1,1,4,2),'plate_3p5':(3.5,1,1,4,2),'gap_half':(2.5,.5,1,4,2),'gap_1p5':(2.5,1.5,1,4,2),'set_half':(2.5,1,.5,4,2),'set_1p5':(2.5,1,1.5,4,2),'path_2':(2.5,1,1,2,2),'path_6':(2.5,1,1,6,2),'aperture_linear':(2.5,1,1,4,1),'aperture_sharp':(2.5,1,1,4,8)}
def spectrum(a,fs,f0):
 a=a-a.mean();N=2**18;hz=np.fft.rfftfreq(N,1/fs);z=abs(np.fft.rfft(a*np.hanning(len(a)),N));h=np.array([z[abs(hz-k*f0)<max(3,.003*k*f0)].max() for k in range(1,25)])
 return 20*np.log10(np.maximum(h,1e-30)/max(h[0],1e-30)),100*h*h/max(np.sum(h*h),1e-30)
def estimate(a,fs,nom):
 a=a-a.mean();N=2**int(np.ceil(np.log2(max(len(a)*4,1024))));hz=np.fft.rfftfreq(N,1/fs);z=abs(np.fft.rfft(a*np.hanning(len(a)),N));idx=np.flatnonzero(abs(hz-nom)<.15*nom);j=idx[np.argmax(z[idx])]
 if a.std()<1e-10:return np.nan
 y=np.log(np.maximum(z[j-1:j+2],1e-30));return (j+np.clip(.5*(y[0]-y[2])/(y[0]-2*y[1]+y[2]),-.5,.5))*fs/N
def case(n,pres,variant,fs=FS,duration=1.5):
 plate,gap,setting,path,edge=VAR[variant];pp,P,m,f=parameters('left',n);t=np.arange(round(duration*fs))/fs
 ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1))
 p=pres*ramp(.005,.04);u=ga.area_fraction(.004*ramp(.10,.008)*(1-ramp(duration-.18,.012)),ga.Keyboard())
 args=(p,u,fs,pp[1],pp[2],pp[3],P,m,f,pp[9]*setting,pp[13],pp[15]*gap,pp[8]*gap,pp[16]*gap,pp[19],pp[6],pp[7],pp[10],pp[11],np.ones(3,dtype=np.int64),5e-6,.5,np.full((2,3),100.),False)
 result=run_geometry(*args,plate*.001,path*.001,edge);mom,x,q,dp,power=result
 a=np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343);b=.35*1.2*np.gradient(q)*fs/(4*np.pi)
 y=GAIN*resample_poly(a+b,1,fs//SR);assert np.isfinite(y).all() and np.isfinite(x).all()
 sl=slice(round((duration-.65)*fs),round((duration-.22)*fs));sy=slice(round((duration-.65)*SR),round((duration-.22)*SR));f0=estimate(x[0,0,sl],fs,f[0,0]);f1=estimate(x[1,0,sl],fs,f[1,0]);sig=y[sy];rms=20*np.log10(max(sig.std(),1e-30))
 row=dict(midi=n,pressure_Pa=pres,variant=variant,fs=fs,rms_dBFS=rms,f0_Hz=f0,octave_Hz=f1,octave_mismatch_Hz=f1-2*f0,mean_flow_L_s=q[sl].mean()*1000,mean_dp_Pa=dp[sl].mean(),reed0_peak_over_length=np.max(abs(x[0,0,sl]))/pp[1][0],reed1_peak_over_length=np.max(abs(x[1,0,sl]))/pp[1][1])
 if np.isfinite(f0) and rms>-80:
  for label,s,rate in [('total',sig,SR),('jet',a[sl],fs),('volume',b[sl],fs)]:
   h,e=spectrum(s,rate,f0)
   for i in range(24):row[f'{label}_H{i+1}_dB']=h[i];row[f'{label}_H{i+1}_pct']=e[i]
  row['H8_24_pct']=sum(row[f'total_H{i}_pct'] for i in range(8,25))
  z=abs(np.fft.rfft((sig-sig.mean())*np.hanning(len(sig))))**2;hz=np.fft.rfftfreq(len(sig),1/SR);k=np.round(hz/f0);band=(hz>=50)&(hz<=8000);mask=(k>=1)&(abs(hz-k*f0)<=12)
  row['off_harmonic_pct']=100*z[band&~mask].sum()/max(z[band].sum(),1e-30)
 return row,y.astype('float32'),result,args
if __name__=='__main__':
 out.mkdir(exist_ok=True,parents=True)
 r,y,res,args=case(38,800,'reference',duration=.8)
 old=run(*args);print('baseline differences', [float(np.max(abs(a-b))) for a,b in zip(res,old)],flush=True)
 rows=[]
 for n in [38,48]:
  for v in VAR if n==38 else ['reference','plate_1p5','gap_half','set_half','path_2','aperture_linear']:
   for p in [200,500,800] if n==38 else [500,800]:
    row,y,_,_=case(n,p,v);rows.append(row);write(out/f'D{n}_{p}_{v}.wav',SR,y)
    pd.DataFrame(rows).to_csv(out/'geometry_metrics.csv',index=False)
   print(n,v,flush=True)
