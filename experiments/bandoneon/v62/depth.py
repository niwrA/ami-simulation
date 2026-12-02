"""Continuous button-depth stress tests, v0.62. Unchanged reed physics and gain."""
from pathlib import Path
import sys,os,csv,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write,read
OUT=Path(os.environ.get('V62_OUT',str(Path(__file__).resolve().parent)))
ROOT=Path(os.environ.get('BANDONEON_LEGACY',str(OUT/'repo/experiments/bandoneon')))
os.environ['BANDONEON_LEGACY']=str(ROOT)
sys.path.insert(0,str(ROOT/'v61'));sys.path.insert(0,str(ROOT/'v58'))
from mechanism import Keyboard,area_fraction
import benchmark as b
K=Keyboard(); FS=b.FS; SR=b.SR; GAIN=b.GAIN
from numba import njit
src=b.A.r.src.replace('flows=xx.copy()','flows=xx.copy(); inlet=np.zeros(len(p))').replace('out[i]=qo;dp[i]=pressure','out[i]=qo;dp[i]=pressure;inlet[i]=qi').replace('return mom,xx,out,dp,flows','return mom,xx,out,dp,flows,inlet')
exec(src)
def sim(hand,n,p,x,strategy='curtain'):
 pp=list(b.A.args(hand,n)[0]);k,v0,_=b.A.a.calibration();pp[10]=np.array([k,k]);pp[11]=np.array([2*v0,v0]);pp[12]=b.A.a.thresholded_drag
 u=area_fraction(x,K,strategy);mom,xx,qo,dp,flows,qi=solve_with_strategy(p,u,FS,*pp)
 y=resample_poly(np.gradient(mom.sum(axis=0))*FS/(4*np.pi*343)+.35*1.2*np.gradient(qo)*FS/(4*np.pi),1,4)
 assert np.isfinite(y).all(); return y,xx,dp,qi,u

def pitch(a,f,fs):
 a=a-a.mean()
 if a.std()<1e-6:return float('nan')
 v=abs(np.fft.rfft(a*np.hanning(len(a)),n=2**int(np.ceil(np.log2(len(a)*4)))));nfft=2*(len(v)-1);lo=int(.94*f*nfft/fs);hi=int(1.06*f*nfft/fs)+1;j=lo+np.argmax(v[lo:hi]);l=np.log(np.maximum(v[j-1:j+2],1e-100));den=l[0]-2*l[1]+l[2];frac=.5*(l[0]-l[2])/den if den<0 else 0;return (j+frac)*fs/nfft

def save(name,y):
 assert np.max(abs(y*GAIN))<1;write(OUT/(name+'.wav'),SR,(GAIN*y).astype('float32'))

def stair(case):
 h,n,pressure=case; levels=[0,.25,.5,1,2,3,4,3,2,1,.5,.25,0];d=.65;trans=.035;t=b.tvec(len(levels)*d);x=np.zeros_like(t);prior=0
 for i,depth in enumerate(levels):
  z=t-i*d;sel=(z>=0)&(z<d);x[sel]=(prior+(depth-prior)*.5*(1-np.cos(np.pi*np.clip(z[sel]/trans,0,1))))*.001;prior=depth
 p=np.full_like(t,float(pressure));y,xx,dp,qi,u=sim(h,n,p,x);name=f'{h}_{n}_{pressure}_steps';save(name,y);rows=[];f=440*2**((n-69)/12)
 for i,depth in enumerate(levels):
  a=(i+1)*d-.24;c=(i+1)*d-.04;sl=slice(round(a*FS),round(c*FS));sy=slice(round(a*SR),round(c*SR));hz=[pitch(xx[r,sl],f*(r+1),FS) for r in range(2)];rows.append(dict(hand=h,midi=n,pressure_pa=pressure,phase='up' if i<=6 else 'down',depth_mm=depth,area_fraction=float(u[sl].mean()),rms=b.rms(y[sy]),reed0_sd_mm=xx[0,sl].std()*1000,reed1_sd_mm=xx[1,sl].std()*1000,hz0=hz[0],hz1=hz[1],cents0=1200*np.log2(hz[0]/f),beat_hz=abs(hz[1]-2*hz[0]),mean_reed_dp_pa=dp[sl].mean(),mean_inlet_ml_s=qi[sl].mean()*1e6))
 print(name,'full',rows[6]['rms'],'1mm down',rows[9]['rms'],flush=True);return rows

def special(case):
 h,n,mode=case;t=b.tvec(6.5);p=np.full_like(t,500.);x=np.interp(t,[0,.2,2.7,3.3,5.8,6.3],[0,0,4,4,0,0])*.001
 if mode=='mod':
  x=np.interp(t,[0,.2,.3,1.3,2,5.8,6.2],[0,0,4,4,1,1,0])*.001; x+=np.where((t>=2)&(t<5.8),.0002*np.sin(2*np.pi*4*(t-2)),0)
 y,xx,dp,qi,u=sim(h,n,p,x);save(f'{h}_{n}_{mode}',y); rows=[]
 for sec in np.arange(.25,6.5,.25):
  sl=slice(round((sec-.12)*FS),round((sec+.12)*FS));sy=slice(round((sec-.12)*SR),round((sec+.12)*SR));rows.append(dict(hand=h,midi=n,mode=mode,center_s=sec,depth_mm=x[sl].mean()*1000,rms=b.rms(y[sy]),pressure_pa=dp[sl].mean(),inlet_ml_s=qi[sl].mean()*1e6))
 print('special',h,n,mode,flush=True);return rows

def csvsave(name,rows):
 with (OUT/name).open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def main():
 t=b.tvec(.06);p=np.full_like(t,500.);x=np.interp(t,[0,.005,.01,.05,.06],[0,0,4,4,0])*.001
 y,xx,dp,qi,u=sim('right',67,p,x);yr,xr,dpr=b.sim('right',67,p,u);err=float(np.max(abs(y-yr)));assert err<1e-12;print('equivalence',err,flush=True)
 cases=[(h,n,p) for h,n in [('left',60),('right',67),('right',84)] for p in (200,500,800)]
 with ProcessPoolExecutor(max_workers=4) as pool:
  rows=[]
  for res in pool.map(stair,cases):rows+=res;csvsave('depth.csv',rows)
  sp=[]
  for res in pool.map(special,[('left',60,'ramp'),('right',67,'ramp'),('right',84,'ramp'),('right',67,'mod')]):sp+=res;csvsave('trajectories.csv',sp)
 t=b.tvec(5.5);p=np.full_like(t,500.);fixed=np.interp(t,[0,.15,.17,5.1,5.12],[0,0,4,4,0])*.001;vary=np.interp(t,[0,.15,.17,1.2,2.3,3.3,4.4,5.1,5.12],[0,0,4,4,.5,.5,4,4,0])*.001
 g,_,_,_,_=sim('right',67,p,fixed);c,_,_,_,_=sim('right',60,p,fixed);v,_,_,_,_=sim('right',64,p,vary);e,_,_,_,_=sim('right',64,p,fixed);save('chord_fixed',g+c+e);save('chord_selective',g+c+v);save('chord_variable_stem',v)
 rr=[]
 for center in [.8,2.8,4.8]:
  s=slice(round((center-.2)*SR),round((center+.2)*SR));rr.append(dict(center_s=center,variable_E4_rms=b.rms(v[s]),fixed_E4_rms=b.rms(e[s]),fixed_C4_G4_rms=b.rms((c+g)[s])))
 csvsave('chord.csv',rr)
 for h,n in [('left',60),('right',67),('right',84)]:
  clips=[read(OUT/f'{h}_{n}_{p}_steps.wav')[1] for p in [200,500,800]];write(OUT/f'{h}_{n}_comparison.wav',SR,np.concatenate([np.pad(y,(0,SR//2)) for y in clips]).astype('float32'))
 (OUT/'settings.json').write_text(json.dumps(dict(fs=FS,sr=SR,gain=GAIN,levels_mm=[0,.25,.5,1,2,3,4,3,2,1,.5,.25,0],step_seconds=.65,transition_seconds=.035,pressure_cases=[200,500,800],equivalence_peak_error=err,pressure_prescribed=True,keyboard_geometry_provisional=True),indent=2))
if __name__=='__main__':main()
