"""Finite torsional kick at established pressure, not a player gesture. Tests decay/growth."""
from multimode import *
import inspect
src=inspect.getsource(run.py_func).replace('def run(', 'def kicked(').replace('enabled,asym):','enabled,asym,kick,kick_index):').replace('total=flow-np.sum(area*v)','if i==kick_index: v[0,2]+=kick*2*np.pi*f[0,2]\n        total=flow-np.sum(area*v)')
exec(src)
if __name__=='__main__':
 out=Path(os.environ['V68_OUT']); rows=[]; clips=[]
 fs=384000; pp,P,m,f=parameters('right',74); t=np.arange(round(1.3*fs))/fs;u=np.clip((t-.05)/.005,0,1)*np.clip((1.22-t)/.005,0,1)
 for pressure in [400,600,800]:
  p=np.full_like(t,float(pressure))
  for kick in [0.,20e-6]:
   mom,x,qo,dp,pow=kicked(p,u,fs,pp[1],pp[2],pp[3],P,m,f,pp[9],pp[13],pp[15],pp[8],pp[16],pp[19],pp[6],pp[7],pp[10],pp[11],np.ones(3,dtype=np.int64),0.,kick,round(.8*fs));y=resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)+.35*1.2*np.gradient(qo)*fs/(4*np.pi),1,8)
   assert np.isfinite(y).all();clips.append(np.r_[y,np.zeros(12000)]);write(out/f'kick_{pressure}_{int(kick*1e6)}um.wav',48000,(ga.b.GAIN*y).astype('float32'))
   for ms0,ms1 in [(0,2),(2,5),(5,10),(10,20),(20,50),(50,100)]:
    z=x[0,2,round((.8+ms0/1000)*fs):round((.8+ms1/1000)*fs)];rows.append(dict(pressure_Pa=pressure,kick_um=kick*1e6,start_ms=ms0,end_ms=ms1,torsion_rms_um=np.sqrt(np.mean(z*z))*1e6))
   print(pressure,kick,rows[-1],flush=True)
 pd.DataFrame(rows).to_csv(out/'perturb.csv',index=False);write(out/'perturb_comparison.wav',48000,(ga.b.GAIN*np.concatenate(clips)).astype('float32'))
