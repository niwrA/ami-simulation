"""Prescribed-motion sensitivity only, not a spontaneous instability prediction."""
from multimode import *
import inspect
src=inspect.getsource(run.py_func).replace('def run(', 'def prescribed(').replace('enabled,asym):','enabled,asym,amp):').replace('total=flow-np.sum(area*v)','''for mode in range(1,3):
            if amp[mode-1]>0:
                w0=2*np.pi*f[0,mode]; ar=amp[mode-1]*p[i]/800.; da=0. if i==0 else amp[mode-1]*(p[i]-p[i-1])*fs/800.
                x[0,mode]=ar*np.sin(w0*i*dt);v[0,mode]=ar*w0*np.cos(w0*i*dt)+da*np.sin(w0*i*dt)
        total=flow-np.sum(area*v)''').replace('if enabled[mode]:','if enabled[mode] and not (r==0 and mode>0 and amp[mode-1]>0):')
exec(src)
if __name__=='__main__':
 out=Path(os.environ['V68_OUT']); rows=[]; clips=[]
 fs=192000; pp,P,m,f=parameters('right',74); t=np.arange(round(6.4*fs))/fs;p=np.interp(t,[0,.15,2.65,3.55,6.05,6.4],[0,0,800,800,0,0]);u=np.clip((t-.05)/.005,0,1)*np.clip((6.3-t)/.005,0,1)
 for name,amp in [('control',[0.,0.]),('bending20',[20.,0.]),('torsion20',[0.,20.]),('torsion50',[0.,50.])]:
  mom,x,qo,dp,pow=prescribed(p,u,fs,pp[1],pp[2],pp[3],P,m,f,pp[9],pp[13],pp[15],pp[8],pp[16],pp[19],pp[6],pp[7],pp[10],pp[11],np.ones(3,dtype=np.int64),0.,np.array(amp)*1e-6);y=resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)+.35*1.2*np.gradient(qo)*fs/(4*np.pi),1,4)
  assert np.isfinite(y).all();clips.append(np.r_[y,np.zeros(24000)]);write(out/f'sensitivity_{name}.wav',48000,(ga.b.GAIN*y).astype('float32'))
  for pressure in [200,400,600,800]:
   center=.15+pressure/320 if pressure<800 else 3.0;sl=slice(round((center-.12)*48000),round((center+.12)*48000)); sig=y[sl]; hz,ps=welch(sig,48000,nperseg=4096); rms=np.sqrt(np.mean(sig**2));total=ps.sum(); centroid=(hz*ps).sum()/max(total,1e-30); high=ps[hz>=3000].sum()/max(total,1e-30)
   rows.append(dict(case=name,pressure_Pa=pressure,rms=rms,centroid_Hz=centroid,fraction_energy_above_3kHz=high,B2_dry_Hz=f[0,1],T1_dry_Hz=f[0,2]))
  pd.DataFrame(rows).to_csv(out/'sensitivity.csv',index=False);print(name,'peak',max(abs(y)),rows[-1],flush=True)
 write(out/'sensitivity_comparison.wav',48000,(ga.b.GAIN*np.concatenate(clips)).astype('float32'))
