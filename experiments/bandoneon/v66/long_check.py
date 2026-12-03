from geometry_audit import *
from scipy.signal import butter,sosfiltfilt,hilbert

def run(task):
 n,p,v=task;t=b.tvec(3.0);u=area_fraction(.004*np.clip((t-.05)/.005,0,1),Keyboard());y,x,dp,pp=simulate(n,t,np.full_like(t,float(p)),u,v);sl=slice(int(.9*FS),int(2.8*FS));r=dict(midi=n,pressure=p,variant=v,**stats(x[:,sl],dp[sl],pp));f=pp[0];z=sosfiltfilt(butter(3,[2*f-35,2*f+35],fs=SR,btype='bandpass',output='sos'),y);env=np.abs(hilbert(z))[int(.9*SR):int(2.8*SR)];r['octave_envelope_cv']=np.std(env)/np.mean(env);r['rms']=b.rms(y[int(.9*SR):int(2.8*SR)]);return r,y
if __name__=='__main__':
 fixed((75,480,'current'));rows=[];clips={'current':[],'historical_gap':[]}
 with ProcessPoolExecutor(max_workers=4) as pool:
  for r,y in pool.map(run,[(n,p,v) for n,p in [(74,480),(74,540),(74,600),(75,480),(75,600),(75,800)] for v in clips]):
   rows.append(r);clips[r['variant']].append(np.r_[y,np.zeros(SR//4)]);pd.DataFrame(rows).to_csv(D/'long.csv',index=False);print(r,flush=True)
 for v,c in clips.items():write(D/f'{v}_long.wav',SR,(b.GAIN*np.concatenate(c)).astype('float32'))
