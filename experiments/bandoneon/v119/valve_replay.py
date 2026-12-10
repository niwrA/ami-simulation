"""Prescribed valve motion controls; not a new autonomous model."""
from valve_trial import *
from scipy.signal import butter,sosfiltfilt

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fs',type=int,default=192000);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True);rows=[]
 for name,cl in [('B','slow350'),('C','close200')]:
  f,y,peak,vt=render(FOUNDERS[name],a.fs,650,350,CLOSURES[cl],return_trace=True)
  exact=vt[:,:2,:].copy()
  ff,yy,pp=render(FOUNDERS[name],a.fs,650,350,CLOSURES[cl],fixed=exact)
  # Full externally prescribed trace must reproduce all acoustic samples.
  np.testing.assert_array_equal(y,yy)
  for cut in [None,10.,30.]:
   if cut is None:fx,ya,p=f,y,peak;label='dynamic'
   else:
    g=np.maximum(0.,sosfiltfilt(butter(4,cut,fs=a.fs,output='sos'),vt[:,0,:],axis=-1));v=np.zeros_like(g);v[:,1:]=np.diff(g,axis=-1)*a.fs
    fx,ya,p=render(FOUNDERS[name],a.fs,650,350,CLOSURES[cl],fixed=np.stack((g,v),axis=1));label=f'lowpass{cut:g}'
   s=score(fx);s['loss']+=100*int(p>=.2)
   rows.append(dict(founder=name,closure=cl,fs=a.fs,control=label,**{k:v for k,v in s.items() if k!='response'},**{f'{k}_{i}':v for i,x in enumerate(fx) for k,v in x.items() if not k.startswith('H')}));write(a.out/f'{name}_{label}.wav',48000,ya.astype('float32'));print(name,label,s['loss'],[x['high_harmonic_peak_share_pct'] for x in fx],flush=True)
 pd.DataFrame(rows).to_csv(a.out/'summary.csv',index=False)
if __name__=='__main__':main()
