"""Replace only v56 treble with shared drag/radiation diagnostic, preserving the bass."""
from audit import *
import bandoneon_spatial as sp
from scipy.signal import fftconvolve
from scipy.io.wavfile import read

def main():
 with open(ROOT.parent/'v34/score.csv') as f:ev=[(z['hand'],int(z['midi']),float(z['open_s']),float(z['close_s'])) for z in csv.DictReader(f)]
 t=np.arange(FS*20)/FS;p=480+60*np.sin(2*np.pi*t/2.1)
 for start in sorted(set(start for h,n,start,e in ev if e-start<.11)):
  z=t-start;p+=260*np.exp(-np.where(z<0,-z/.018,z/.04))
 p+=190*np.exp(-((t-16.95)/.19)**2);p*=1-.55*(.5-.5*np.cos(np.pi*np.clip((t-18.7)/.75,0,1)));p=np.clip(p,200,800)
 N=22*SR;oldroom=np.zeros((N,2));newroom=oldroom.copy();oldmono=np.zeros(N);newmono=oldmono.copy();ratio=FS//SR;k,v0,_=a.calibration()
 for n in sorted(set(n for h,n,start,e in ev if h=='R')):
  params,legacy=args('right',n);intervals=[(start,e) for h,nn,start,e in ev if h=='R' and nn==n];src=np.array([2+.27,2.76+((n%4)-1.5)*.018,.77+((n%5)-2)*.012]);dist=np.linalg.norm(src-sp.HEAD);delay=round(dist/343*SR);ir=.5*(sp.kernel(src,0,'free')+sp.kernel(src,0,'dry'))
  lo=max(0,int((min(start for start,e in intervals)-.1)*FS)//ratio*ratio);hi=min(len(t),int((max(e for start,e in intervals)+.5)*FS)//ratio*ratio);u=a.valve(t[lo:hi],intervals)
  cache=ROOT/'music_cache';cache.mkdir(exist_ok=True)
  for case,room,mono in [('old',oldroom,oldmono),('new',newroom,newmono)]:
   pp=list(params);g=legacy
   if case=='new':pp[10]=np.array([k,k]);pp[11]=np.array([2*v0,v0]);pp[12]=a.thresholded_drag;g=.35
   cp=cache/f'{n}_{case}.npy'
   if cp.exists():y=np.load(cp)
   else:
    mom,x,qo,dp,flows=r.solve_with_strategy(p[lo:hi],u,FS,*pp);y=resample_poly(np.gradient(mom.sum(axis=0))*FS/(4*np.pi*343)+g*1.2*np.gradient(qo)*FS/(4*np.pi),1,ratio);np.save(cp,y)
   start=lo//ratio;mono[start+delay:start+delay+len(y)]+=y/dist
   for ear in range(2):
    z=fftconvolve(y,ir[:,ear]);end=min(N,start+len(z));room[start:end,ear]+=z[:end-start]
  print('music',n,flush=True)
 gain=float(list(csv.DictReader(open(ROOT.parent/'v56/music_verification.csv')))[0]['gain']);_,old=read(ROOT.parent/'v56/music_room.wav');_,stem=read(ROOT.parent/'v56/music_treble.wav');err=np.max(abs(stem-gain*oldmono));print('old mono stem error',err,flush=True);assert err<1e-6
 new=old.astype(float)+gain*(newroom-oldroom);scale=min(1.,.98/max(np.max(abs(old)),np.max(abs(new))));write(ROOT/'music_reference.wav',SR,(old*scale).astype('float32'));write(ROOT/'music_shared.wav',SR,(new*scale).astype('float32'));write(ROOT/'music_shared_treble.wav',SR,(gain*scale*newmono).astype('float32'))
 with open(ROOT/'music_verification.csv','w') as f:w=csv.writer(f);w.writerow(['old_treble_max_error','old_treble_rms','new_treble_rms','new_music_peak','common_gain']);w.writerow([err,np.std(oldmono),np.std(newmono),np.max(abs(new))*scale,gain*scale])
 print('new/old treble dB',20*np.log10(np.std(newmono)/np.std(oldmono)), 'peak',np.max(abs(new))*scale,'gain',gain*scale,flush=True)
if __name__=='__main__':main()
