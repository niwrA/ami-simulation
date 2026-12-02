from radiation import *
import bandoneon_spatial as sp
from scipy.signal import fftconvolve
from scipy.io.wavfile import read

def main():
 with open(c.a.ROOT/'score.csv') as file:ev=[(r['hand'],int(r['midi']),float(r['open_s']),float(r['close_s'])) for r in csv.DictReader(file)]
 t=np.arange(FS*20)/FS;p=480+60*np.sin(2*np.pi*t/2.1)
 for start in sorted(set(start for h,n,start,e in ev if e-start<.11)):
  z=t-start;p+=260*np.exp(-np.where(z<0,-z/.018,z/.04))
 p+=190*np.exp(-((t-16.95)/.19)**2);p*=1-.55*(.5-.5*np.cos(np.pi*np.clip((t-18.7)/.75,0,1)));p=np.clip(p,200,800)
 N=22*SR;room=np.zeros((N,2));mono=np.zeros(N);base=np.zeros(N);tunes=np.loadtxt(ROOT.parent/'v37/music_tuning.csv',delimiter=',',skiprows=1)
 for n,f,lo_t,hi_t,*_ in tunes:
  n=int(n); intervals=[(start,e) for h,nn,start,e in ev if h=='L' and nn==n];lo=max(0,int((min(start for start,e in intervals)-.1)*FS)//2*2);hi=min(len(t),int((max(e for start,e in intervals)+.5)*FS)//2*2);u=c.a.valve(t[lo:hi],intervals)
  src=np.array([2-.27,2.76+((n%4)-1.5)*.018,.77+((n%5)-2)*.012]);r=np.linalg.norm(src-sp.HEAD);delay=round(r/343*SR);ir=.5*(sp.kernel(src,0,'free')+sp.kernel(src,0,'dry'));start=lo//2
  d,m,*_=sources(f,p[lo:hi],u,[lo_t,hi_t]); y=d+c.b.BALANCE*m;base[start+delay:start+delay+len(y)]+=y/r;delta=(.35-c.b.BALANCE)*m;mono[start+delay:start+delay+len(y)]+=delta/r
  for ear in range(2):
   z=fftconvolve(delta,ir[:,ear]);end=min(N,start+len(z));room[start:end,ear]+=z[:end-start]
  print(n,flush=True)
 gain=float(np.genfromtxt(c.a.ROOT/'music_levels.csv',delimiter=',',names=True,dtype=None,encoding=None)['gain'][0]);_,old=read(ROOT.parent/'v37/music_tuned_room.wav');_,bass=read(ROOT.parent/'v37/music_tuned_bass.wav');_,treble=read(ROOT.parent/'v34/v34_music_treble.wav');err=np.max(abs(bass-gain*base));assert err<1e-6,err
 new=old.astype(float)+gain*room;nb=bass.astype(float)+gain*mono;assert np.max(abs(new))<1
 write(ROOT/'music_intermediate_room.wav',SR,new.astype('float32'));write(ROOT/'music_intermediate_bass.wav',SR,nb.astype('float32'))
 print('bass change',20*np.log10(rms(nb)/rms(bass)),'old ratio',20*np.log10(rms(bass)/rms(treble)),'new ratio',20*np.log10(rms(nb)/rms(treble)),'peak',np.max(abs(new)),'baseline error',err,flush=True)
if __name__=='__main__':main()
