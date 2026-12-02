from calibrate import *
import bandoneon_spatial as sp
from scipy.signal import fftconvolve
from scipy.io.wavfile import read

def main():
 with open(a.ROOT/'score.csv') as file:ev=[(r['hand'],int(r['midi']),float(r['open_s']),float(r['close_s'])) for r in csv.DictReader(file)]
 t=np.arange(FS*20)/FS;p=480+60*np.sin(2*np.pi*t/2.1)
 for start in sorted(set(start for h,n,start,e in ev if e-start<.11)):
  z=t-start;p+=260*np.exp(-np.where(z<0,-z/.018,z/.04))
 p+=190*np.exp(-((t-16.95)/.19)**2);p*=1-.55*(.5-.5*np.cos(np.pi*np.clip((t-18.7)/.75,0,1)));p=np.clip(p,200,800)
 N=22*SR;room={k:np.zeros((N,2)) for k in ['old','new']};mono={k:np.zeros(N) for k in room};rows=[]
 tt=np.arange(2*FS)/FS;uu=a.valve(tt,[(.15,.23),(.5,1.5)])
 for n in sorted(set(n for h,n,_,_ in ev if h=='L')):
  f=440*2**((n-69)/12);target=np.array([f,2*f]); tune=np.ones(2)
  for i in range(5):
   y,s,x,q=simulate(f,np.full_like(tt,500),uu,tune); measured=pitch(x,f); cents=1200*np.log2(measured/target)
   if np.max(abs(cents))<.7 or i==4:break
   tune=np.clip(tune*target/measured,.9,1.15)
  rows.append([n,f,*tune,*cents]);print(rows[-1],flush=True)
  intervals=[(start,e) for h,nn,start,e in ev if h=='L' and nn==n];lo=max(0,int((min(start for start,e in intervals)-.1)*FS)//2*2);hi=min(len(t),int((max(e for start,e in intervals)+.5)*FS)//2*2);u=a.valve(t[lo:hi],intervals)
  src=np.array([2-.27,2.76+((n%4)-1.5)*.018,.77+((n%5)-2)*.012]);r=np.linalg.norm(src-sp.HEAD);delay=round(r/343*SR);ir=.5*(sp.kernel(src,0,'free')+sp.kernel(src,0,'dry'));start=lo//2
  for k,scale in [('old',np.ones(2)),('new',tune)]:
   y,*_=simulate(f,p[lo:hi],u,scale);mono[k][start+delay:start+delay+len(y)]+=y/r
   for ear in range(2):
    z=fftconvolve(y,ir[:,ear]);end=min(N,start+len(z));room[k][start:end,ear]+=z[:end-start]
 gain=float(np.genfromtxt(a.ROOT/'music_levels.csv',delimiter=',',names=True,dtype=None,encoding=None)['gain'][0]);sr,mix=read(ROOT.parent/'v35/music_combined_room.wav');sr,bass=read(ROOT.parent/'v35/music_combined_bass.wav');err=np.max(abs(bass-gain*mono['old']));print('baseline error',err,flush=True);assert err<1e-6
 new=mix.astype(float)+gain*(room['new']-room['old']);print('peak',np.max(abs(new)),'bass change dB',20*np.log10(old.rms(mono['new'])/old.rms(mono['old'])),flush=True);assert np.max(abs(new))<1
 write(ROOT/'music_tuned_room.wav',SR,new.astype('float32'));write(ROOT/'music_tuned_bass.wav',SR,(gain*mono['new']).astype('float32'))
 with open(ROOT/'music_tuning.csv','w') as file:w=csv.writer(file);w.writerow(['midi','target_hz','lower_scale','upper_scale','lower_cents','upper_cents']);w.writerows(rows)
if __name__=='__main__':main()
