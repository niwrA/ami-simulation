from run import *
from scipy.signal import fftconvolve
import bandoneon_spatial as sp
from scipy.io.wavfile import read

def main():
    with open(a.ROOT/'score.csv') as f:ev=[(r['hand'],int(r['midi']),float(r['open_s']),float(r['close_s'])) for r in csv.DictReader(f)]
    t=np.arange(FS*20)/FS;p=480+60*np.sin(2*np.pi*t/2.1)
    for start in sorted(set(start for h,n,start,e in ev if e-start<.11)):
        z=t-start;p+=260*np.exp(-np.where(z<0,-z/.018,z/.04))
    p+=190*np.exp(-((t-16.95)/.19)**2);p*=1-.55*(.5-.5*np.cos(np.pi*np.clip((t-18.7)/.75,0,1)));p=np.clip(p,200,800)
    N=22*SR; room={k:np.zeros((N,2)) for k in ['control','combined']};mono={k:np.zeros(N) for k in room}
    for h,n in sorted(set((h,n) for h,n,start,e in ev if h=='L')):
        intervals=[(start,e) for hh,nn,start,e in ev if (hh,nn)==(h,n)];lo=max(0,int((min(start for start,e in intervals)-.1)*FS)//2*2);hi=min(len(t),int((max(e for start,e in intervals)+.5)*FS)//2*2);u=a.valve(t[lo:hi],intervals);f=440*2**((n-69)/12)
        src=np.array([2-.27,2.76+((n%4)-1.5)*.018,.77+((n%5)-2)*.012]);r=np.linalg.norm(src-sp.HEAD);delay=round(r/343*SR);ir=.5*(sp.kernel(src,0,'free')+sp.kernel(src,0,'dry'));start=lo//2
        for k in room:
            y,*_=simulate(k,p[lo:hi],u,f);mono[k][start+delay:start+delay+len(y)]+=y/r
            for ear in range(2):
                z=fftconvolve(y,ir[:,ear]);end=min(N,start+len(z));room[k][start:end,ear]+=z[:end-start]
        print(n,flush=True)
    gain=float(np.genfromtxt(a.ROOT/'music_levels.csv',delimiter=',',names=True,dtype=None,encoding=None)['gain'][0]);sr,old=read(a.ROOT/'v34_music_cfd_drag_room.wav');sr,oldbass=read(a.ROOT/'v34_music_cfd_drag_bass.wav');assert sr==SR
    err=np.max(abs(oldbass-gain*mono['control']));print('baseline bass max error',err,flush=True);assert err<1e-6
    new=old.astype(float)+gain*(room['combined']-room['control']);assert np.max(abs(new))<1
    write(ROOT/'music_combined_room.wav',SR,new.astype('float32'));write(ROOT/'music_combined_bass.wav',SR,(gain*mono['combined']).astype('float32'))
    print('bass change dB',20*np.log10(rms(mono['combined'])/rms(mono['control'])),'peak',np.max(abs(new)),flush=True)
if __name__=='__main__':main()
