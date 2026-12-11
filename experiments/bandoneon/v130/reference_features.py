"""D2 acoustic features from v1.16, without private recording paths."""
import numpy as np

def spectrum(x,fs):
 x=np.asarray(x,float); x=x-x.mean(); n=65536
 w=np.hanning(len(x)); z=np.abs(np.fft.rfft(x*w,n)); hz=np.fft.rfftfreq(n,1/fs)
 return hz,z

def db(a,b): return 10*np.log10(max(a,1e-30)/max(b,1e-30))

def d2_features(x,fs):
 hz,z=spectrum(x,fs); power=z*z
 # Estimate pitch primarily from strong octave-reed harmonics. Does not establish two reed pitches.
 grid=np.arange(69.,77.01,.025); even=np.arange(2,19,2)
 h=np.array([np.interp(grid*k,hz,power) for k in even]); f=float(grid[np.argmax(h.sum(axis=0))]); k=np.arange(1,25)
 peaks=np.array([np.max(power[abs(hz-f*j)<=max(4.,.003*f*j)],initial=1e-30) for j in k]);
 # Acoustic parity is a proxy only: the fundamental reed contributes even harmonics as well.
 harmonic=np.min(abs(hz[:,None]-f*k),axis=1)<=np.maximum(8.,.004*hz)
 band=(hz>=45)&(hz<=f*24)
 ratio=db(peaks[0],peaks[1]); odd=db(peaks[::2].sum(),peaks[1::2].sum()); high=100*peaks[7:].sum()/max(peaks.sum(),1e-30)
 return dict(f0_hz=f,rms_dbfs=20*np.log10(max(np.std(x),1e-15)),f0_to_octave_db=ratio,odd_to_even_db=odd,high_harmonic_peak_share_pct=high,off_grid_energy_pct=100*power[band&~harmonic].sum()/max(power[band].sum(),1e-30),**{f'H{i}_db_re_H2':db(v,peaks[1]) for i,v in enumerate(peaks,1)})

