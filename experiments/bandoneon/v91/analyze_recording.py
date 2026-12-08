"""Analyze a specified sustained 0.6 s window from a simulated or real note.
No calibrated SPL, no inferred bellows pressure, and no claim that sidebands identify leather.
Use the same microphone, position and gain for relative level comparisons.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy.io.wavfile import read
from scipy.signal import resample_poly,find_peaks

def analyze(path,midi,start,modulation=None,channel=0):
    fs,x=read(path)
    if np.issubdtype(x.dtype,np.unsignedinteger):
        x=(x.astype(float)-(np.iinfo(x.dtype).max+1)/2)/((np.iinfo(x.dtype).max+1)/2)
    elif np.issubdtype(x.dtype,np.signedinteger):
        x=x.astype(float)/(-float(np.iinfo(x.dtype).min))
    else:x=x.astype(float)
    if x.ndim==2:x=x[:,channel]
    if not np.isfinite(x).all():raise ValueError("Nonfinite WAV samples")
    if fs!=48000:
        g=math.gcd(fs,48000);x=resample_poly(x,48000//g,fs//g)
    fs=48000;start_sample=round(start*fs);n=round(.6*fs)
    if start_sample<0 or start_sample+n>len(x):raise ValueError("Window not contained in recording")
    s=x[start_sample:start_sample+n];s=s-s.mean()
    nominal=440*2**((midi-69)/12);N=2**18
    hz=np.fft.rfftfreq(N,1/fs);z=np.abs(np.fft.rfft(s*np.hanning(n),N))
    peaks=find_peaks(z)[0];peaks=peaks[abs(hz[peaks]-nominal)<.04*nominal]
    if len(peaks)==0 or np.std(s)<1e-8:raise ValueError("No reliable fundamental candidate")
    j=peaks[np.argmax(z[peaks])];a=np.log(np.maximum(z[j-1:j+2],1e-30))
    offset=np.clip(.5*(a[0]-a[2])/(a[0]-2*a[1]+a[2]),-.5,.5)
    f=(j+offset)*fs/N
    K=int(np.floor((len(s)-1)*f/fs));phase=np.arange(128)/128
    c=np.interp((np.arange(K)[:,None]+phase[None,:])*fs/f,np.arange(len(s)),s)
    c-=c.mean(axis=1,keepdims=True)
    b=np.sqrt(np.mean(c*c,axis=1))
    h=[float(20*np.log10(max(z[abs(hz-i*f)<max(5,.005*i*f)].max(),1e-30)/max(z[j],1e-30))) for i in range(1,9) if i*f+5<fs/2]
    result=dict(path=str(path),midi=midi,start_s=start,window_s=.6,channel=channel,frequency_Hz=float(f),rms_dBFS=float(20*np.log10(np.std(s))),cycle_rms_cv_pct=float(100*np.std(b)/max(np.mean(b),1e-30)),cycle_residual_pct=float(100*np.sum((c-c.mean(axis=0))**2)/max(np.sum(c*c),1e-30)),harmonic_peak_dB=h)
    if modulation is not None:
        if modulation<=10 or f-modulation<=5 or f+modulation+5>=fs/2:raise ValueError("Sideband bands not separable")
        zz=abs(np.fft.rfft(s*np.hanning(n)))**2;hh=np.fft.rfftfreq(n,1/fs)
        fund=zz[abs(hh-f)<5].sum()
        side=sum(zz[abs(hh-(f+sign*modulation))<5].sum() for sign in (-1,1))
        result["sideband_to_fund_dB"]=float(10*np.log10(max(side,1e-30)/max(fund,1e-30)))
        result["modulation_Hz"]=modulation
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("wav",type=Path);p.add_argument("--midi",type=int,required=True);p.add_argument("--start",type=float,required=True);p.add_argument("--modulation",type=float);p.add_argument("--channel",type=int,default=0);a=p.parse_args()
    print(json.dumps(analyze(a.wav,a.midi,a.start,a.modulation,a.channel),indent=2))
