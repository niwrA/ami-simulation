"""Transient valve sensitivity test, using v0.16 unchanged reed physics."""
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from numba import njit
import csv, subprocess
from bandoneon_v08 import solve as old
ROOT=Path(__file__).parent
# Preserve existing force, add a diagnostic geometric valve alternative.
source=(ROOT/'bandoneon_v16.py').read_text().split('@njit\ndef shared')[1].split('\ndef main():')[0]
source='def shared'+source
source=source.replace('relax=0.):','relax=0.,orifice=False,chamber=30e-6):').replace('C=30e-6/(rho*343**2)','C=chamber/(rho*343**2)')
source=source.replace('  else: qi=(qi+beta*(bell-pu+a*total))/(1+dt*R/(u[i]**2*I)+a*beta)', '''  elif orifice:
   rhs=qi+beta*(bell-pu+a*total)
   lin=1+dt*R/I+a*beta
   quad=beta*rho/(2*(.75*120e-6*u[i])**2)
   qi=2*rhs/(lin+np.sqrt(lin*lin+4*quad*abs(rhs)))
  else: qi=(qi+beta*(bell-pu+a*total))/(1+dt*R/(u[i]**2*I)+a*beta)''')
exec(source)
shared=njit(shared)
def main():
 fs=96000; sr=48000; tt=np.arange(fs*10)/fs; pp=900*np.sin(np.pi*np.clip((tt-.3)/8.8,0,1))**2; D=np.zeros(len(tt)); M=D.copy()
 for f in (369.994,739.988):
  mom,x,q,dp,qo,W,L=old(pp,f,fs,16,.00022,False); D+=np.gradient(mom)*fs/(4*np.pi*343); M+=1.2*np.gradient(qo)*fs/(4*np.pi)
 balance=np.linalg.norm(resample_poly(D,1,2))/np.linalg.norm(resample_poly(M,1,2))
 cases=[('control',False,30e-6,.005),('orifice',True,30e-6,.005),('small_chamber',True,10e-6,.005),('fast_valve',True,30e-6,.001)]
 outs={}; rows=[]
 for rate in (96000,192000,384000):
  t=np.arange(int(rate*1.4))/rate
  for name,ori,ch,opening in cases:
   ramp=lambda a,d:.5-.5*np.cos(np.pi*np.clip((t-a)/d,0,1)); u=np.zeros(len(t))
   for a,h in zip([.2,.6,1.],[.02,.06,.10]): u=np.maximum(u,ramp(a,opening)*(1-ramp(a+h,.005)))
   mom,x,qo,dp,flows,bell,qi=shared(np.full_like(t,2400.),u,rate,16,.005,25.,ori,ch)
   y=resample_poly(np.gradient(mom.sum(axis=0))*rate/(4*np.pi*343)+balance*1.2*np.gradient(qo)*rate/(4*np.pi),1,rate//sr)
   assert np.isfinite(y).all() and np.isfinite(x).all()
   i=int(.6*rate); j=int(.6*sr); z=dp[i:i+int(.01*rate)]; first=y[j:j+int(.01*sr)]; tap=y[j:j+int(.06*sr)]; freq=np.fft.rfftfreq(len(tap),1/sr); spec=abs(np.fft.rfft(tap*np.hanning(len(tap))))**2; bands=[spec[abs(freq-f)<35].sum() for f in (369.994,739.988)]
   row=[rate,name,float(np.max(abs(z))),float(np.max(abs(x[0,i:i+int(.01*rate)]))*1000),float(np.sqrt(np.mean(first**2))),float(np.sqrt(np.mean(tap**2))),float(10*np.log10((bands[1]+1e-30)/(bands[0]+1e-30)))]; rows.append(row); print(row,flush=True)
   if rate==192000: outs[name]=y
 gain=.85/max(np.max(abs(y)) for y in outs.values())
 for name,y in outs.items():
  path=ROOT/f'bandoneon_v17_{name}.wav'; write(path,sr,(gain*y).astype(np.float32)); subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(path),'-b:a','192k',str(path.with_suffix('.mp3'))],check=True)
 with open(ROOT/'bandoneon_v17_metrics.csv','w') as f:
  w=csv.writer(f); w.writerow(['fs','case','peak_reed_pressure_first10ms','lower_peak_mm_first10ms','rms_first10ms','rms_60ms','740_to_370_db']); w.writerows(rows)
if __name__=='__main__':main()
