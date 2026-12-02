"""Bass width and clearance sensitivity; same v18 flow model and radiation balance."""
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from numba import njit
import csv
root=Path(__file__).parent
s=(root/'bandoneon_v18.py').read_text().split('fs=96000; sr=48000;')[0]
s=s.replace('exec(s); shared=njit(shared)', '''s=s.replace('thickness=.00022):','thickness=.00022,width_m=.003,tip_gap=100e-6):').replace('w=.003','w=width_m').replace('35e-6+65e-6*s[j]','35e-6+(tip_gap-35e-6)*s[j]')
exec(s); shared=njit(shared)''')
exec(s)
fs=96000; sr=48000; t=np.arange(fs*2)/fs
u=np.zeros(len(t))
for a,b in [(0.15,.23),(.5,1.5)]:
 ramp=lambda z:.5-.5*np.cos(np.pi*np.clip((t-z)/.005,0,1));u=np.maximum(u,ramp(a)*(1-ramp(b)))
rows=[]; audio={}; balance=.12063170209542971
for f in [73.416,146.832,293.665]:
 for p in [200,500,800]:
  for name,w,g in [('control',.003,100e-6),('wide',.0045,100e-6),('wide_clear',.0045,135e-6)]:
   mom,x,qo,dp,flows,bell,qi=shared(np.full_like(t,p),u,fs,16,0.,0.,f,.0005,w,g)
   y=resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)+balance*1.2*np.gradient(qo)*fs/(4*np.pi),1,2)
   z=y[int(.9*sr):int(1.4*sr)]; q=flows[:,int(.9*fs):int(1.4*fs)].sum(axis=0); freqs=np.fft.rfftfreq(len(z),1/sr); power=abs(np.fft.rfft(z*np.hanning(len(z))))**2
   row=[f,p,name,w,g,np.sqrt(np.mean(z*z)),np.mean(q),np.std(q),np.max(abs(x)),power[freqs<1000].sum()/max(power.sum(),1e-30),np.sqrt(np.mean(y[int(.15*sr):int(.23*sr)]**2))];rows.append(row);audio[f,p,name]=y;print(row,flush=True)
with open(root/'bandoneon_v19_metrics.csv','w') as f:
 w=csv.writer(f);w.writerow(['hz','pa','case','width_m','tip_gap_m','sustain_rms','mean_flow_m3_s','ac_flow_m3_s','peak_displacement_m','fraction_below_1khz','tap_rms']);w.writerows(rows)
gain=.85/max(np.max(abs(y)) for y in audio.values())
for name in ['control','wide','wide_clear']:
 y=np.concatenate([audio[f,p,name] for f in [73.416,146.832,293.665] for p in [200,500,800]])
 write(root/f'bandoneon_v19_{name}.wav',sr,(gain*y).astype(np.float32))
