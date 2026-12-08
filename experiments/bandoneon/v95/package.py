from pathlib import Path
import numpy as np,pandas as pd,zipfile,hashlib
from scipy.io.wavfile import read,write
p=Path(__file__).parent
for n,variants,label,pressures in [(38,['reference','gap_half','aperture_sharp'],'D2',[200,500,800]),(48,['reference','gap_half','aperture_linear'],'C3',[500,800])]:
 parts=[]
 for pres in pressures:
  for v in variants:
   sr,y=read(p/f'D{n}_{pres}_{v}.wav');assert sr==48000 and np.isfinite(y).all() and np.max(np.abs(y))<1
   parts.extend([y,np.zeros(sr//4,np.float32)])
  parts.append(np.zeros(sr//2,np.float32))
 write(p/f'{label}_geometry_comparison.wav',sr,np.concatenate(parts))
a=pd.read_csv(p/'all_metrics.csv');assert len(a)==56 and not a.duplicated(['midi','pressure_Pa','variant','fs']).any()
# concise results without 144 spectral fields
cols=['midi','pressure_Pa','variant','fs','rms_dBFS','f0_Hz','octave_mismatch_Hz','mean_flow_L_s','mean_dp_Pa','reed0_peak_over_length','reed1_peak_over_length','total_H2_dB','total_H4_dB','total_H10_dB','total_H22_dB','H8_24_pct','off_harmonic_pct']
a[cols].to_csv(p/'summary.csv',index=False)
files=['README.md','experiment.py','geometry_kernel.py','refine.py','source_audit.py','package.py','all_metrics.csv','summary.csv','real_reanalysis.csv','source_audit.csv','D2_geometry_comparison.wav','C3_geometry_comparison.wav']
with zipfile.ZipFile(p/'v95_research.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in files:z.write(p/f,f)
 assert z.testzip() is None
print('archive',p/'v95_research.zip',(p/'v95_research.zip').stat().st_size)
print('sha256',hashlib.sha256((p/'v95_research.zip').read_bytes()).hexdigest())
