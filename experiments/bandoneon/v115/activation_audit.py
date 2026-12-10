"""Diagnostic reed-activation features; thresholds are exploratory, not validated instrument requirements."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.io.wavfile import read

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('directory',type=Path);ap.add_argument('--min-normalized',type=float,default=.001);ap.add_argument('--min-ratio',type=float,default=.1);ap.add_argument('--min-f0-db',type=float,default=-20);a=ap.parse_args()
 D=json.loads((Path(__file__).parent/'d2_parameters.json').read_text());length=np.array(D['length']);target=440*2**((D['midi']-69)/12)
 rows=list(csv.DictReader((a.directory/'metrics.csv').open()));out=[];audio={}
 for r in rows:
  if 'r0_m0_rms_um' not in r:raise ValueError('modal metrics required')
  case=r['case'];amp=np.array([float(r[f'r{k}_m0_rms_um']) for k in range(2)])*1e-6/length
  ratio=min(amp)/max(max(amp),1e-30)
  if case not in audio:audio[case]=read(a.directory/(case+'.wav'))
  fs,y=audio[case];i=round(float(r['start_s'])*fs);x=y[i:i+round(.2*fs)].astype(float);z=abs(np.fft.rfft((x-x.mean())*np.hanning(len(x)),65536));hz=np.fft.rfftfreq(65536,1/fs)
  peaks=[np.max(z[abs(hz-k*target)<.13*k*target],initial=1e-30) for k in (1,2)];db=20*np.log10(max(peaks[0],1e-30)/max(peaks[1],1e-30))
  paired=r.get('gate_applicable','True')=='True'
  out.append(dict(case=case,start_s=r['start_s'],lower_rms_over_length=amp[0],upper_rms_over_length=amp[1],min_to_max_ratio=ratio,f0_to_octave_peak_db=db,paired_applicable=paired,original_gate=r['gate'],diagnostic_pass=bool(min(amp)>=a.min_normalized and ratio>=a.min_ratio and db>=a.min_f0_db) if paired else 'not_applicable'))
 with (a.directory/'activation.csv').open('w',newline='') as file:w=csv.DictWriter(file,fieldnames=out[0].keys());w.writeheader();w.writerows(out)
if __name__=='__main__':main()
