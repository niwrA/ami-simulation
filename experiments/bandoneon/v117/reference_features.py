"""Reference feature extraction, not a transcription or pressure estimator.
Run: python analyse.py --input /mnt/data --out /mnt/data/v116_reference --simulation /mnt/data/v115_research.zip
Requires ffmpeg, numpy, scipy. Source MP4s remain external/private.
"""
import argparse, csv, hashlib, io, json, subprocess, zipfile
from pathlib import Path
import numpy as np
from scipy.io.wavfile import read
from scipy.signal import find_peaks

FS=44100
FILES={
 'IMG_5610.mp4':('R01','register/gesture reference; one buttonboard visible, hand assignment provisional'),
 'IMG_5611(1).mp4':('R02','contrasting register/gesture reference; other buttonboard visible, hand assignment provisional'),
 'IMG_5612(1).mp4':('R03','D2 bass dynamics/roughness reference; related to previously used reference, duplicate identity unverified'),
 'ScreenRecording_12-03-2026 00-55-21_1.mp4':('R04','Oblivion (A. Piazzolla), as labelled on-screen; two-handed performance target, unknown recording chain')}

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()

def decode(p):
 return np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-i',str(p),'-vn','-f','f32le','-ac','2','-ar',str(FS),'-']),np.float32).reshape(-1,2)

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

def broad_features(x,fs):
 hz,z=spectrum(x,fs); p=z*z; mask=(hz>=45)&(hz<=10000); tot=p[mask].sum(); b=[45,120,250,500,1000,2000,4000,8000,10000]
 peaks=find_peaks(z)[0]; peaks=peaks[mask[peaks]]; peaks=peaks[np.argsort(z[peaks])[-6:][::-1]]
 return dict(rms_dbfs=20*np.log10(max(np.std(x),1e-15)),centroid_hz=float((hz[mask]*p[mask]).sum()/max(tot,1e-30)),dominant_peaks_hz=';'.join(f'{hz[j]:.2f}' for j in peaks),**{f'band_{lo}_{hi}_pct':100*p[(hz>=lo)&(hz<hi)].sum()/max(tot,1e-30) for lo,hi in zip(b,b[1:])})

def write_csv(path,rows):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--simulation',type=Path);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 manifest=[];d2=[];broad=[];sim=[]
 for name,(id,role) in FILES.items():
  p=a.input/name;x=decode(p); dur=len(x)/FS
  manifest.append(dict(id=id,filename=name,sha256=sha(p),duration_s=dur,sample_rate=FS,channels=2,role=role,peak_dbfs=float(20*np.log10(max(abs(x).max(),1e-15))),channel_correlation=float(np.corrcoef(x.T)[0,1]),split='development/reference; not independent validation',rights='private research reference; no redistribution assumed'))
  for t in np.arange(0,dur-.25+.00001,.25):
   for ch in range(2):
    win=x[round(t*FS):round((t+.25)*FS),ch]
    broad.append(dict(id=id,start_s=t,channel=ch,**broad_features(win,FS)))
    if id=='R03': d2.append(dict(id=id,start_s=t,channel=ch,group='early' if t<3.5 else ('late' if t>=7.5 else 'middle'),**d2_features(win,FS)))
 if a.simulation:
  with zipfile.ZipFile(a.simulation) as z:
   for founder in ['B','C']:
    for variant in ['coupled','low30','direct199.55']:
     path=f'modal{founder}192/{variant}.wav';fs,x=read(io.BytesIO(z.read(path)))
     for t in [.65,1.5,2.,2.5,3.,3.5,4.]:
      win=x[round(t*fs):round((t+.25)*fs)]
      sim.append(dict(founder=founder,variant=variant,start_s=t,**d2_features(win,fs)))
  write_csv(a.out/'simulation_d2_features.csv',sim)
 write_csv(a.out/'reference_d2_features.csv',d2);write_csv(a.out/'reference_spectral_windows.csv',broad)
 (a.out/'manifest.json').write_text(json.dumps({'version':'v116-reference-intake','references':manifest,'feature_window_s':.25,'notes':['Player reports real bandoneons can be messy, with reeds not always sounding fully together; bass roughness is particularly salient to user. This is qualitative testimony, not a measurement of specific reed states.','Do not use hard minimum per-reed activation globally. Retain physical validity gates and distinguish intended pitch, unwanted dropouts, variable register balance and transient irregularity.','R03 is related to earlier calibration material; exact source hash recorded, duplicate detection across earlier sessions remains pending.','R04 is a performance target; do not treat recorded reverb or microphone response as reed physics.']},indent=2))
 print('D2 selected windows:')
 for label,ts in [('early',[2.75,3.,3.25]),('late',[7.5,7.75,8.,8.25,8.5,8.75,9.,9.25,9.5])]:
  arr=[r for r in d2 if r['start_s'] in ts];print(label,len(arr),{k:np.round(np.percentile([r[k] for r in arr],[10,50,90]),2).tolist() for k in ['f0_hz','f0_to_octave_db','odd_to_even_db','high_harmonic_peak_share_pct','off_grid_energy_pct']})
 for r in sim:
  if r['start_s']==4.: print(r['founder'],r['variant'],{k:round(r[k],2) for k in ['f0_hz','f0_to_octave_db','odd_to_even_db','high_harmonic_peak_share_pct','off_grid_energy_pct']})
 print('rows',len(d2),len(broad),len(sim))
if __name__=='__main__':main()
