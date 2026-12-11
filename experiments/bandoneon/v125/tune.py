"""One fixed first-mode frequency correction per reed. No output pitch shifting.
Existing-note calibration from v123 C_base separate exercise; missing notes use
isolated 550 Pa held note. Corrections capped at 25 cents. Higher modes unchanged.
"""
import csv,json,sys
from pathlib import Path
import numpy as np
from long_render import setup,NOTES,run_block,pitch,area_fraction,HERE
from poly_trial import args

def main():
 prior=json.loads((HERE/'tuning_v124.json').read_text());src=Path(sys.argv[1]);rows=list(csv.DictReader(src.open()));gs,settings=setup('C_base');out={};fs=96000
 for j,(h,n) in enumerate(NOTES):
  key=f'{h}_{n}'
  if key in prior:
   out[key]=prior[key];continue
  target=440*2**((n-69)/12);rr=[r for r in rows if r['hand']==h and int(r['midi'])==n and r['status']=='scored'];source='v123 C_base separate score'
  if rr:
   lower=np.array([float(r['cents']) for r in rr]);f0=target*2**(lower/1200);upper=1200*np.log2((2*f0+np.array([float(r['octave_error_hz']) for r in rr]))/(2*target));c=np.array([np.median(lower),np.median(upper)])
  else:
   source='isolated 550 Pa 0.9 s hold at 96 kHz';t=np.arange(round(.9*fs))/fs;ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1));p=550*ramp(.005,.04);u=area_fraction(.004*ramp(.08,.008))[None,:]
   s=(*args([gs[j]]),.02,.005,1.,.04,np.zeros(1,dtype=np.int64),np.full(1,.75),np.ones(1),np.ones(1,dtype=np.int64),np.zeros(1,dtype=np.int64),np.full(1,350.),np.full(1,80.),np.full(1,3.),np.full(1,.15));z,_=run_block(p,u,fs,*s,None);x=z[1][0,:,0,round(.6*fs):round(.85*fs)];assert min(x.std(axis=1))>1e-6
   c=1200*np.log2(np.array([pitch(x[r],fs,gs[j][5][r,0]) for r in range(2)])/(target*np.array([1,2])))
  delta=np.clip(-c,-25,25);out[f'{h}_{n}']=dict(measured_cents=c.tolist(),correction_cents=delta.tolist(),scale=(2**(delta/1200)).tolist(),source=source,count=len(rr) or 1);print(h,n,c,delta,flush=True)
 (HERE/'tuning.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
