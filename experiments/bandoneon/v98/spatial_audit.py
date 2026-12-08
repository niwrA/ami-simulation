"""Diagnostic: distinguish the two octave-voice jet sources from outlet source.
Not a radiation model; no arbitrary weighting applied to listening outputs."""
from experiment import case, out, SR, GAIN
import numpy as np,pandas as pd
from scipy.linalg import eigh
from scipy.signal import resample_poly
from scipy.io.wavfile import write
import itertools
rows=[];harm=[]
for n,p,label in [(38,500,'fixed4'),(38,800,'fixed4'),(38,800,'spread1'),(48,500,'fixed4'),(48,500,'spread1')]:
 r,y,res,args=case(n,p,label);mom,x,q,dp,power=res;fs=192000;f0=r['f0_Hz'];sl=slice(round(.85*fs),round(1.28*fs));t=np.arange(len(mom[0,sl]))/fs
 sig=np.vstack([np.gradient(mom[0])*fs/(4*np.pi*343),np.gradient(mom[1])*fs/(4*np.pi*343),.35*1.2*np.gradient(q)*fs/(4*np.pi)])[:,sl]
 win=np.hanning(len(t));sig-=sig.mean(axis=1,keepdims=True)
 H=(sig*win)@np.exp(-2j*np.pi*t[:,None]*f0*np.arange(1,25)[None,:])
 G=(H@H.conj().T).real;Gh=(H[:,7:]@H[:,7:].conj().T).real
 fraction=lambda w:100*float(w@Gh@w)/max(float(w@G@w),1e-30)
 current=np.ones(3);s=np.sqrt(np.diag(G));normalized=G/np.outer(s,s);normalized_hi=Gh/np.outer(s,s)
 evals=eigh(normalized_hi,normalized,eigvals_only=True)
 # Sensitivity only, not physically measured gains: keep all positive, no extreme cancellation.
 bounded=max((fraction(np.array([1.,a,b])),a,b) for a,b in itertools.product(np.geomspace(.5,2,41),repeat=2))
 rows.append(dict(midi=n,pressure_Pa=p,model=label,current_share=fraction(current),fundamental_voice_share=fraction(np.array([1.,0,0])),octave_voice_share=fraction(np.array([0.,1.,0.])),outlet_share=fraction(np.array([0.,0.,1.])),max_any_real_mixture_pct=100*evals[-1],max_bounded_positive_pct=bounded[0],octave_weight=bounded[1],outlet_weight=bounded[2],condition_number=np.linalg.cond(normalized)))
 for i in range(24):
  vals=H[:,i];total=vals.sum();harm.append(dict(midi=n,pressure_Pa=p,model=label,harmonic=i+1,voice0_abs=abs(vals[0]),voice1_abs=abs(vals[1]),outlet_abs=abs(vals[2]),relative_voice_phase_deg=np.angle(vals[1]*vals[0].conjugate(),deg=True),coherent_sum_ratio=abs(total)/max(abs(vals).sum(),1e-30)))
 pd.DataFrame(rows).to_csv(out/'spatial_source_audit.csv',index=False);pd.DataFrame(harm).to_csv(out/'harmonic_phase.csv',index=False);print(rows[-1],flush=True)
