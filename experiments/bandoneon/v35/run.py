from pathlib import Path
import sys,csv
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT.parent/'v34'))
import bandoneon_v34 as a
from kernel import solve_with_strategy
b=a.b; FS=a.FS; SR=a.SR
CASES={'control':(1,1,1,1),'relative':(2,1,1,1),'voicing':(1,2,1,1),'curvature':(1,2,2,1),'combined':(2,2,2,1),'weighted':(2,2,2,.8)}
def simulate(case,p,u,f):
    threshold,restscale,shape,length=CASES[case];L,W,H,P,M,tip=b.geometry(f,'profile');rest=L*.01;rest[0]*=restscale
    if length!=1:
        L[0]*=length; _,P[0],M[0],tip[0],H[0]=b.beam(L[0],W[0],target=f,weighted=True)
    c,v0,_=a.calibration(); thresholds=np.array([v0,v0]); thresholds[0]*=threshold
    mom,x,qo,dp,flows=solve_with_strategy(p,u,FS,f,L,W,H,P,M,120e-6,10e-6,100e-6,rest,np.array([c,c]),thresholds,a.thresholded_drag,np.array([float(shape),1.]))
    stems=resample_poly(np.gradient(mom,axis=1)*FS/(4*np.pi*343),1,2,axis=1); outlet=resample_poly(b.BALANCE*1.2*np.gradient(qo)*FS/(4*np.pi),1,2); y=b.sound(mom,qo)
    assert np.allclose(y,stems.sum(axis=0)+outlet)
    return y,stems,outlet,x,flows

def rms(y):return np.sqrt(np.mean(y*y))
def band(y,f):
    z=np.fft.rfft(y*np.hanning(len(y))); hz=np.fft.rfftfreq(len(y),1/SR);return np.sqrt(np.sum(abs(z[abs(hz-f)<max(5,f*.04)])**2))/len(y)
if __name__=='__main__':
    t=np.arange(2*FS)/FS;u=a.valve(t,[(.15,.23),(.5,1.5)]); rows=[]; clips={k:[] for k in CASES}; stems={k:[] for k in CASES}; sl=slice(int(.9*SR),int(1.4*SR)); sx=slice(int(.9*FS),int(1.4*FS)); gain=float(np.genfromtxt(ROOT.parent/'v34/isolated_levels.csv',delimiter=',',names=True,dtype=None,encoding=None)['gain'][0])
    for f in [73.416,146.832,293.665]:
        for p in [500,800]:
            for k in CASES:
                y,s,o,x,q=simulate(k,np.full_like(t,p),u,f);clips[k].append(y);stems[k].append(s[0]); row=[k,f,p,rms(y[sl]),rms(s[0,sl]),rms(s[1,sl]),band(s[0,sl],f),band(s[0,sl],2*f),rms(o[sl]),*np.std(x[:,sx],axis=1),*np.mean(q[:,sx],axis=1)]; rows.append(row);print(row,flush=True)
    peak=max(np.max(abs(np.concatenate(v))) for v in clips.values());gain=min(gain,.85/peak);print('gain',gain,flush=True)
    for k in CASES:
        for suffix,arr in [('pair',clips[k]),('lower_dipole',stems[k])]:
            y=np.concatenate(arr)*gain;assert np.isfinite(y).all() and np.max(abs(y))<1;write(ROOT/f'{k}_{suffix}.wav',SR,y.astype('float32'))
    with open(ROOT/'metrics.csv','w') as f:
        w=csv.writer(f);w.writerow(['case','hz','pa','pair_rms','lower_dipole_rms','upper_dipole_rms','lower_f_band','lower_2f_band','shared_outlet_rms','lower_displacement_sd','upper_displacement_sd','lower_mean_flow','upper_mean_flow']);w.writerows(rows)
    (ROOT/'gain.txt').write_text(str(gain))
