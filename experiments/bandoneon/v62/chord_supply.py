"""Finite-volume shared reservoir, waveform relaxation sensitivity (not a validated player model)."""
import depth as d
import numpy as np
from scipy.signal import lfilter,resample_poly
from concurrent.futures import ProcessPoolExecutor
FS=d.FS;SR=d.SR;V=.005;C=V/(1.4*101325);R=1.5e5;tau=R*C
# Each note uses pressure from the prior iterate. The reservoir ODE is linear and exact for piecewise constant total flow.
def one(job):
 n,p,x=job;y,_,_,qi,_=d.sim('right',n,p,x);return y,qi

def main():
 t=d.b.tvec(5.5);fixed=np.interp(t,[0,.15,.17,5.1,5.12],[0,0,4,4,0])*.001;vary=np.interp(t,[0,.15,.17,1.2,2.3,3.3,4.4,5.1,5.12],[0,0,4,4,.5,.5,4,4,0])*.001
 p=np.full_like(t,500.);d.sim('right',67,p[:1000],fixed[:1000]);rows=[];summary=[];alpha=-np.expm1(-1/(FS*tau));
 with ProcessPoolExecutor(max_workers=3) as pool:
  for mode in ('fixed','selective'):
   p=np.full_like(t,500.);xs=[fixed,fixed if mode=='fixed' else vary,fixed]
   for it in range(7):
    out=list(pool.map(one,[(n,p,x) for n,x in zip([60,64,67],xs)]));flow=sum(q for y,q in out);target=500-R*lfilter([0,alpha],[1,-(1-alpha)],flow);err=target-p
    rows.append(dict(mode=mode,iteration=it,max_residual_pa=np.max(abs(err)),rms_residual_pa=d.b.rms(err),min_p_pa=p.min(),mean_p_pa=p.mean()));d.csvsave('supply_convergence.csv',rows);print(rows[-1],flush=True)
    if it<6:p=p+.6*err
   d.save('finite_'+mode,sum(y for y,q in out))
   for center in [.8,2.8,4.8]:
    s=slice(round((center-.2)*SR),round((center+.2)*SR));ss=slice(round((center-.2)*FS),round((center+.2)*FS));summary.append(dict(mode=mode,center_s=center,mean_pressure_pa=p[ss].mean(),total_inlet_ml_s=flow[ss].mean()*1e6,C4_rms=d.b.rms(out[0][0][s]),E4_rms=d.b.rms(out[1][0][s]),G4_rms=d.b.rms(out[2][0][s])))
   d.csvsave('supply_chord.csv',summary)
if __name__=='__main__':main()
