"""Finger-force sensitivity; all forces hypothetical player controls."""
from experiment import *
rows=[];clips=[];t=b.tvec(2.2);p=np.interp(t,[0,.15,1.9,2.15],[0,800,800,0]);events=[(.3,.010),(.65,.020),(1,.040),(1.4,.080)];c=np.zeros_like(t)
for s,d in events:c=np.maximum(c,shape(t,s,s+d,.001,.001))
for force in [1.15,1.6,2.2]:
 x,v=force_motion(force*c,np.zeros_like(t),b.FS);u=area_fraction(x,K);y,_,_=b.sim('right',67,p,u);save(f'force_{force:.2f}N',y);clips.append(y)
 for s,d in events:
  sl=slice(round(s*b.SR),round((s+d+.001)*b.SR));sx=slice(round(s*b.FS),round((s+d+.001)*b.FS));j=np.flatnonzero(u[sx]>=.9);rows.append(dict(force_N=force,tap_ms=d*1000,open90_ms=float(j[0]/b.FS*1000) if len(j) else None,rms_during=b.rms(y[sl]),peak_travel_mm=float(x[sx].max()*1000)))
 save_csv('force_sensitivity.csv',rows);print(rows[-4:],flush=True)
save('force_comparison',np.concatenate([np.pad(y,(0,b.SR//2)) for y in clips]))
