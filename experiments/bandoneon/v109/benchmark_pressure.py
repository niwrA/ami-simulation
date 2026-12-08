from refine import *
from fast_pressure import SparsePressure
import time
rows=[]
for dx in (50,25):
    arr=[]
    for variant in ('schur','sparse'):
        s=Audited(dx*1e-6,800.);s.scheme='fluxlimited'
        with np.load(ROOT/f'dx{dx}_seeded_eta1/checkpoint.npz') as z:s.u=z['u'];s.v=z['v'];s.p=z['p'];t=float(z['t'])
        if variant=='sparse':s.schur=SparsePressure(s)
        dt=1e-7 if dx==25 else 2e-7
        start=time.monotonic();result=[]
        for _ in range(100):
            tm=t+dt/2;result.append(s.advance(dt,0.,0.,B*np.sin(WB*tm),B*WB*np.cos(WB*tm)));t+=dt
        elapsed=time.monotonic()-start;arr.append((s.u,s.v,s.p,np.array(result)));rows.append(dict(dx_um=dx,variant=variant,seconds=elapsed,pressure_residual=s.schur.residual_max,refactors=s.schur.refactors,iterations=s.schur.iters));print(rows[-1],flush=True)
    for key,a,b in zip(('u','v','p','outputs'),arr[0],arr[1]):print(dx,key,np.max(abs(a-b)),flush=True);rows[-1]['max_abs_diff_'+key]=np.max(abs(a-b))
pd.DataFrame(rows).to_csv(ROOT/'pressure_benchmark.csv',index=False)
