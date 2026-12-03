"""Paired v71/compact startup test and checkpoint equivalence test."""
import argparse,json,time,tempfile
from pathlib import Path
import numpy as np
from compact import Compact,c,dt,motion,state
from restart import Run

def verify(dx,steps):
    a=c.Full(dx*1e-6,800); b=Compact(dx*1e-6,800); t=ta=tb=0.; ha=[];hb=[]
    for i in range(steps):
        d=dt(a); args=motion(t+d/2)
        clock=time.perf_counter(); ha.append(a.advance(d,*args)); ta+=time.perf_counter()-clock
        clock=time.perf_counter(); hb.append(b.advance(d,*args)); tb+=time.perf_counter()-clock; t+=d
    ha,hb=np.array(ha),np.array(hb); rel=lambda x,y:float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-30))
    result=dict(dx=dx,steps=steps,cells=a.n,inner=len(b.inside),direct_band_bytes=a.ab.nbytes,compact_band_bytes=b.band.nbytes,direct_ms=ta*1000/steps,compact_ms=tb*1000/steps,speedup=ta/tb,force_error=rel(ha[:,0],hb[:,0]),flow_error=rel(ha[:,5],hb[:,5]),velocity_error=rel(state(a),state(b)),residual=b.residual_max)
    assert max(result[k] for k in ('force_error','flow_error','velocity_error'))<1e-9
    return result

def restart_test(dx,steps,cut):
    r=Run(dx); s=Run(dx)
    for _ in range(steps): r.step()
    for _ in range(cut): s.step()
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'state.npz'; s.save(p); size=p.stat().st_size; s=Run.load(p)
        for _ in range(steps-cut): s.step()
    same={k:bool(np.array_equal(getattr(r.s,k),getattr(s.s,k))) for k in ('u','v','p')}
    same.update({k:bool(np.array_equal(getattr(r,k),getattr(s,k))) for k in ('z','q','start')})
    same.update({k:bool(getattr(r,k)==getattr(s,k)) for k in ('t','M','steps','period','rows','maxdiv')})
    assert all(same.values()),same
    return dict(dx=dx,steps=steps,cut=cut,checkpoint_bytes=size,completed_periods=r.period,bitwise_equal=same)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=100);a=p.parse_args()
    rows=[]
    for dx in (100,50,25):
        r=verify(dx,a.steps); rows.append(r); print(r,flush=True)
    out=dict(benchmark=rows,restart=[restart_test(100,3000,137),restart_test(25,100,37)])
    a.out.write_text(json.dumps(out,indent=2)+'\n');print(out['restart'],flush=True)
