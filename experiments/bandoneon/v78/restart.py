"""Atomic mid-period checkpoints including Fourier integration state."""
import argparse,json,os
from pathlib import Path
import numpy as np
from compact import Compact,c,dt,motion,state,B
T=1/c.FB; H=np.arange(25); VERSION=1

class Run:
    def __init__(self,dx=25,dp=800.,scale=1.):
        self.config=dict(version=VERSION,dx=dx,dp=dp,scale=scale,B=B,FB=c.FB)
        self.s=Compact(dx*1e-6,dp); self.t=0.; self.M=0.; self.period=0; self.steps=0
        self.z=np.zeros(25,complex); self.q=self.z.copy(); self.start=state(self.s); self.rows=[]; self.maxdiv=0.
    def step(self):
        end=(self.period+1)*T; d=min(self.config['scale']*dt(self.s),end-self.t); tm=self.t+d/2
        F,G,M,J,slip,flow,div=self.s.advance(d,*motion(tm)); ph=np.exp(-1j*H*c.WB*tm)
        self.z+=(F*d+M-self.M)*ph; self.q+=flow*d*ph; self.M=M; self.t+=d; self.steps+=1; self.maxdiv=max(self.maxdiv,div)
        if self.t>=end-1e-14:
            v=state(self.s); f=np.r_[1,np.full(24,2)]/T; z=self.z*f; q=self.q*f
            self.rows.append(dict(period=self.period+1,steps=self.steps,drift=float(np.linalg.norm(v-self.start)/max(np.linalg.norm(v),1e-30)),force=np.column_stack([z.real,z.imag]).tolist(),flow=np.column_stack([q.real,q.imag]).tolist(),maxdiv=float(self.maxdiv)))
            self.period+=1; self.steps=0; self.z.fill(0); self.q.fill(0); self.start=v; self.maxdiv=0.
    def save(self,path):
        path=Path(path); tmp=path.with_name(path.name+'.tmp')
        meta=dict(config=self.config,t=self.t,M=float(self.M),period=self.period,steps=self.steps,rows=self.rows,maxdiv=float(self.maxdiv),residual_max=float(self.s.residual_max))
        with tmp.open('wb') as f:
            np.savez_compressed(f,meta=json.dumps(meta),u=self.s.u,v=self.s.v,p=self.s.p,z=self.z,q=self.q,start=self.start)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as a:
            meta=json.loads(str(a['meta'])); cfg=meta['config']; r=cls(cfg['dx'],cfg['dp'],cfg['scale'])
            if cfg!=r.config: raise ValueError('incompatible checkpoint configuration')
            for k in ('u','v','p','z','q','start'):
                obj=r.s if k in ('u','v','p') else r; arr=a[k]
                if arr.shape!=getattr(obj,k).shape or not np.isfinite(arr).all(): raise ValueError('invalid state '+k)
                setattr(obj,k,arr.copy())
            for k in ('t','M','period','steps','rows','maxdiv'): setattr(r,k,meta[k])
            r.s.residual_max=meta['residual_max']
        return r

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--resume',action='store_true'); p.add_argument('--dx',type=int,default=25); p.add_argument('--periods',type=int,default=5); p.add_argument('--max-steps',type=int,default=0); p.add_argument('--save-every',type=int,default=250); a=p.parse_args()
    r=Run.load(a.checkpoint) if a.resume else Run(a.dx); n=0
    while r.period<a.periods and (not a.max_steps or n<a.max_steps):
        old=r.period; r.step(); n+=1
        if n%a.save_every==0 or old!=r.period: r.save(a.checkpoint)
        if old!=r.period: print('period',r.period,'drift',r.rows[-1]['drift'],flush=True)
    r.save(a.checkpoint); a.checkpoint.with_suffix('.json').write_text(json.dumps(r.rows,indent=2)+'\n')
    print('saved',r.period,r.steps,r.t,flush=True)
if __name__=='__main__': main()
