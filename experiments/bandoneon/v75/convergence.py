"""Independent strip convergence, force and inlet-flow harmonics through n=24."""
import argparse,csv,json,os,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
os.environ.setdefault('V71_OUT','.')
sys.path.insert(0,str(ROOT/'v71'))
from combined import Full,FT,FB,WB,NU
T=1/FB; H=np.arange(25)
def geometry():
    with (ROOT/'v67/shapes.csv').open() as f:
        a=np.array([[float(r[k]) for k in ('s','B1','B2','B3')] for r in csv.DictReader(f) if r['hand']=='right' and r['midi']=='74' and r['reed']=='0'])
    with (ROOT/'v67/modes.csv').open() as f:
        b=[r for r in csv.DictReader(f) if r['hand']=='right' and r['midi']=='74' and r['reed']=='0' and r['mode'] in ('B1','B2','B3')]
    freq=np.array([float(r['frequency_Hz']) for r in b]); mass=np.array([float(r['modal_mass_mg'])*1e-6 for r in b]); L=4*mass[0]/(7800*.003*.00022)
    return a,freq,mass,L

def strip(case):
    n,i,dx,scale,warm=case; a,_,_,_=geometry(); x=(i+.5)/n
    phi=np.array([np.interp(x,a[:,0],a[:,j]) for j in (1,2,3)])
    B=200e-6*phi[0]; h=dx*1e-6; s=Full(h,800); t=M=0.; records=[]
    for p in range(warm):
        start=np.r_[s.u.ravel(),s.v.ravel()]; end=(p+1)*T; z=np.zeros(25,complex); flow=z.copy(); steps=0
        while t<end-1e-14:
            dt=min(scale*min(.25*h/max(abs(s.u).max(),abs(s.v).max(),1),.14*h*h/NU,1/FT/256),end-t); tm=t+dt/2
            F,G,Mnew,J,slip,q,div=s.advance(dt,0.,0.,B*np.sin(WB*tm),B*WB*np.cos(WB*tm))
            ph=np.exp(-1j*H*WB*tm); z+=(F*dt+Mnew-M)*ph; flow+=q*dt*ph; M=Mnew; t+=dt; steps+=1
        finish=np.r_[s.u.ravel(),s.v.ravel()]; drift=np.linalg.norm(finish-start)/max(np.linalg.norm(finish),1e-30)
        z*=np.r_[1,np.full(24,2)]/T; flow*=np.r_[1,np.full(24,2)]/T
        records.append(dict(period=p+1,drift=float(drift),steps=steps,force=np.column_stack([z.real,z.imag]).tolist(),flow=np.column_stack([flow.real,flow.imag]).tolist()))
    return dict(n=n,i=i,dx=dx,scale=scale,warm=warm,s=x,phi=phi.tolist(),records=records)

def project(rows,n):
    _,freq,mass,L=geometry(); rr=sorted([r for r in rows if r['n']==n and r['dx']==100 and r['scale']==1],key=lambda r:r['i']); assert len(rr)==n
    phi=np.array([r['phi'] for r in rr]); z=np.array([r['records'][-1]['force'] for r in rr]); z=z[...,0]+1j*z[...,1]; flow=np.array([r['records'][-1]['flow'] for r in rr]); flow=flow[...,0]+1j*flow[...,1]
    F=L/n*phi.T@z; bound=L/n*abs(phi).T@abs(z); w=2*np.pi*freq[:,None]; d=2*np.pi*FB*H; q=F/(mass[:,None]*(w*w-d*d+1j*w*d/100)); Q=L/n*flow.sum(axis=0)
    return dict(n=n,force=np.stack([F.real,F.imag],axis=-1).tolist(),coherence=(abs(F)/np.maximum(bound,1e-30)).tolist(),response_um=(abs(q)*1e6).tolist(),flow=np.column_stack([Q.real,Q.imag]).tolist())

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); p.add_argument('--workers',type=int,default=4); p.add_argument('--warm',type=int,default=5); p.add_argument('--grids',type=int,nargs='+',default=[8,16]); p.add_argument('--checks',action='store_true'); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    cases=[(n,i,100,1.,a.warm) for n in a.grids for i in range(n)]
    if a.checks: cases += [(8,6,100,1.,a.warm),(8,6,50,1.,a.warm),(8,6,100,.5,a.warm)] if 8 not in a.grids else [(8,6,50,1.,a.warm),(8,6,100,.5,a.warm)]
    rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for f in as_completed([pool.submit(strip,c) for c in cases]):
            r=f.result(); rows.append(r); print(r['n'],r['i'],r['dx'],r['scale'],r['records'][-1]['drift'],flush=True)
            (a.out/f"strip_{r['n']}_{r['i']}_{r['dx']}_{r['scale']}.json").write_text(json.dumps(r,separators=(',',':'))+'\n')
    (a.out/'projection.json').write_text(json.dumps([project(rows,n) for n in a.grids],indent=2)+'\n')

if __name__=='__main__':main()
