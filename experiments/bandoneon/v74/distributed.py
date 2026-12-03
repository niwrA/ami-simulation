"""Independent transverse CFD strips, signed complex bending-mode projection."""
import argparse, csv, os, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
os.environ.setdefault('V71_OUT','.')
sys.path.insert(0,str(ROOT/'v71'))
from combined import Full, FT, FB, WB, NU
T=1/FB

def geometry():
    with (ROOT/'v67/shapes.csv').open() as f:
        a=np.array([[float(r[k]) for k in ('s','B1','B2','B3')] for r in csv.DictReader(f) if r['hand']=='right' and r['midi']=='74' and r['reed']=='0'])
    with (ROOT/'v67/modes.csv').open() as f:
        b=[r for r in csv.DictReader(f) if r['hand']=='right' and r['midi']=='74' and r['reed']=='0' and r['mode'] in ('B1','B2','B3')]
    freq=np.array([float(r['frequency_Hz']) for r in b]); mass=np.array([float(r['modal_mass_mg'])*1e-6 for r in b])
    L=4*mass[0]/(7800*.003*.00022)
    return a,freq,mass,L

def strip(case):
    n,i,dx,dp,scale,warm=case
    a,_,_,_=geometry(); x=(i+.5)/n; phi=np.array([np.interp(x,a[:,0],a[:,j]) for j in (1,2,3)])
    B=200e-6*phi[0]; h=dx*1e-6; s=Full(h,dp); t=M=0.; harmonics=np.arange(12); rows=[]
    for p in range(warm):
        start=np.r_[s.u.ravel(),s.v.ravel()]; end=(p+1)*T; z=np.zeros(12,complex); steps=0
        while t<end-1e-14:
            dt=min(scale*min(.25*h/max(abs(s.u).max(),abs(s.v).max(),1),.14*h*h/NU,1/FT/256),end-t); tm=t+dt/2
            F,G,Mnew,J,*_=s.advance(dt,0.,0.,B*np.sin(WB*tm),B*WB*np.cos(WB*tm))
            z+=(F*dt+Mnew-M)*np.exp(-1j*harmonics*WB*tm); M=Mnew; t+=dt; steps+=1
        finish=np.r_[s.u.ravel(),s.v.ravel()]; drift=np.linalg.norm(finish-start)/max(np.linalg.norm(finish),1e-30)
        z*=np.r_[1,np.full(11,2)]/T
        rows.append((p+1,drift,steps,z.copy()))
    print(n,i,dx,scale,'amp_um',B*1e6,'drift',rows[-1][1],flush=True)
    return case,x,phi,rows

def main(out,workers,warm,grids):
    out.mkdir(parents=True,exist_ok=True); a,freq,mass,L=geometry()
    cases=[(n,i,100,800,1.,warm) for n in grids for i in range(n)]
    with ProcessPoolExecutor(max_workers=workers) as pool, (out/'strips.csv').open('w') as f:
        w=csv.writer(f); w.writerow(['n','i','dx_um','dp_Pa','scale','s','B1','B2','B3','period','drift','steps','harmonic','real_N_m','imag_N_m']); results=[]
        for case,x,phi,rows in pool.map(strip,cases):
            results.append((case,x,phi,rows))
            for p,d,steps,z in rows:
                for j,v in enumerate(z):w.writerow([*case[:5],x,*phi,p,d,steps,j,v.real,v.imag])
            f.flush()
    with (out/'projection.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['n','mode','harmonic','real_N','imag_N','abs_N','coherent_upper_bound_N','coherence','response_peak_um_Q100'])
        for n in grids:
            rr=[r for r in results if r[0][0]==n]; phi=np.array([r[2] for r in rr]); z=np.array([r[3][-1][3] for r in rr]); F=L/n*phi.T@z; bound=L/n*abs(phi).T@abs(z)
            omega=2*np.pi*freq[:,None]; drive=2*np.pi*FB*np.arange(12); q=F/(mass[:,None]*(omega**2-drive**2+1j*omega*drive/100))
            for m in range(3):
                for j in range(12):w.writerow([n,m+1,j,F[m,j].real,F[m,j].imag,abs(F[m,j]),bound[m,j],abs(F[m,j])/max(bound[m,j],1e-30),abs(q[m,j])*1e6])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--warm',type=int,default=5);p.add_argument('--grids',type=int,nargs='+',default=[4,8]);a=p.parse_args();main(a.out,a.workers,a.warm,a.grids)
