"""Grid-phase and mask regularization sensitivity; prescribed bending only."""
import argparse, csv, os, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
os.environ.setdefault('V71_OUT','.')
sys.path.insert(0,str(ROOT/'v71'))
from combined import Full, FT, FB, WB, NU
T=1/FB; H=np.arange(25); B=200e-6*0.7425090043668456

class GridPhase(Full):
    def __init__(self,h,dp,phase,smooth):
        super().__init__(h,dp)
        # For |phase|<0.5 the voxel plate topology stays unchanged. Its
        # effective vertical boundary moves with the grid: not a pure reed-mask test.
        self.y += phase*h; self.Yu += phase*h; self.Yv += phase*h
        self.smooth=smooth
    def masks(self,e,b=0.):
        if not self.smooth: return super().masks(e,b)
        # Exact convolution of vertical cell-average box mask with a width-h box.
        # Preserves integrated solid thickness away from clipped walls; broadens interface.
        h=self.h
        def frac(X,Y):
            fx=np.clip((self.half-abs(X)+h/2)/h,0,1)
            z=.0001+b+e*X/self.half
            def cdf(t):
                t=np.clip(t/h,-1,1)
                return np.where(t<0,.5*(t+1)**2,1-.5*(1-t)**2)
            return fx*(cdf(-z-Y)-cdf(-z-self.thick-Y))
        return frac(self.Xu,self.Yu)*self.iu,frac(self.Xv,self.Yv)*self.iv

def run(case):
    dx,phase,smooth,warm=case; h=dx*1e-6; s=GridPhase(h,800,phase,smooth); t=M=0.; rows=[]
    for p in range(warm):
        start=np.r_[s.u.ravel(),s.v.ravel()]; end=(p+1)*T; z=np.zeros(25,complex); flow=z.copy(); steps=0
        while t<end-1e-14:
            dt=min(.25*h/max(abs(s.u).max(),abs(s.v).max(),1),.14*h*h/NU,1/FT/256,end-t); tm=t+dt/2
            F,G,Mnew,J,slip,q,div=s.advance(dt,0.,0.,B*np.sin(WB*tm),B*WB*np.cos(WB*tm))
            ph=np.exp(-1j*H*WB*tm); z+=(F*dt+Mnew-M)*ph; flow+=q*dt*ph; M=Mnew; t+=dt; steps+=1
        finish=np.r_[s.u.ravel(),s.v.ravel()]; drift=np.linalg.norm(finish-start)/max(np.linalg.norm(finish),1e-30)
        z*=np.r_[1,np.full(24,2)]/T; flow*=np.r_[1,np.full(24,2)]/T
        for n in H: rows.append([dx,phase,smooth,p+1,drift,steps,n,z[n].real,z[n].imag,flow[n].real,flow[n].imag])
    return case,rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=3);p.add_argument('--warm',type=int,default=5);p.add_argument('--fine',action='store_true');a=p.parse_args()
    cases=[(100,-.25,0,a.warm),(100,.25,0,a.warm),(100,0,1,a.warm)]
    if a.fine: cases += [(25,0,0,a.warm)]
    with a.out.open('w') as f, ProcessPoolExecutor(max_workers=a.workers) as pool:
        w=csv.writer(f);w.writerow(['dx_um','phase_cells','smooth','period','drift','steps','harmonic','force_real_N_m','force_imag_N_m','flow_real_m2_s','flow_imag_m2_s'])
        for job in as_completed([pool.submit(run,c) for c in cases]):
            case,rows=job.result();w.writerows(rows);f.flush();print(case,rows[-1][4],flush=True)
if __name__=='__main__':main()
