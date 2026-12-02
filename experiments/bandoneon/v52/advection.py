"""Matched extruded advection sensitivity, not a converged high-order method."""
import argparse,csv,time
from pathlib import Path
import numpy as np
from moving3d import Moving,NU
from tip3d import shifted,slice_at
ROOT=Path(__file__).parent
class Blended(Moving):
    def __init__(self,*args,blend=0.,**kwargs):
        super().__init__(*args,**kwargs);self.blend=blend
    def predict(self,dt):
        h=self.h;u=self.vel
        center=[.5*(a[slice_at(ax,slice(None,-1))]+a[slice_at(ax,slice(1,None))]) for ax,a in enumerate(u)]
        pred=[]
        for comp,(a,mask) in enumerate(zip(u,self.masks)):
            lo,hi,mid=self.edges[comp];adv=0.;lap=0.
            for ax in range(3):
                if comp==ax:v=a
                else:
                    v=np.zeros_like(a);v[mid]=.5*(center[ax][lo]+center[ax][hi]);l=slice_at(comp,0);r=slice_at(comp,-1);v[l]=center[ax][l];v[r]=center[ax][r]
                plus=shifted(a,mask,ax,1,comp,not self.tip);minus=shifted(a,mask,ax,-1,comp,not self.tip)
                up=np.where(v>=0,a-minus,plus-a);central=.5*(plus-minus)
                adv+=v*((1-self.blend)*up+self.blend*central)/h;lap+=(plus+minus-2*a)/h**2
            pred.append(np.where(mask,a+dt*(NU*lap-adv),0.))
        return pred

def run(blend,cycles=2):
    h=50e-6;T=1/3520.;omega=2*np.pi/T;A=20e-6;scale=16
    s=Blended(h,False,500,pressure='fft',extruded_span_cells=1,blend=blend)
    with np.load(ROOT/'extruded_reference.npz') as f:
        s.vel=[f[f'v{i}'] for i in range(3)];s.p=f['p']
    t=0.;rows=[];start=time.monotonic()
    for c in range(1,cycles+1):
        hist=[]
        while t<c*T-1e-14:
            vmax=max(max(float(np.max(abs(a))) for a in s.vel),1.)
            dt=min(.25*h/vmax,.14*h*h/NU,T/256,c*T-t);tm=t+dt/2;z=100e-6+A*np.sin(omega*tm);v=A*omega*np.cos(omega*tm)
            r,m,slip=s.advance(dt,z,v,.0125e-6);hist.append([tm,dt,v,r*scale,m*scale,slip,2*h*h*s.vel[0][0].sum()*scale,vmax]);t+=dt
            if not np.isfinite(r):raise RuntimeError('nonfinite force')
        a=np.array(hist);w=np.sum(-a[:,2]*(a[:,3]+np.gradient(a[:,4],a[:,0]))*a[:,1]);q=np.average(a[:,6],weights=a[:,1]);row=[blend,c,w*1e9,q*1e6,1e6*np.sqrt(np.average((a[:,6]-q)**2,weights=a[:,1])),a[:,7].max(),len(a),s.maxres];rows.append(row);print(row,flush=True)
        np.savez_compressed(ROOT/f'blend{blend:g}_cycle{c}.npz',history=a)
    print('seconds',time.monotonic()-start,flush=True)
    np.savez_compressed(ROOT/f"blend{blend:g}_state.npz",**{f"v{i}":v for i,v in enumerate(s.vel)},p=s.p,t=t)
    path=ROOT/'advection.csv'
    fields=['central_fraction','cycle_after_restart','corrected_work_nJ','mean_flow_mL_s','alternating_flow_mL_s','max_velocity_m_s','steps','max_pressure_residual']
    old=[]
    if path.exists():
        with path.open() as f:old=[r for r in list(csv.reader(f))[1:] if float(r[0])!=blend]
    with path.open('w') as f:
        w=csv.writer(f);w.writerow(fields);w.writerows(old+rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--blend',type=float,required=True);p.add_argument('--cycles',type=int,default=2);a=p.parse_args();run(a.blend,a.cycles)
