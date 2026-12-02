"""Experimental conservative dual-volume momentum flux, limited reconstruction.
Staircase walls and first-order coupled time integration are retained.
"""
import argparse,csv,time
from pathlib import Path
import numpy as np
from moving3d import Moving,NU
from tip3d import shifted,slice_at
ROOT=Path(__file__).parent

def minmod(a,b):
    return np.where(a*b>0,np.sign(a)*np.minimum(abs(a),abs(b)),0.)

def extend(a,ax):
    pad=[(0,0)]*a.ndim;pad[ax]=(1,1)
    return np.pad(a,pad,mode='edge')

def pair(a,ax):
    return a[slice_at(ax,slice(None,-1))],a[slice_at(ax,slice(1,None))]

def flux_div(a,mask,u,ax,comp,limited):
    # Dual-volume boundary flux is shared by adjacent momentum control volumes.
    ae=extend(a,ax);left,right=pair(ae,ax)
    ml,mr=pair(extend(mask,ax),ax)
    sl=slice_at(ax,0);sr=slice_at(ax,-1)
    active=ml&mr
    if ax!=0:active[sl]=False;active[sr]=False
    if ax==comp:
        v=.5*(left+right)
    else:
        l,r=pair(extend(u[ax],comp),comp);v=.5*(l+r)
    if limited:
        prev=ae[slice_at(ax,slice(None,-2))];nxt=ae[slice_at(ax,slice(2,None))]
        good=extend(mask,ax);valid=good[slice_at(ax,slice(None,-2))]&mask&good[slice_at(ax,slice(2,None))]
        slope=np.where(valid,minmod(a-prev,nxt-a),0.)
        ls,rs=pair(extend(slope,ax),ax);left=left+.5*ls;right=right-.5*rs
        # Open boundaries have zero-gradient extrapolation of transported velocity.
        left[sl]=a[sl];right[sl]=a[sl];left[sr]=a[sr];right[sr]=a[sr]
    flux=np.where(active,v*np.where(v>=0,left,right),0.)
    return np.diff(flux,axis=ax),flux

class Conservative(Moving):
    def __init__(self,*args,strategy='limited',**kwargs):
        super().__init__(*args,**kwargs);self.strategy=strategy
    def predict(self,dt):
        if self.strategy=='legacy':return super().predict(dt)
        h=self.h;u=self.vel;out=[]
        for comp,(a,mask) in enumerate(zip(u,self.masks)):
            adv=0.;lap=0.
            for ax in range(3):
                d,_=flux_div(a,mask,u,ax,comp,self.strategy=='limited');adv+=d/h
                plus=shifted(a,mask,ax,1,comp,not self.tip);minus=shifted(a,mask,ax,-1,comp,not self.tip)
                lap+=(plus+minus-2*a)/h**2
            out.append(np.where(mask,a+dt*(NU*lap-adv),0.))
        return out

def verify():
    rows=[]
    for n in (32,64,128,256):
        x=(np.arange(n)+.5)*2*np.pi/n;h=2*np.pi/n;a=np.sin(x)
        for mode in ('upwind','limited'):
            slope=minmod(a-np.roll(a,1),np.roll(a,-1)-a) if mode=='limited' else 0.
            f=a+.5*slope;d=(f-np.roll(f,1))/h
            # Exact finite-volume derivative of point sine samples at cell centres.
            exact=np.cos(x)*2*np.sin(h/2)/h
            rows.append([n,mode,np.sqrt(np.mean((d-exact)**2)),abs(d.sum()*h)])
    with (ROOT/'verification.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['cells','strategy','rms_derivative_error','periodic_integrated_residual']);w.writerows(rows)
    for r in rows:print(r)
    # Actual dual-volume flux telescoping, including masks and open boundaries.
    s=Conservative(50e-6,False,500,pressure='fft',extruded_span_cells=1)
    with np.load(ROOT/'extruded_reference.npz') as f:s.vel=[f[f'v{i}'] for i in range(3)]
    residual=[]
    for c,(a,m) in enumerate(zip(s.vel,s.masks)):
        for ax in range(3):
            d,f=flux_div(a,m,s.vel,ax,c,True)
            residual.append(abs(d.sum()-(f[slice_at(ax,-1)].sum()-f[slice_at(ax,0)].sum())))
    print('dual volume flux residual',max(residual))
    return max(residual)

def run(strategy,cycles,seconds,dt_factor,dx):
    h=dx*1e-6;T=1/3520;A=20e-6;omega=2*np.pi/T;scale=round(.0008/h)
    s=Conservative(h,False,500,pressure='lagged',extruded_span_cells=1,strategy=strategy)
    name=f'{strategy}_dx{dx:g}_dt{dt_factor:g}'; state=ROOT/f'{name}_state.npz';path=ROOT/f'{name}.csv'
    with np.load(state if state.exists() else ROOT/f'{strategy}_dx{dx:g}_initial.npz') as f:
        s.vel=[f[f'v{i}'] for i in range(3)];s.p=f['p'];t=float(f['t']) if state.exists() else 0.;c=int(f['cycle']) if state.exists() else 1;hist=f['history'].tolist() if state.exists() else []
    start=time.monotonic();steps=0
    while c<=cycles and time.monotonic()-start<seconds:
        vmax=max(max(float(np.max(abs(a))) for a in s.vel),1.)
        dt=min(dt_factor*min(.25*h/vmax,.14*h*h/NU,T/256),c*T-t);tm=t+dt/2;z=100e-6+A*np.sin(omega*tm);v=A*omega*np.cos(omega*tm)
        r,m,slip=s.advance(dt,z,v,.0125e-6);hist.append([tm,dt,v,r*scale,m*scale,slip,2*h*h*s.vel[0][0].sum()*scale,vmax]);t+=dt;steps+=1
        if not np.isfinite(r):raise RuntimeError('nonfinite force')
        if t>=c*T-1e-14:
            a=np.array(hist);w=np.sum(-a[:,2]*(a[:,3]+np.gradient(a[:,4],a[:,0]))*a[:,1]);q=np.average(a[:,6],weights=a[:,1]);row=[strategy,c,w*1e9,q*1e6,1e6*np.sqrt(np.average((a[:,6]-q)**2,weights=a[:,1])),a[:,7].max(),len(a),s.maxres]
            with path.open('a') as f:
                wr=csv.writer(f)
                if f.tell()==0:wr.writerow(['strategy','cycle','corrected_work_nJ','mean_flow_mL_s','alternating_flow_mL_s','max_velocity_m_s','steps','max_pressure_residual'])
                wr.writerow(row)
            np.savez_compressed(ROOT/f'{name}_cycle{c}.npz',history=a);print(row,flush=True);c+=1;hist=[]
    np.savez_compressed(state,**{f'v{i}':v for i,v in enumerate(s.vel)},p=s.p,t=t,cycle=c,history=np.array(hist).reshape(-1,8));print('t_ms',t*1e3,'steps',steps,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');p.add_argument('--strategy',choices=['legacy','upwind','limited'],default='limited');p.add_argument('--cycles',type=int,default=3);p.add_argument('--seconds',type=float,default=12);p.add_argument('--dx',type=float,default=25);p.add_argument('--dt-factor',type=float,default=.5);a=p.parse_args();verify() if a.verify else run(a.strategy,a.cycles,a.seconds,a.dt_factor,a.dx)
