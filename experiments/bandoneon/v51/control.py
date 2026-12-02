"""Symmetry-reduced extruded control. Keep the 0.8 mm effective span."""
import csv,time,argparse
from pathlib import Path
import numpy as np
from moving3d import Moving,NU
ROOT=Path(__file__).parent
SOURCE=ROOT/'extruded_initial.npz'
STATE=ROOT/'extruded_state.npz'
H=50e-6; F=3520.; T=1/F; A=20e-6; SCALE=16; ETA=.0125e-6

def init(path=SOURCE):
    s=Moving(H,False,500,pressure='fft',extruded_span_cells=1)
    with np.load(path) as f:
        s.vel=[f['v0'].mean(axis=1,keepdims=True),np.zeros_like(s.vel[1]),f['v2'].mean(axis=1,keepdims=True)]
        s.p=f['p'].mean(axis=1,keepdims=True)
        t=float(f['t']);c=int(f['cycle']);hist=f['history'].tolist()
    return s,t,c,hist

def step(s,t,c):
    vmax=max(max(float(np.max(abs(a))) for a in s.vel),1.)
    dt=min(.25*H/vmax,.14*H*H/NU,T/256,c*T-t)
    tm=t+dt/2;z=100e-6+A*np.sin(2*np.pi*F*tm);v=A*2*np.pi*F*np.cos(2*np.pi*F*tm)
    r,m,slip=s.advance(dt,z,v,ETA)
    return dt,[tm,dt,v,r*SCALE,m*SCALE,slip,2*H*H*s.vel[0][0].sum()*SCALE]

def verify():
    s,t,c,_=init();full=Moving(H,False,500,pressure='fft')
    with np.load(SOURCE) as f:full.vel=[f[f'v{i}'] for i in range(3)];full.p=f['p']
    start=time.monotonic();rows=[]
    for i in range(5):
        dt,row=step(s,t,c);tm=t+dt/2;v=row[2];z=100e-6+A*np.sin(2*np.pi*F*tm);r,m,slip=full.advance(dt,z,v,ETA)
        rows.append([i,abs(r-row[3]),abs(m-row[4]),max(np.max(abs(full.vel[0]-s.vel[0])),np.max(abs(full.vel[2]-s.vel[2]))),np.max(abs(full.p-s.p)),abs(full.vel[1]).max()]);t+=dt
    with (ROOT/'symmetry_verification.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['step','force_error_N','momentum_error_kg_m_s','velocity_error_m_s','pressure_error_Pa','longitudinal_velocity_m_s']);w.writerows(rows)
    print('verification maxima',np.max(rows,axis=0),'seconds',time.monotonic()-start,flush=True)

def run(seconds):
    s,t,c,hist=init(STATE if STATE.exists() else SOURCE);start=time.monotonic();steps=0
    while c<=3 and time.monotonic()-start<seconds:
        dt,row=step(s,t,c);hist.append(row);t+=dt;steps+=1
        if t>=c*T-1e-14:
            a=np.array(hist);w=np.sum(-a[:,2]*a[:,3]*a[:,1]);corr=np.sum(-a[:,2]*np.gradient(a[:,4],a[:,0])*a[:,1]);q=np.average(a[:,6],weights=a[:,1]);r=[c,(w+corr)*1e9,w*1e9,q*1e6,1e6*np.sqrt(np.average((a[:,6]-q)**2,weights=a[:,1])),len(a)]
            with (ROOT/'extruded.csv').open('a') as f:
                writer=csv.writer(f)
                if f.tell()==0:writer.writerow(['cycle','corrected_work_nJ','reaction_work_nJ','mean_flow_mL_s','alternating_flow_mL_s','steps'])
                writer.writerow(r)
            np.savez_compressed(ROOT/f'extruded_cycle{c}.npz',history=a);print(r,flush=True);c+=1;hist=[]
    np.savez_compressed(STATE,**{f'v{i}':v for i,v in enumerate(s.vel)},p=s.p,t=t,cycle=c,history=np.array(hist).reshape(-1,7));print('t_ms',t*1e3,'steps',steps,'residual',s.maxres,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');p.add_argument('--seconds',type=float,default=10);a=p.parse_args();verify() if a.verify else run(a.seconds)
