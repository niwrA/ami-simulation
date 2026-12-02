"""Local fixed-geometry 2D CFD screening, not moving-boundary work."""
from pathlib import Path
import csv
import numpy as np
from bandoneon_v22_trt_kernel import lbm_trt as lbm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).parent

def main():
    rho=1.2; mu=1.81e-5; dp=500.; speed=300.; rows=[]; fields=[]
    for dx,z in [(25e-6,-.0003),(25e-6,0.),(25e-6,.0005),(12.5e-6,0.)]:
        nx=round(.0012/dx); ny=round(.005/dx)
        x=(np.arange(nx)+.5-nx/2)*dx; y=(np.arange(ny)+.5)*dx-.0015
        X,Y=np.meshgrid(x,y); delta=3*dp/(rho*speed**2); tau=.5+3*mu/(rho*speed*dx)
        solid=((X>=50e-6)&(Y>=0)&(Y<.0025))|((X<=-50e-6)&(Y>=-z-.0004)&(Y< -z));solid[:,[0,-1]]=True
        steps=12000 if dx==25e-6 else 24000
        try:
            r,u,v,h=lbm(solid,steps,tau,delta)
        except ZeroDivisionError:
            rows.append([dx*1e6,z*1e3,dp,steps,steps*dx/speed*1e3,tau,*([float('nan')]*5),False]); print('FAILED',dx,z,flush=True)
            continue
        q=h[:,1:]*dx*speed; vel=np.hypot(u,v)*speed; p=(r-1)*rho*speed**2/3
        qin,qout=q[-4:,0].mean(),q[-4:,2].mean(); mismatch=abs(qin-qout)/max(abs(qin),abs(qout),1e-30)
        drift=abs(q[-1,0]-q[-4,0])/max(abs(qin),1e-30)
        row=[dx*1e6,z*1e3,dp,steps,steps*dx/speed*1e3,tau,qin,qout,mismatch,drift,vel.max(),np.isfinite(vel).all() and np.isfinite(q).all()]
        rows.append(row); print(row,flush=True)
        if dx==25e-6:fields.append((x,y,solid,vel,p,z))
        with open(ROOT/'bandoneon_v22_trt.csv','w') as f:
            w=csv.writer(f);w.writerow(['dx_um','offset_mm','pressure_pa','steps','physical_time_ms','tau','inflow_m2_s','outflow_m2_s','relative_flux_mismatch','relative_inlet_drift','max_speed_ms','finite']);w.writerows(rows)
    fig,axs=plt.subplots(1,len(fields),figsize=(8,5),layout='constrained'); vmax=max(a[3].max() for a in fields)
    for ax,(x,y,solid,vel,p,z) in zip(axs,fields):
        im=ax.pcolormesh(x*1000,y*1000,np.ma.array(vel,mask=solid),vmin=0,vmax=vmax,shading='auto');ax.contourf(x*1000,y*1000,solid,levels=[.5,1.5],colors=['#555555']);ax.invert_yaxis();ax.set_aspect('equal');ax.set_title(f'Offset {z*1000:g} mm');ax.set_xlabel('mm')
    axs[0].set_ylabel('mm');fig.colorbar(im,ax=axs,label='Speed (m/s)');fig.suptitle('Local fixed side-edge TRT CFD | 500 Pa | 25 micrometre grid');fig.savefig(ROOT/'bandoneon_v22_trt.png',dpi=180)
if __name__=='__main__':main()
