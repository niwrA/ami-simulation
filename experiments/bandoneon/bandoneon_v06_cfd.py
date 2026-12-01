"""2D isothermal D2Q9 lattice-Boltzmann flow through a stationary reed-edge cross-section.
Fixed geometry snapshots, NOT moving-boundary FSI, NOT an acoustic solver.
Pressure boundaries (Zou-He), halfway bounce-back, BGK collision. SI scale set by
pressure difference and physical kinematic viscosity. Coarse grid for exploratory use.
"""
import numpy as np
from numba import njit
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).parent
CX=np.array([0,1,0,-1,0,1,-1,-1,1]); CY=np.array([0,0,1,0,-1,1,1,-1,-1]); OPP=np.array([0,3,4,1,2,7,8,5,6]); W=np.array([4/9,1/9,1/9,1/9,1/9,1/36,1/36,1/36,1/36])
@njit
def lbm(solid,steps,tau,delta):
 ny,nx=solid.shape
 f=np.empty((ny,nx,9)); post=np.zeros_like(f); nxt=np.zeros_like(f)
 for y in range(ny):
  for x in range(nx):
   for k in range(9): f[y,x,k]=W[k]
 history=np.zeros((steps//500,4)); hi=0
 for step in range(steps):
  # Pressure ramp to minimize startup transients.
  d=delta*min(1.,(step+1)/1000.)
  for y in range(ny):
   for x in range(1,nx-1):
    if solid[y,x]: continue
    if y==0:
     r=1+d/2; a=1-(f[y,x,0]+f[y,x,1]+f[y,x,3]+2*(f[y,x,4]+f[y,x,7]+f[y,x,8]))/r
     f[y,x,2]=f[y,x,4]+2*r*a/3
     f[y,x,5]=f[y,x,7]+.5*(f[y,x,3]-f[y,x,1])+r*a/6
     f[y,x,6]=f[y,x,8]+.5*(f[y,x,1]-f[y,x,3])+r*a/6
    if y==ny-1:
     r=1-d/2; a=-1+(f[y,x,0]+f[y,x,1]+f[y,x,3]+2*(f[y,x,2]+f[y,x,5]+f[y,x,6]))/r
     f[y,x,4]=f[y,x,2]-2*r*a/3
     f[y,x,7]=f[y,x,5]+.5*(f[y,x,1]-f[y,x,3])-r*a/6
     f[y,x,8]=f[y,x,6]+.5*(f[y,x,3]-f[y,x,1])-r*a/6
    r=0.; u=0.; v=0.
    for k in range(9):
     fk=f[y,x,k]; r+=fk; u+=fk*CX[k]; v+=fk*CY[k]
    u/=r; v/=r; vv=u*u+v*v
    for k in range(9):
     cu=CX[k]*u+CY[k]*v
     feq=W[k]*r*(1+3*cu+4.5*cu*cu-1.5*vv)
     post[y,x,k]=f[y,x,k]-(f[y,x,k]-feq)/tau
  for y in range(ny):
   for x in range(1,nx-1):
    if solid[y,x]: continue
    for k in range(9):
     yy=y-CY[k]; xx=x-CX[k]
     if yy<0 or yy>=ny: nxt[y,x,k]=0.
     elif solid[yy,xx]: nxt[y,x,k]=post[y,x,OPP[k]]
     else: nxt[y,x,k]=post[yy,xx,k]
  f,nxt=nxt,f
  if (step+1)%500==0:
   for j,y in enumerate((2,ny//2,ny-3)):
    q=0.
    for x in range(1,nx-1):
     if not solid[y,x]:
      for k in range(9): q+=f[y,x,k]*CY[k]
    history[hi,j+1]=q
   history[hi,0]=step+1; hi+=1
 rho=np.zeros((ny,nx)); u=rho.copy(); v=rho.copy()
 for y in range(1,ny-1):
  for x in range(1,nx-1):
   if solid[y,x]:continue
   for k in range(9):
    rho[y,x]+=f[y,x,k]; u[y,x]+=f[y,x,k]*CX[k]; v[y,x]+=f[y,x,k]*CY[k]
   u[y,x]/=rho[y,x]; v[y,x]/=rho[y,x]
 return rho,u,v,history

def main():
 dx=7e-6; ny=192; nx=104; dp=250.; delta=.009; density=1.2; nu=1.81e-5/density
 speed=np.sqrt(3*dp/(density*delta)); dt=dx/speed; tau=.5+3*nu*dt/dx**2
 print('dx',dx,'dt',dt,'tau',tau,flush=True)
 xx=(np.arange(nx)-(nx-1)/2)*dx; yy=(np.arange(ny)-(ny-1)/2)*dx
 X,Y=np.meshgrid(xx,yy); results=[]
 for displacement in (0.,.00028):
  solid=((X>=17.5e-6)&(abs(Y)<.00015))|((X<=-17.5e-6)&(abs(Y-displacement)<.00011)); solid[:,0]=True;solid[:,-1]=True
  r,u,v,h=lbm(solid,10000,tau,delta); u*=speed;v*=speed; p=(r-1)*density*speed**2/3
  mask=solid.copy();mask[[0,-1],:]=True
  assert np.isfinite(u).all() and np.isfinite(v).all() and np.isfinite(h).all()
  vel=np.hypot(u,v); print('offset',displacement,'peak velocity',vel.max(),'mass-flow per span history',h[-4:]*np.array([1.,dx*speed,dx*speed,dx*speed]),flush=True)
  results.append((displacement,solid,mask,p,u,v,h))
 np.savez_compressed(ROOT/'bandoneon_v06_cfd_fields.npz',x_m=xx,y_m=yy,offset_m=np.array([r[0] for r in results]),solid=np.stack([r[1] for r in results]),pressure_pa=np.stack([np.where(r[2],np.nan,r[3]) for r in results]),u_ms=np.stack([np.where(r[2],np.nan,r[4]) for r in results]),v_ms=np.stack([np.where(r[2],np.nan,r[5]) for r in results]),history=np.stack([r[6] for r in results]),dt_s=dt,dx_m=dx,lattice_speed_ms=speed)
 fig,axs=plt.subplots(1,2,figsize=(8,6),layout='constrained'); vmax=max(np.hypot(r[4],r[5]).max() for r in results)
 for ax,(d,solid,mask,p,u,v,h) in zip(axs,results):
  vel=np.ma.array(np.hypot(u,v),mask=mask); im=ax.pcolormesh(xx*1e3,yy*1e3,vel,vmin=0,vmax=vmax,cmap='viridis',shading='auto'); ax.contourf(xx*1e3,yy*1e3,solid,levels=[.5,1.5],colors=['#555555']);
  ax.streamplot(xx*1e3,yy*1e3,np.ma.array(u,mask=mask),np.ma.array(v,mask=mask),density=.8,color='white',linewidth=.45,arrowsize=.65)
  ax.invert_yaxis();ax.set_aspect('equal'); ax.set_title(f'Reed offset {d*1e3:.2f} mm');ax.set_xlabel('x (mm)');ax.set_ylabel('y (mm)')
 fig.colorbar(im,ax=axs,label='Air speed (m/s)',shrink=.75);fig.suptitle('Exploratory 2D CFD | 250 Pa pressure difference\nFixed reed cross-sections, 7 micrometre grid');fig.savefig(ROOT/'bandoneon_v06_cfd.png',dpi=180)
if __name__=='__main__':main()
