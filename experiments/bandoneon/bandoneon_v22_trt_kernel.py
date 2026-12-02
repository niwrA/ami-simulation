"""Fixed-geometry D2Q9 two-relaxation-time kernel. See v06 for original BGK scheme."""
import numpy as np
from numba import njit
from bandoneon_v06_cfd import CX,CY,OPP,W
@njit
def lbm_trt(solid,steps,tau,delta):
 ny,nx=solid.shape
 f=np.empty((ny,nx,9)); post=np.zeros_like(f); nxt=np.zeros_like(f)
 for y in range(ny):
  for x in range(nx):
   for k in range(9): f[y,x,k]=W[k]
 tau_odd=.5+(3./16.)/(tau-.5)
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
     ko=OPP[k]; feqo=W[ko]*r*(1-3*cu+4.5*cu*cu-1.5*vv)
     d1=f[y,x,k]-feq; d2=f[y,x,ko]-feqo
     post[y,x,k]=f[y,x,k]-.5*(d1+d2)/tau-.5*(d1-d2)/tau_odd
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
