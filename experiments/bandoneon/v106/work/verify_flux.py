import os
from pathlib import Path
os.environ.setdefault('V71_OUT','.')
import sys
sys.path.insert(0,str(Path(__file__).parent/'cfd/solver/v71'))
from conservative import flux_div,speeds,minmod
import numpy as np
import pandas as pd
# periodic scalar momentum transport on an exact discrete solenoidal MAC velocity field
# Taylor Green streamfunction at grid vertices: discrete curl gives zero cell divergence.
rows=[]
for n in (32,64,128,256):
 h=2*np.pi/n;x=(np.arange(n)+.5)*h;y=x.copy();X,Y=np.meshgrid(x,y)
 # periodic cell-centered scalar, prescribed face-normal transport speeds
 xx=np.arange(n)*h;Xf,Yf=np.meshgrid(xx,y);Xg,Yg=np.meshgrid(x,xx)
 sinc=2*np.sin(h/2)/h
 cx=sinc*np.sin(Xf)*np.cos(Yf);cy=-sinc*np.cos(Xg)*np.sin(Yg)
 a=np.sin(2*X)*np.cos(Y)+.2*np.cos(3*Y)
 exact=sinc*(np.sin(X)*np.cos(Y)*2*np.cos(2*X)*np.cos(Y)-np.cos(X)*np.sin(Y)*(-np.sin(2*X)*np.sin(Y)-.6*np.sin(3*Y)))
 div=(np.roll(cx,-1,1)-cx+np.roll(cy,-1,0)-cy)/h
 for scheme in ('donor','limited','centered'):
  def transport(axis,c):
   prev=np.roll(a,1,axis);nxt=np.roll(a,-1,axis)
   sl=minmod(a-prev,nxt-a) if scheme=='limited' else np.zeros_like(a)
   f=c*(.5*(prev+a) if scheme=='centered' else np.where(c>=0,prev+.5*np.roll(sl,1,axis),a-.5*sl))
   return (np.roll(f,-1,axis)-f)/h
  z=transport(1,cx)+transport(0,cy)
  rows.append(dict(n=n,scheme=scheme,rms_error=np.sqrt(np.mean((z-exact)**2)),integrated_flux_divergence=h*h*z.sum(),kinetic_energy_rate=-h*h*np.sum(a*z),max_discrete_divergence=abs(div).max()))
# Test actual implemented nonperiodic fluxes: shared interfaces telescope including reservoir half cells.
rng=np.random.default_rng(42);u=rng.normal(size=(17,24));v=rng.normal(size=(18,23));u[:,[0,-1]]=0
for comp in ('u','v'):
 a=u if comp=='u' else v;mask=np.ones_like(a,dtype=bool);cx,cy=speeds(u,v,comp)
 for lim in (False,True):
  z,fx,fy=flux_div(a,mask,cx,cy,.1,lim,comp=='v');w=np.ones_like(a)
  if comp=='v':w[[0,-1]]=.5
  expected=.1*(np.sum(fy[-1]-fy[0])+np.sum((fx[:,-1]-fx[:,0])*w[:,0]))
  assert abs(.01*np.sum(w*z)-expected)<1e-12
print(pd.DataFrame(rows).to_string(index=False));pd.DataFrame(rows).to_csv('../verification.csv',index=False)
print('actual shared flux telescoping: pass')
