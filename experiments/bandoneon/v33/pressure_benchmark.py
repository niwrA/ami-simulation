"""Conservative nonuniform Cartesian FV pressure benchmark (not moving-reed CFD).
Solve -div(a grad p)=f with exact Dirichlet face data on unit square.
Selectable uniform/graded mesh and direct/CG solver, same manufactured physics.
"""
import argparse,csv,time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve,cg,LinearOperator
from scipy.special import erf

# Smooth localized pressure transition and mobility change near x=0.5.
S=.025

def exact(x,y):
 z=(x-.5)/S
 return (1+.3*erf(z))*np.sin(np.pi*y)

def mobility(x): return .55+.45*np.tanh((x-.5)/.04)

def forcing(x,y):
 z=(x-.5)/S; g=1+.3*erf(z); gp=.6/(np.sqrt(np.pi)*S)*np.exp(-z*z); gpp=-2*z/S*gp
 a=mobility(x); ap=.45/.04/np.cosh((x-.5)/.04)**2
 return (a*(np.pi**2*g-gpp)-ap*gp)*np.sin(np.pi*y)

def faces(mode,n):
 if mode=='uniform': return np.linspace(0,1,n+1),np.linspace(0,1,n+1)
 # Fixed geometry-aware strip, with smoothly graded transition outside it.
 # n controls target fine spacing; y can remain coarser for this benchmark.
 h=1/n; half=[.5];
 while half[-1]<1-1e-14:
  x=half[-1]; step=min(8*h,h*1.22**max(0,(x-.57)/(.02)))
  half.append(min(1,x+step))
 if half[-1]-half[-2]<.25*h: half.pop(-2)
 return np.r_[1-np.array(half[:0:-1]),half],np.linspace(0,1,max(16,n//4)+1)

def run(mode,n,solver):
 xf,yf=faces(mode,n); dx=np.diff(xf);dy=np.diff(yf);x=(xf[1:]+xf[:-1])/2;y=(yf[1:]+yf[:-1])/2
 nx,ny=len(x),len(y);X,Y=np.meshgrid(x,y); vol=dy[:,None]*dx[None,:]; ids=np.arange(nx*ny).reshape(ny,nx)
 rhs=(forcing(X,Y)*vol).ravel(); diag=np.zeros(nx*ny); rows=[];cols=[];vals=[];start=time.perf_counter()
 def edge(i,j,w):
  i=i.ravel();j=j.ravel();w=np.broadcast_to(w,i.shape).ravel();np.add.at(diag,i,w);np.add.at(diag,j,w);rows.extend([i,j]);cols.extend([j,i]);vals.extend([-w,-w])
 # Face coefficient evaluated at the true face. Each internal flux is shared.
 edge(ids[:,:-1],ids[:,1:],(dy[:,None]*mobility(xf[1:-1])[None,:]/np.diff(x)[None,:]).ravel())
 edge(ids[:-1,:],ids[1:,:],(mobility(x)[None,:]*dx[None,:]/np.diff(y)[:,None]).ravel())
 def boundary(i,w,p):
  i=i.ravel();w=np.broadcast_to(w,i.shape);diag[i]+=w;rhs[i]+=w*p
 boundary(ids[:,0],dy*mobility(xf[0])/(x[0]-xf[0]),exact(xf[0],y));boundary(ids[:,-1],dy*mobility(xf[-1])/(xf[-1]-x[-1]),exact(xf[-1],y))
 boundary(ids[0,:],dx*mobility(x)/(y[0]-yf[0]),exact(x,yf[0]));boundary(ids[-1,:],dx*mobility(x)/(yf[-1]-y[-1]),exact(x,yf[-1]))
 ii=np.arange(nx*ny); A=coo_matrix((np.concatenate(vals+[diag]),(np.concatenate(rows+[ii]),np.concatenate(cols+[ii]))),shape=(len(ii),len(ii))).tocsr(); assembly=time.perf_counter()-start
 start=time.perf_counter(); count=[0]
 if solver=='direct': p=spsolve(A,rhs)
 else:
  def cb(_):count[0]+=1
  p,info=cg(A,rhs,M=diags(1/diag),rtol=1e-10,atol=0,maxiter=30000,callback=cb)
  if info: raise RuntimeError(info)
 solve=time.perf_counter()-start; P=p.reshape(ny,nx);err=P-exact(X,Y); mid=np.argmin(abs(xf-.5)); flux=-mobility(xf[mid])*(P[:,mid]-P[:,mid-1])/(x[mid]-x[mid-1]); true=-mobility(xf[mid])*.6/(np.sqrt(np.pi)*S)*np.exp(-((xf[mid]-.5)/S)**2)*np.sin(np.pi*y)
 return dict(mesh=mode,solver=solver,n=n,nx=nx,ny=ny,cells=nx*ny,min_dx=dx.min(),max_dx=dx.max(),l2=np.sqrt(np.sum(err**2*vol)),linf=abs(err).max(),interface_flux_rel=np.sqrt(np.sum((flux-true)**2*dy)/np.sum(true**2*dy)),residual=np.linalg.norm(A@p-rhs)/np.linalg.norm(rhs),assembly_s=assembly,solve_s=solve,iterations=count[0])

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--mesh',choices=['uniform','graded','both'],default='both');p.add_argument('--solver',choices=['direct','cg','both'],default='direct');p.add_argument('--n',type=int,nargs='+',default=[64,128,256]);args=p.parse_args();rows=[]
 for n in args.n:
  for mesh in (['uniform','graded'] if args.mesh=='both' else [args.mesh]):
   for solver in (['direct','cg'] if args.solver=='both' else [args.solver]):
    row=run(mesh,n,solver);rows.append(row);print(row,flush=True)
 with open(Path(__file__).with_name('pressure_results.csv'),'w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
