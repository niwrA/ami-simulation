"""Finite-volume Laplace solution for fixed downstream slot and expansion.
Neumann inlet basis Q and reed velocity; impermeable sides, zero outlet potential.
Inertance from discrete boundary work; no CFD fit or empirical force factor.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
import dual
from reciprocal import RHO,W


def solve(dx):
    h=dx*1e-6; nx=round(.0044/h);ny=round(.0035/h)
    x=(np.arange(nx)+.5)*h-.0022;y=(np.arange(ny)+.5)*h
    X,Y=np.meshgrid(x,y);mask=(abs(X)<.0016-1e-12)|(Y>=.0025)
    idx=np.full(mask.shape,-1);idx[mask]=np.arange(mask.sum());N=mask.sum()
    diag=np.zeros(N);rows=[];cols=[];vals=[]
    for i,j in [(idx[:,:-1],idx[:,1:]),(idx[:-1,:],idx[1:,:])]:
        ok=(i>=0)&(j>=0);a=i[ok];b=j[ok];np.add.at(diag,a,1);np.add.at(diag,b,1)
        rows.extend([a,b]);cols.extend([b,a]);vals.extend([-np.ones(len(a)),-np.ones(len(a))])
    diag[idx[-1,mask[-1]]]+=2 # Dirichlet reservoir at face, distance h/2
    rows.append(np.arange(N));cols.append(np.arange(N));vals.append(diag)
    A=coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(N,N)).tocsc()
    active=mask[0];ids=idx[0,active];xx=x[active]
    # exact overlap of each inlet face with reed and side gaps
    def overlap(lo,hi):return np.maximum(0,np.minimum(xx+h/2,hi)-np.maximum(xx-h/2,lo))
    reed=overlap(-.0015,.0015);gap=overlap(-.0016,-.0015)+overlap(.0015,.0016)
    center=overlap(-.00075,.00075);edge=reed-center
    flux=np.stack([gap/(2*.0001),-reed],axis=1)
    assert np.allclose(flux.sum(axis=0),[1,-W],rtol=0,atol=1e-12)
    rhs=np.zeros((N,2));rhs[ids]=flux
    pot=spsolve(A,rhs) # negative velocity potential; source at inlet
    # inlet face value: half-cell extrapolation with prescribed normal derivative
    face=pot[ids]+.5*flux
    M=RHO*flux.T@face
    assert np.max(abs(M-M.T))<1e-12 and np.linalg.eigvalsh(M).min()>0
    # pressure force = rho * integrated time derivative of positive potential
    coeff=np.stack([RHO*center@face,RHO*edge@face]);assert np.allclose(coeff.sum(axis=0),-M[1],atol=1e-14)
    residual=np.linalg.norm(A@pot-rhs)/np.linalg.norm(rhs)
    # Probe coefficient at matched downstream physical distance from interface.
    full=np.zeros((ny,nx,2));full[mask]=pot
    probes=[]
    for d in [100,200,300]:
        profile=np.array([np.interp(d*1e-6,y,full[:,j,k]) for j in np.flatnonzero(active) for k in range(2)]).reshape(-1,2)
        probes.append(np.stack([RHO*center@profile,RHO*edge@profile]))
    return M,coeff,np.array(probes),residual,N

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);a=p.parse_args();refs=dual.references(a.reference)
    rows=[];pr=[];comp=[]
    orig=dual.downstream
    for dx in [100,50,25,12.5]:
        M,c,probes,res,N=solve(dx)
        def replacement(b,topology,depth,modes):
            return np.tile([M[0,0],M[0,1],M[1,1]],(len(b),1)),-c
        dual.downstream=replacement
        r,tr=dual.run('slot',800,n=4096,modes=256);r.update(grid_um=dx,cells=N,laplace_residual=res,I=M[0,0],B=M[0,1],C=M[1,1],edge_share_pct=100*r['edge_power_mW_m']/r['down_power_mW_m']);rows.append(r)
        t=tr['t'];dt=np.ones(len(t))/dual.FREQ/len(t);k=1j*dual.OMEGA*np.arange(1,13);q=dual.harmonics(t,dt,tr['gap_flow']);v=dual.harmonics(t,dt,tr['velocity']);X=np.stack([k*q,k*v],axis=1)
        for di,dist in enumerate([100,200,300]):
            for ri,region in enumerate(['center','edge']):
                pred=X@probes[di,ri];
                for g,d in refs.items():
                    ref=dual.harmonics(d.t.to_numpy(),d.dt.to_numpy(),d[f'down_{region}_{dist//g}h'].to_numpy())
                    pr.append(dict(potential_grid_um=dx,cfd_grid_um=g,distance_um=dist,region=region,H1_error_pct=100*abs(pred[0]-ref[0])/abs(ref[0]),H1_H12_error_pct=100*np.linalg.norm(pred-ref)/np.linalg.norm(ref),pred_work_mW_m=1000*.5*dual.BAMP*dual.OMEGA*pred[0].real,ref_work_mW_m=1000*.5*dual.BAMP*dual.OMEGA*ref[0].real,pred_phase_deg=np.angle(pred[0],deg=True),ref_phase_deg=np.angle(ref[0],deg=True)))
        for qrow in dual.compare(tr,refs,'slot'):qrow['potential_grid_um']=dx;comp.append(qrow)
        print(dx,N,r['power_mW_m'],r['edge_share_pct'],res,flush=True)
    dual.downstream=orig
    out=Path(__file__).parent
    pd.DataFrame(rows).to_csv(out/'stepped_metrics.csv',index=False);pd.DataFrame(pr).to_csv(out/'stepped_probes.csv',index=False);pd.DataFrame(comp).to_csv(out/'stepped_harmonics.csv',index=False)
