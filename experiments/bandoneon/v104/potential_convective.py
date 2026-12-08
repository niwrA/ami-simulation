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
    # velocity basis from gradient of negative potential, sign cancels in quadratic.
    # Valid away from lateral step/walls. Probe x coordinates are inside reed width.
    uy=np.gradient(full,h,axis=0);ux=np.gradient(full,h,axis=1)
    uy_exit=-2*full[-1]/h
    quadratic=[];linear=[]
    for d in [100,200,300,600,1000,2000]:
        def sample(a):return np.array([np.interp(d*1e-6,y,a[:,j,k]) for j in np.flatnonzero(active) for k in range(2)]).reshape(-1,2)
        X=sample(ux);Y=sample(uy);E=uy_exit[active]
        # Bernoulli correction relative to zero-pressure outlet along each x.
        # pressure reference is column-wise (not globally uniform Bernoulli constant).
        mat=.5*RHO*(np.einsum('ni,nj->nij',E,E)-np.einsum('ni,nj->nij',X,X)-np.einsum('ni,nj->nij',Y,Y))
        quadratic.append(np.stack([np.einsum('n,nij->ij',r,mat) for r in [center,edge]]))
        linear.append(np.stack([RHO*r@sample(full) for r in [center,edge]]))
    return M,np.array(linear),np.array(quadratic),residual,N


if __name__=='__main__':
    from reciprocal import W,OMEGA
    out=Path(__file__).parent
    refs=dual.references(out/'prior/reference')
    d6=pd.read_csv(out/'cycle6_budget.csv')
    cases=[('coarse_cycle5',100,refs[100]),('fine_cycle5',50,refs[50]),('fine_cycle6',50,d6)]
    rows=[]
    for dx in [50,25,12.5]:
        M,linear,quad,res,N=solve(dx)
        for name,g,d in cases:
            t=d.t.to_numpy();dt=d.dt.to_numpy();q=d.inflow.to_numpy()+W*d.velocity.to_numpy();v=d.velocity.to_numpy();a=np.column_stack([q,v]);k=1j*OMEGA*np.arange(1,13)
            X=np.stack([k*dual.harmonics(t,dt,q),k*dual.harmonics(t,dt,v)],axis=1)
            for i,dist in enumerate([100,200,300,600,1000,2000]):
                if name!='fine_cycle6' and dist>300:continue
                for j,region in enumerate(['center','edge','total']):
                    C=linear[i,j] if j<2 else linear[i].sum(axis=0)
                    K=quad[i,j] if j<2 else quad[i].sum(axis=0)
                    hp=X@C;bc=np.einsum('ni,ij,nj->n',a,K,a);hc=dual.harmonics(t,dt,bc)
                    def reference(component):
                        if name=='fine_cycle6':
                            return d[f'{region}_{dist}_{component}'].to_numpy() if j<2 else (d[f'center_{dist}_{component}']+d[f'edge_{dist}_{component}']).to_numpy()
                        if component!='pressure':return None
                        return d[f'down_{region}_{dist//g}h'].to_numpy() if j<2 else (d[f'down_center_{dist//g}h']+d[f'down_edge_{dist//g}h']).to_numpy()
                    for component,pred,refcomponent in [('unsteady_only',hp,'pressure'),('with_convective',hp+hc,'pressure'),('unsteady_term',hp,'unsteady'),('convective_term',hc,'convection')]:
                        r=reference(refcomponent)
                        if r is None:continue
                        ref=dual.harmonics(t,dt,r)
                        power=1000*.5*dual.BAMP*OMEGA
                        rows.append(dict(potential_grid_um=dx,cfd_case=name,distance_um=dist,region=region,component=component,work_mW_m=power*pred[0].real,ref_work_mW_m=power*ref[0].real,phase_deg=np.angle(pred[0],deg=True),ref_phase_deg=np.angle(ref[0],deg=True),H1_error_pct=100*abs(pred[0]-ref[0])/abs(ref[0]),H1_H12_error_pct=100*np.linalg.norm(pred-ref)/np.linalg.norm(ref),laplace_residual=res))
        print('potential',dx,N,res,flush=True)
    r=pd.DataFrame(rows);r.to_csv(out/'potential_comparison.csv',index=False)
    print(r.query("potential_grid_um==12.5 and region=='total' and distance_um==100").round(3).to_string(index=False))
