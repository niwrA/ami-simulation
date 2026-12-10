"""Generate conservative optimized kernel from the v121 reference snapshot."""
from pathlib import Path
here=Path(__file__).parent
s=(here/'reference_kernel.py').read_text()
s=s.replace('k,c,area,q,x,v,xx,mom,power):','k,c,area,q,x,v,xx,mom,power,dx,s,zrest,gaps,widths,gpowers):',1)
s=s.replace('k,c,area,q,x,v,xx,mom,power,qex,exposed_cd,exposed_path_scale,force_rule):','k,c,area,q,x,v,xx,mom,power,qex,exposed_cd,exposed_path_scale,force_rule,dx,s,zrest,gaps,widths,gpowers):',1)
s=s.replace('n=H.shape[1]; dx=L/n; s=(np.arange(n)+.5)/n','n=H.shape[1]')
s=s.replace('h=H[r,j];phi=P[r,0,j];z0=rest[r]*(phi if shape[r]==1. else s[j]**shape[r]);gap=g0+(g1-g0)*s[j];width=2*dx[r]\n            if j==n-1 and not split:gap=(width*gap+w*ge)/(width+w);width+=w','h=H[r,j];phi=P[r,0,j];z0=zrest[r,j];gap=gaps[r,j];width=widths[r,j]')
s=s.replace('gbase**edge_power+sep**edge_power','gpowers[r,j,side]+sep**edge_power')
s=s.replace('    q=np.zeros((nn,2,n+1,2));','    dx_all=L/n; coords=(np.arange(n)+.5)/n\n    zrest=np.zeros((nn,2,n)); gaps=zrest.copy(); widths=zrest.copy(); gpowers=np.zeros((nn,2,n,2))\n    for j in range(nn):\n        for r in range(2):\n            for i0 in range(n):\n                zrest[j,r,i0]=rest[j,r]*(P[j,r,0,i0] if shape[j,r]==1. else coords[i0]**shape[j,r])\n                gap=g0[j]+(g1[j]-g0[j])*coords[i0];width=2*dx_all[j,r];w=W[j,r]\n                if i0==n-1 and not split[j]:gap=(width*gap+w*ge[j])/(width+w);width+=w\n                gaps[j,r,i0]=gap;widths[j,r,i0]=width\n                for side in range(2):gpowers[j,r,i0,side]=(gap+(2*side-1.)*asym)**edge_power[j]\n    # Never-opened valve-free chambers remain exactly at rest.\n    # Once opened, always simulate them, including release tails.\n    started=np.zeros(nn,dtype=np.bool_)\n    q=np.zeros((nn,2,n+1,2));')
s=s.replace('            inlet[j,i]=qi[j]\n            qo[j]', '            inlet[j,i]=qi[j]\n            if not started[j] and not valve_mode[j]:\n                if not opened[j]:continue\n                started[j]=True\n            qo[j]')
s=s.replace('xx[j],mom[j],power[j])','xx[j],mom[j],power[j],dx_all[j],coords,zrest[j],gaps[j],widths[j],gpowers[j])')
s=s.replace('exposed_path_scale[j],force_rule[j])','exposed_path_scale[j],force_rule[j],dx_all[j],coords,zrest[j],gaps[j],widths[j],gpowers[j])')
(here/'poly_kernel.py').write_text(s)
