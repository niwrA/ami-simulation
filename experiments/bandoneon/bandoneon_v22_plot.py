"""Visualize completed fixed-edge projection runs, and compute local pressure-only load."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).parent
fig,ax=plt.subplots(2,3,figsize=(11,9),layout='constrained')
rows=[]
for j,z in enumerate([-.3,0.,.5]):
    a=np.load(ROOT/f'v22_projection_edge_25_{z:g}.npz');x,y,fluid,v,p,h=[a[k] for k in ('x','y','fluid','speed','p','history')];dx=x[1]-x[0]
    # Local horizontal faces of the reed, excluding wall voxels. Positive force points downstream.
    X,Y=np.meshgrid(x,y);reed=(X<=-50e-6)&(Y>=-z*1e-3-.0004)&(Y< -z*1e-3);reed[:,[0,-1]]=False
    upper=reed[1:]&fluid[:-1];lower=reed[:-1]&fluid[1:]
    force=dx*(p[:-1][upper].sum()-p[1:][lower].sum());width=dx*upper.sum()
    rows.append([z,width,force,force/width,upper.sum(),lower.sum()]);print(rows[-1])
    for i,(field,vmin,vmax,cmap) in enumerate([(v,0,35,'viridis'),(p,-100,600,'coolwarm')]):
        a=ax[i,j];im=a.pcolormesh(x*1000,y*1000,np.ma.array(field,mask=~fluid),vmin=vmin,vmax=vmax,cmap=cmap,shading='auto');a.contourf(x*1000,y*1000,~fluid,levels=[.5,1.5],colors=['#555555']);a.set_aspect('equal');a.invert_yaxis();a.set_title(f'{z:+g} mm');a.set_xlabel('mm');
        if j==0:a.set_ylabel('mm')
        if j==2:fig.colorbar(im,ax=ax[i,:],label='Air speed (m/s)' if i==0 else 'Pressure (Pa)',shrink=.8)
fig.suptitle('Fixed reed-edge CFD: velocity (top), gauge pressure (bottom)\n500 Pa reservoir difference; 25 micrometre grid; 0.5 ms snapshot');fig.savefig(ROOT/'bandoneon_v22_projection_fields.png',dpi=180)
with (ROOT/'bandoneon_v22_static_force.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['offset_mm','sampled_reed_width_m','pressure_force_N_per_m_span','mean_pressure_difference_pa','upper_faces','lower_faces']);w.writerows(rows)
