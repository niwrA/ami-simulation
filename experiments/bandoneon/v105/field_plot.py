"""Phase-aligned final velocity field snapshots; common vorticity color scale."""
from pathlib import Path
import os,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).parent;os.environ['V71_OUT']=str(ROOT);sys.path.insert(0,str(ROOT/'cfd/solver/v71'))
from combined import Full
s=Full(50e-6,800);h=s.h
X,Y=np.meshgrid((s.x[1:]+s.x[:-1])/2*1e3,(s.y[1:]+s.y[:-1])/2*1e3)
good=s.fluid[1:,1:]&s.fluid[:-1,1:]&s.fluid[1:,:-1]&s.fluid[:-1,:-1]
# Both saved states at phase zero; mask the prescribed reed and static solid.
good &= ~((abs(X)<1.5)&(Y>=-.32)&(Y<=-.1))
fig,axs=plt.subplots(1,2,figsize=(10,5),layout='constrained',sharex=True,sharey=True)
for ax,folder,title in zip(axs,['dx50_donor_s1','dx50_limited_s1'],['Donor-cell, end of cycle 8','Slope-limited, end of cycle 9']):
 with np.load(ROOT/folder/'checkpoint.npz') as z:u=z['u'];v=z['v']
 om=(v[1:-1,1:]-v[1:-1,:-1]-u[1:,1:-1]+u[:-1,1:-1])/h
 im=ax.pcolormesh(X,Y,np.ma.masked_where(~good,om/1e3),cmap='RdBu_r',vmin=-200,vmax=200,shading='auto');ax.set_title(title);ax.set_aspect('equal');ax.set_xlabel('Transverse position (mm)');ax.set_ylim(-.9,2.6);ax.invert_yaxis() if ax is axs[0] else None
axs[0].set_ylabel('Downstream coordinate (mm)');fig.colorbar(im,ax=axs,label='Vorticity (1000/s)',extend='both');fig.savefig(ROOT/'vorticity_comparison.png',dpi=180)
