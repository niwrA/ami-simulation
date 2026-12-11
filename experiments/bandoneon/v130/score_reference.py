"""Bounded founder mutations; two pressure histories; shared recording response.
Development recording only. No external audio required.
"""
import argparse,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from scipy.optimize import lsq_linear
from scipy.io.wavfile import write
from trial import D, FOUNDERS, area_fraction
from geometry_kernel import run_geometry
from reference_features import d2_features
HERE=Path(__file__).parent
LO=np.array([1.5,.5,.5,.5,.5,2.,1.,60.,.5,.7]); HI=np.array([3.5,1.5,1.5,1.5,1.5,6.,8.,180.,2.,1.3]); NAMES=['plate_mm','root_gap_scale','tip_gap_scale','end_gap_scale','setting_scale','path_mm','edge_power','Q','chamber_scale','port_scale']
L,W,H,P,m,f,rest,shape,drag,threshold=[np.array(D[k]) for k in ['length','width','thickness','shape_modes','mass','frequencies','rest','rest_shape','drag','threshold']]
import os; raw=pd.read_csv(os.environ['D2_REFERENCE_CSV']); times=[2.75,3.,3.25,7.5,7.75,8.,8.25,8.5,8.75,9.,9.25,9.5]; train_times=[2.75,3.,7.5,7.75,8.,8.25]; raw=raw[raw.start_s.isin(times)].copy(); raw['group_idx']=(raw.start_s>=7.5).astype(int); raw['train']=raw.start_s.isin(train_times)
cols=[f'H{i}_db_re_H2' for i in range(1,25)]; weights=np.ones(24);weights[:4]=1.5;weights/=weights.sum()
def center(x):return x-np.sum(x*weights,axis=-1,keepdims=True)
Y=center(np.maximum(raw[cols].values,-55)); I=raw.group_idx.values; T=raw.train.values; CH=raw.channel.values; R=raw.rms_dbfs.values
freq=np.log2(np.arange(1,25)); basis=center(np.exp(-.5*((freq[:,None]-np.linspace(0,freq.max(),4))/1.25)**2).T).T
Dmat=np.array([np.c_[basis,basis],np.c_[basis,-basis]]); reg=np.array([.055]*4+[.18]*4); bounds=np.array([6.]*4+[2.]*4)
GWEIGHT=np.array([1/(2*np.sum(T&(I==j))) for j in I]); WT=GWEIGHT[T]
def score(features):
 h=center(np.maximum(np.array([[r[c] for c in cols] for r in features]),-55)); a=np.array([r['rms_dbfs'] for r in features]); rhs=Y[T]-h[I[T]]
 M=Dmat[CH[T]]*np.sqrt(WT[:,None,None]*weights[None,:,None]); b=rhs*np.sqrt(WT[:,None]*weights)
 cf=lsq_linear(np.vstack([M.reshape(-1,8),np.diag(np.sqrt(reg))]),np.r_[b.ravel(),np.zeros(8)],bounds=(-bounds,bounds)).x
 filt=np.einsum('chk,k->ch',Dmat,cf); pred=h[I]+filt[CH]; err=np.sum((Y-pred)**2*weights,axis=1); flat=np.sum((Y-h[I])**2*weights,axis=1)
 contrast=[]; lev=[]
 for ch in [0,1]:
  e=T&(I==0)&(CH==ch); l=T&(I==1)&(CH==ch); contrast.append(np.sum(weights*((Y[l].mean(0)-Y[e].mean(0))-(h[1]-h[0]))**2)); lev.append((R[l].mean()-R[e].mean())-(a[1]-a[0]))
 shape_loss=float(np.sqrt(np.sum(WT*err[T]))); contrast_loss=float(np.sqrt(np.mean(contrast))); level_loss=float(np.sqrt(np.mean(np.square(lev))))
 penalty=sum(max(0,abs(r['acoustic_cents'])-35)*.12+max(0,r['peak_over_length']-.15)*120+max(0,-65-r['rms_dbfs'])*.5+max(0,r['off_grid_energy_pct']-5)*.1 for r in features)
 if any(r['peak_over_length']>=.2 or abs(r['acoustic_cents'])>65 or r['audio_peak']>=1 or r['rms_dbfs']<-80 for r in features): penalty+=100
 return dict(loss=shape_loss+.5*contrast_loss+.20*level_loss+penalty,shape=shape_loss,contrast=contrast_loss,level_error=level_loss,penalty=float(penalty),flat=float(np.sqrt(np.sum(WT*flat[T]))),holdout=float(np.sqrt(np.mean(err[~T]))),response_span=float(np.ptp(filt,axis=1).max()),response=filt.tolist())
