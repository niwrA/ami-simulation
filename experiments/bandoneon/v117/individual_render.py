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
from individual_kernel import run_geometry
from reference_features import d2_features
HERE=Path(__file__).parent
LO=np.array([1.5,.5,.5,.5,.5,2.,1.,60.,.5,.7]); HI=np.array([3.5,1.5,1.5,1.5,1.5,6.,8.,180.,2.,1.3]); NAMES=['plate_mm','root_gap_scale','tip_gap_scale','end_gap_scale','setting_scale','path_mm','edge_power','Q','chamber_scale','port_scale']
L,W,H,P,m,f,rest,shape,drag,threshold=[np.array(D[k]) for k in ['length','width','thickness','shape_modes','mass','frequencies','rest','rest_shape','drag','threshold']]
raw=pd.read_csv(HERE/'reference.csv'); times=[2.75,3.,3.25,7.5,7.75,8.,8.25,8.5,8.75,9.,9.25,9.5]; train_times=[2.75,3.,7.5,7.75,8.,8.25]; raw=raw[raw.start_s.isin(times)].copy(); raw['group_idx']=(raw.start_s>=7.5).astype(int); raw['train']=raw.start_s.isin(train_times)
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
def render(g,fs,hi,lo):
 t=np.arange(round(2.05*fs))/fs; ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1)); p=hi*ramp(.005,.04)+(lo-hi)*ramp(.8,.3); u=area_fraction(.004*ramp(.08,.008)*(1-ramp(1.95,.012)))
 plate,root,tip,end,setting,path,edge,Q,cham,port=g[:10]
 offsets=np.asarray(g[10:]).reshape(4,2) if len(g)>10 else np.ones((4,2))
 root=np.clip(root*offsets[0],.5,1.5);tip=np.clip(tip*offsets[1],.5,1.5);setting=np.clip(setting*offsets[2],.5,1.5);Q=np.clip(Q*offsets[3],60,180)
 geom=(fs,L,W,H,P,m,f,rest*setting,shape,D['gap_root']*root,D['gap_tip']*tip,np.full(2,D['gap_end']*end),D['split'],D['port']*port,D['chamber']*cham,drag,threshold,np.ones(3,dtype=np.int64),5e-6,.5,np.repeat(Q[:,None],3,axis=1),False,plate*.001,path*.001,edge)
 mom,x,q,dp,power,tr=run_geometry(p,u,*geom,0.,.005)
 if not all(np.isfinite(a).all() for a in (mom,x,q,dp,power,tr)):raise ValueError('nonfinite')
 y=D['gain']*resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)+.35*1.2*np.gradient(q)*fs/(4*np.pi),1,fs//48000)
 feats=[]
 for start in [.5,1.65]:
  a=y[round(start*48000):round((start+.25)*48000)];sl=slice(round(start*fs),round((start+.25)*fs)); r=d2_features(a,48000); rms=x[:,0,sl].std(axis=1); r.update(acoustic_cents=1200*np.log2(r['f0_hz']/(440*2**((38-69)/12))),peak_over_length=float(np.max(abs(x[:,:,sl])/L[:,None,None])),audio_peak=float(abs(y).max()),lower_rms_um=float(rms[0]*1e6),upper_rms_um=float(rms[1]*1e6));feats.append(r)
 return feats,y

def evaluate(task):
 name,g,fs,histories=task; rows=[]
 for hi,lo in histories:
  try:
   feats,y=render(g,fs,hi,lo); s=score(feats); rows.append(dict(name=name,g=list(g),fs=fs,hi=hi,lo=lo,features=feats,**s))
  except (ValueError,FloatingPointError,OverflowError) as e:rows.append(dict(name=name,g=list(g),fs=fs,hi=hi,lo=lo,loss=1e6,error=str(e)))
 return rows

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--fs',type=int,default=96000);ap.add_argument('--count',type=int,default=12);ap.add_argument('--confirm',type=Path);args=ap.parse_args();args.out.mkdir(exist_ok=True,parents=True)
 hist=[(800,200),(650,350)]
 if args.confirm:
  prior=json.loads(args.confirm.read_text()); best={}
  for r in sorted(prior,key=lambda r:r['loss']):best.setdefault(r['name'],r)
  names=['B','C']+[r['name'] for r in list(best.values()) if r['name'] not in ['B','C']][:3]; tasks=[(n,np.array(best[n]['g']),args.fs,hist) for n in names]
 else:
  rng=np.random.default_rng(117); seeds=[(k,np.array(v)) for k,v in FOUNDERS.items()]; tasks=[(n,g,args.fs,hist) for n,g in seeds]
  for i in range(args.count):
   name,g=seeds[i%len(seeds)]; z=(g-LO)/(HI-LO); z=np.clip(z+rng.normal(0,.15 if i<args.count//2 else .28,10),0,1); tasks.append((f'{name}{i:02}',LO+z*(HI-LO),args.fs,hist))
 render(tasks[0][1],args.fs,*hist[0]); rows=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for rr in pool.map(evaluate,tasks):
   rows.extend(rr);(args.out/'population.json').write_text(json.dumps(rows,indent=2)); print(rr[0]['name'],[(r['hi'],r['lo'],round(r['loss'],2),round(r.get('shape',0),2),[round(x['high_harmonic_peak_share_pct'],1) for x in r.get('features',[])]) for r in rr],flush=True)
 summary=[]
 for r in rows:
  summary.append({k:v for k,v in r.items() if k not in ['features','g','response']}|{f'{k}_{i}':v for i,x in enumerate(r.get('features',[])) for k,v in x.items() if not k.startswith('H')})
 pd.DataFrame(summary).sort_values('loss').to_csv(args.out/'summary.csv',index=False)
 if args.confirm:
  for n in ['B','C']+[x[0] for x in tasks if x[0] not in ['B','C']]:
   r=min([r for r in rows if r['name']==n],key=lambda r:r['loss']);feats,y=render(np.array(r['g']),args.fs,r['hi'],r['lo']);write(args.out/f'{n}.wav',48000,y.astype('float32'))
if __name__=='__main__':main()
