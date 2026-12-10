from evolve import *
from geometry_kernel import run_geometry as baseline
from valve_kernel import run_geometry
from parallel_kernel import run_geometry as old_parallel
import sys
CLOSURES={'base':(0,350.,80.,3.,.15),'close200':(1,200.,80.,3.,.15),'close350':(1,350.,80.,3.,.15),'close650':(1,650.,80.,3.,.15),'fast350':(1,350.,160.,3.,.15),'slow350':(1,350.,40.,3.,.15),'wide350':(1,350.,80.,3.,.5)}
def render(g,fs,hi,lo,closure,fixed=None,return_trace=False):
 t=np.arange(round(2.05*fs))/fs; ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1)); p=hi*ramp(.005,.04)+(lo-hi)*ramp(.8,.3); u=area_fraction(.004*ramp(.08,.008)*(1-ramp(1.95,.012)))
 plate,root,tip,end,setting,path,edge,Q,cham,port=g
 geom=(fs,L,W,H,P,m,f,rest*setting,shape,D['gap_root']*root,D['gap_tip']*tip,D['gap_end']*end,D['split'],D['port']*port,D['chamber']*cham,drag,threshold,np.ones(3,dtype=np.int64),5e-6,.5,np.full((2,3),Q),False,plate*.001,path*.001,edge)
 if fixed is not None: closure=(2,*closure[1:])
 result=run_geometry(p,u,*geom,0.,.005,.75,1.,1,*closure,np.zeros((2,2,1)) if fixed is None else fixed)
 mom,x,q,dp,power,tr,vt=result
 if closure[0]==0:
  old=old_parallel(p,u,*geom,0.,.005,.75,1.,1)
  for a,b in zip(old,result):np.testing.assert_array_equal(a,b)
 if closure[0]==1:
  assert vt[:,0].min()>=0 and np.max(abs(vt[:,5]))<1e-12 and vt[:,4].min()>-1e-9
 if not all(np.isfinite(a).all() for a in (mom,x,q,dp,power,tr)):raise ValueError('nonfinite')
 y=D['gain']*resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)+.35*1.2*np.gradient(q)*fs/(4*np.pi),1,fs//48000)
 feats=[]
 for start in [.5,1.65]:
  a=y[round(start*48000):round((start+.25)*48000)];sl=slice(round(start*fs),round((start+.25)*fs)); r=d2_features(a,48000); rms=x[:,0,sl].std(axis=1); r.update(acoustic_cents=1200*np.log2(r['f0_hz']/(440*2**((38-69)/12))),peak_over_length=float(np.max(abs(x[:,:,sl])/L[:,None,None])),audio_peak=float(abs(y).max()),lower_rms_um=float(rms[0]*1e6),upper_rms_um=float(rms[1]*1e6),valve_mean_um=float(vt[:,0,sl].mean()*1e6),valve_std_um=float(vt[:,0,sl].std(axis=1).mean()*1e6),valve_contact_fraction=float(np.mean(vt[:,0,sl]==0)) if closure[0] else 0.,valve_flow_l_s=float(vt[:,2,sl].sum(axis=0).mean()*1000),valve_residual_J=float(np.max(abs(vt[:,5]))));feats.append(r)
 if return_trace:return feats,y,float(np.max(abs(x)/L[:,None,None])),vt
 return feats,y,float(np.max(abs(x)/L[:,None,None]))

def task(t):
 name,cl,fs,hi,lo,out=t
 feats,y,peak=render(FOUNDERS[name],fs,hi,lo,CLOSURES[cl]);s=score(feats);s['loss']+=100*int(peak>=.2)
 write(out/f'{name}_{cl}_{hi}_{lo}.wav',48000,y.astype('float32'))
 return dict(founder=name,closure=cl,fs=fs,hi=hi,lo=lo,full_peak_over_length=peak,features=feats,**s)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--fs',type=int,default=96000);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--confirm',type=Path);a=ap.parse_args();a.out.mkdir(exist_ok=True,parents=True)
 if a.confirm:
  old=json.loads(a.confirm.read_text());best={}
  for r in sorted(old,key=lambda r:r['loss']):best.setdefault((r['founder'],r['closure']),r)
  pairs=[('B','base'),('C','base')]+[k for k in best if k[1]!='base'][:3]
 else:pairs=[(n,c) for n in ['B','C'] for c in CLOSURES]
 render(FOUNDERS['C'],a.fs,800,200,CLOSURES['base'])
 jobs=[(n,c,a.fs,hi,lo,a.out) for n,c in pairs for hi,lo in [(800,200),(650,350)]]; rows=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for r in pool.map(task,jobs):
   rows.append(r);(a.out/'population.json').write_text(json.dumps(rows,indent=2));print(r['founder'],r['closure'],r['hi'],round(r['loss'],2),[round(x['high_harmonic_peak_share_pct'],1) for x in r['features']],flush=True)
 pd.DataFrame([{k:v for k,v in r.items() if k not in ['features','response']}|{f'{k}_{i}':v for i,r2 in enumerate(r['features']) for k,v in r2.items() if not k.startswith('H')} for r in rows]).sort_values('loss').to_csv(a.out/'summary.csv',index=False)
