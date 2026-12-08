"""Full-rate, cross-note validation of the frozen training selection."""
from evolve import *
from scipy.ndimage import uniform_filter1d
J=json.loads((OUT/'selected.json').read_text()); candidates=J['selected']
# Target comparison uses same peak metric, fixed training assignment.
def worker(task):
 c,hand,n,p,fs,duration,opening=task
 r,h,y=simulate(np.array(c['g']),hand,n,p,fs,duration,opening)
 row=dict(id=c['id'],hand=hand,midi=n,pressure=p,fs=fs,duration=duration,opening=opening,**r)
 if y is not None:
  if n==38 and p in (500,800):
   idx=(0 if p==500 else 1)^c.get('assignment',0);row['train_error']=errors(h,T[idx]);row['other_channel_error']=errors(h,V[idx])
  amp=np.sqrt(np.maximum(0,uniform_filter1d(y.astype(float)**2,size=240,origin=119)));late=np.median(amp[round((duration-.40)*SR):round((duration-.16)*SR)]); ix=np.flatnonzero((amp>=.5*late)&(np.arange(len(y))>=.08*SR));row['attack_ms']=float((ix[0]/SR-.08)*1000) if len(ix) and late>1e-4 else np.nan
  write(OUT/f"clip_{c['id']}_{hand}_{n}_{p}_{fs}_{int(opening*1000)}.wav",SR,y)
  for i,val in enumerate(h):row[f'H{i+1}_normalized_dB']=val
 (OUT/f"metrics_{c['id']}_{hand}_{n}_{p}_{fs}_{int(opening*1000)}.json").write_text(json.dumps(row,default=lambda v:v.item() if hasattr(v,'item') else str(v)))
 return row
if __name__=='__main__':
 notes=[('left',38),('left',48),('left',50),('right',74),('right',84),('right',93)]
 for hn in notes:prep(*hn)
 simulate(BASE,'left',38,800,192000)
 tasks=[(c,hand,n,p,192000,1.35,.008) for c in candidates for hand,n in notes for p in (200,500,800)]
 with ProcessPoolExecutor(max_workers=4) as pool:rows=list(pool.map(worker,tasks))
 d=pd.DataFrame(rows);d.to_csv(OUT/'validation.csv',index=False)
 print(d[['id','hand','midi','pressure','valid','rms','cents','high_pct','train_error','other_channel_error']].round(2).to_string(index=False));print('count',len(d),'valid',d.valid.sum())
