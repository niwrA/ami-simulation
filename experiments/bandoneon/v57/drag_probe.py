from audit import *
def main():
 rows=[];clips={'reference':[],'shared_drag':[],'no_drag':[]};cases=[('left',36),('left',60),('right',60),('left',69),('right',69),('right',81),('right',90)]
 for h,n in cases:
  for case,mode in [('reference','legacy'),('shared_drag','bass_drag'),('no_drag','off')]:
   d,m,v=run(h,n,drag_mode=mode);v['case']=case;rows.append(v);clips[case].append(d+v['legacy_mix']*m);print(h,n,case,v['legacy_rms'],v['sd0_mm'],flush=True)
 with open(ROOT/'drag_probe.csv','w') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 gain=min(r.GAIN,.95/max(np.max(abs(y)) for ys in clips.values() for y in ys));
 for name,ys in clips.items():write(ROOT/f'drag_{name}.wav',SR,(gain*np.concatenate([np.pad(y,(0,SR*3//2-len(y))) for y in ys])).astype('float32'))
 with open(ROOT/'drag_manifest.csv','w') as f:w=csv.writer(f);w.writerow(['hand','midi','start_s','gain']);w.writerows([[h,n,i*1.5,gain] for i,(h,n) in enumerate(cases)])
if __name__=='__main__':main()
