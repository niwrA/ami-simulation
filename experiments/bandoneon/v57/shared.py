"""Diagnostic shared closure; not a new calibrated release."""
from audit import *
def main():
 rows=[]; clips={'reference':[],'shared':[]}; order=list(csv.DictReader(open(ROOT/'manifest.csv')))
 for row in order:
  h,n=row['hand'],int(row['midi']);d,m,v=run(h,n);clips['reference'].append(d+v['legacy_mix']*m);d,m,w=run(h,n,drag_mode='bass_drag');clips['shared'].append(d+.35*m);w['candidate_rms']=w['common_035_rms'];w['reference_rms']=v['legacy_rms'];rows.append(w);print(h,n,w['candidate_rms'],flush=True)
 gain=min(r.GAIN,.95/max(np.max(abs(y)) for ys in clips.values() for y in ys));
 for name,ys in clips.items():write(ROOT/f'full_{name}.wav',SR,(gain*np.concatenate([np.pad(y,(0,SR*3//2-len(y))) for y in ys])).astype('float32'))
 with open(ROOT/'shared.csv','w') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 with open(ROOT/'shared_manifest.csv','w') as f:w=csv.writer(f);w.writerow(['hand','midi','start_s','gain']);w.writerows([[row['hand'],row['midi'],row['start_s'],gain] for row in order])
if __name__=='__main__':main()
