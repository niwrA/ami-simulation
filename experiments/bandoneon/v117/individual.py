"""Independent reed offsets within prior physical bounds; controlled mutation screen."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json, numpy as np,pandas as pd
from scipy.io.wavfile import write
from individual_render import render,evaluate,FOUNDERS
from evolve import render as old_render
out=Path('individual');out.mkdir(exist_ok=True)
# Check identical parameters reproduce the original output before introducing differences.
g=np.array(FOUNDERS['C']);r0,y0=old_render(g,96000,650,350);r1,y1=render(g,96000,650,350);np.testing.assert_array_equal(y0,y1)
rng=np.random.default_rng(1172); tasks=[]
for i in range(10):
 name=['B','C'][i%2];g=np.array(FOUNDERS[name]);offset=np.exp(rng.normal(0,.27,(4,2)));tasks.append((f'{name}i{i:02}',np.r_[g,offset.ravel()],96000,[(800,200),(650,350)]))
rows=[]
with ProcessPoolExecutor(max_workers=4) as pool:
 for rr in pool.map(evaluate,tasks):
  rows.extend(rr);(out/'population.json').write_text(json.dumps(rows,indent=2));print(rr[0]['name'],[(round(r['loss'],2),[round(x['high_harmonic_peak_share_pct'],1) for x in r.get('features',[])]) for r in rr],flush=True)
best={}
for r in sorted(rows,key=lambda r:r['loss']):best.setdefault(r['name'],r)
tasks=[(r['name'],np.array(r['g']),192000,[(800,200),(650,350)]) for r in list(best.values())[:2]]
confirm=[]
with ProcessPoolExecutor(max_workers=2) as pool:
 for rr in pool.map(evaluate,tasks):confirm.extend(rr);print('confirm',rr[0]['name'],[(round(r['loss'],2),[round(x['high_harmonic_peak_share_pct'],1) for x in r.get('features',[])]) for r in rr],flush=True)
(out/'confirm.json').write_text(json.dumps(confirm,indent=2))
for r in sorted(confirm,key=lambda r:r['loss'])[:1]:
 _,y=render(np.array(r['g']),192000,r['hi'],r['lo']);write(out/f"{r['name']}.wav",48000,y.astype('float32'))
for name,rows in [('screen',rows),('confirm',confirm)]:
 pd.DataFrame([{k:v for k,v in r.items() if k not in ['features','g','response']}|{f'{k}_{i}':v for i,x in enumerate(r.get('features',[])) for k,v in x.items() if not k.startswith('H')} for r in rows]).sort_values('loss').to_csv(out/f'{name}.csv',index=False)
