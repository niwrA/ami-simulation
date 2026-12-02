from sweep import *
gain=float(np.genfromtxt(g.c.a.ROOT/'music_levels.csv',delimiter=',',names=True,dtype=None,encoding=None)['gain'][0])
clips={};rows=[]
for name,s,t,v,h in [('legacy',0,0,0,.00022),('tight',1,1,1,.00022),('thin',1,1,1,.00015)]:
 a=[]
 for n in [69,81,84,88,92,95]:
  y,row=run(n,s,t,v,h,seconds=.95,articulation=True);a.append(y);rows.append([name,*row]);print(name,n,row[-1],flush=True)
 clips[name]=np.concatenate(a)
peak=max(np.max(abs(y)) for y in clips.values());gain=min(gain,.95/max(peak,1e-30));print('gain',gain,'peak',peak)
for name,y in clips.items():
 assert np.isfinite(y).all();write(ROOT/f'{name}.wav',48000,(gain*y).astype(np.float32))
with open(ROOT/'listen.csv','w') as f:w=csv.writer(f);w.writerow(['name',*HEADER]);w.writerows(rows)
(ROOT/'gain.txt').write_text(str(gain))
