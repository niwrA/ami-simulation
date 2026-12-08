"""Recover missing rows from separately completed experiment batches, if needed."""
import sys,os,zipfile,importlib
from pathlib import Path
import pandas as pd
root,archive,out=map(Path,sys.argv[1:4]);os.environ['V69_OUT']=str(out);sys.path.insert(0,str(root))
from loading import parameters,ga
with zipfile.ZipFile(archive) as z:src=z.read('experiment.py').decode()
for module,filename,cases in [('experiment','metrics.csv',[('left',38,p,q,192000) for p in (200,500,800) for q in (0,3,5,10)]+[('left',48,p,q,192000) for p in (500,800) for q in (0,10)]+[('right',84,p,q,192000) for p in (500,800) for q in (0,10)]+[('left',38,800,q,384000) for q in (0,10)]),('shunt_experiment','shunt_metrics.csv',[('left',38,p,q,192000) for p in (200,500,800) for q in (3,10)]+[('left',48,800,10,192000),('right',84,800,10,192000),('left',38,800,10,384000)])]:
 spec=importlib.util.spec_from_file_location("v97_"+module,out/(module+".py"));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.parameters=parameters;m.ga=ga;m.GAIN=ga.b.GAIN;exec(src[src.index('def spectrum('):src.index('def case(')],m.__dict__)
 d=pd.read_csv(out/filename);keys=set(zip(d.hand,d.midi,d.pressure_Pa,d.Q,d.fs));rows=[]
 for args in cases:
  if args not in keys:
   r,*_=m.case(*args);rows.append(r);print(module,args,flush=True)
 if rows:d=pd.concat([d,pd.DataFrame(rows)],ignore_index=True)
 d.to_csv(out/filename,index=False);assert len(d)==len(cases);print(filename,len(d),flush=True)
