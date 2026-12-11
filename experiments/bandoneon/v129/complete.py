from pathlib import Path
import pandas as pd
from contraction_trial import run,CASES
for folder,fs,cases in [('contraction96',96000,list(CASES)),('contraction192',192000,['base','open_rise','steep_rise'])]:
 p=Path(folder); d=pd.read_csv(p/'summary.csv'); rows=[]
 for name in ['B','C']:
  for case in cases:
   if len(d[(d.founder==name)&(d.case==case)])!=2:
    print('rerun',folder,name,case,flush=True);rows.extend(run(name,case,fs,650,350,p))
 if rows:d=pd.concat([d,pd.DataFrame(rows)],ignore_index=True)
 assert len(d)==4*len(cases)
 d.to_csv(folder+'_complete.csv',index=False)
