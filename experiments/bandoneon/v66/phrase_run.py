from geometry_audit import *
from types import SimpleNamespace
if __name__=='__main__':
 fixed((75,480,'current'))
 gs=pd.read_csv(Path(os.environ.get('V64_INPUT','/mnt/data/v64'))/'gestures.csv');allrows=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for g,v in [('timing_only','current'),('reference_shaped','current'),('reference_shaped','historical_gap')]:
   dry=0
   for rr,d in pool.map(phrase,[(SimpleNamespace(**row),v) for row in gs[gs.variant==g].to_dict('records')]):allrows+=rr;dry+=d
   write(D/f'{g}_{v}_dry.wav',SR,(b.GAIN*dry).astype('float32'))
   pd.DataFrame(allrows).to_csv(D/'phrase.csv',index=False);print('phrase',g,v,flush=True)
