"""Pitch/activation gate, direct 192 kHz gesture checks, and portable reference data."""
from gesture_calibration import *
import copy
rows=json.loads((OUT/'gesture_bank.json').read_text());gated=[]
for r in rows:
 rr=copy.deepcopy(r)
 for m in rr['metrics']:
  m['valid']=bool(m['valid'] and abs(m.get('cents',1e9))<=35 and abs(m.get('octave_mismatch',1e9))<=3)
 fit=fit_gest(rr)
 gated.append(dict(id=r['id'],fs=r['fs'],valid_gestures=sum(m['valid'] for m in rr['metrics']),fit=fit));print('gate',r['id'],gated[-1]['valid_gestures'],fit['gestures'] if fit else None,fit['loss']**.5 if fit else None,flush=True)
save(gated,'pitch_gated.json')
checks=[]
for i in [1,2,4]:
 g=np.array(rows[i]['g']);
 for p,d in [(350,4.),(800,1.5)]:
  m,h,y=simulate(g,'left',38,p,192000,1.05,depth=d*.001)
  checks.append(dict(id=i,pressure=p,depth_mm=d,**m,pitch_gate=bool(m['valid'] and abs(m['cents'])<=35 and abs(m['octave_mismatch'])<=3)));save(checks,'direct_full_rate.json');print('check',checks[-1],flush=True)
# Preserve only derived harmonic observations (not raw private recordings) locally.
raw[raw.start_s.isin(times)].to_csv(OUT/'reference_windows.csv',index=False)
