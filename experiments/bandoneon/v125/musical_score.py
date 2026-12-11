"""Two excerpts from user-supplied Tango Arranger arrangement, reduced to one instrument.
Bandoneon I right, Contrabass left; B1 raised one octave to modeled range.
"""
import numpy as np
import csv,json
from pathlib import Path
HERE=Path(__file__).parent
SRC=json.loads((HERE/'source_excerpt.json').read_text()); BPM=SRC['bpm']; BEAT=60/BPM; LEAD=.20; GAP=.55; EVENTS=[]
for i,seg in enumerate(SRC['segments']):
 for h in ('right','left'):
  for n,a,d in seg[h]:
   if h=='left' and n<38:n+=12
   start=(a-seg['start'])*BEAT+i*(8*BEAT+GAP)
   gate=(.68 if h=='right' else .72) if i==0 else (.98 if h=='right' else .92)
   EVENTS.append((h,n,start,d*BEAT*gate))
NOTES=sorted(set((h,n) for h,n,a,b in EVENTS));SWITCH=LEAD+8*BEAT+GAP;DURATION=SWITCH+8*BEAT+.45

def events_seconds():return [(h,n,LEAD+a,LEAD+a+b) for h,n,a,b in EVENTS]
def controls(t,area_fraction,expressive=True):
 def ramp(a,d):return .5-.5*np.cos(np.pi*np.clip((t-a)/d,0,1))
 p=np.interp(t,[0,.15,LEAD,LEAD+8*BEAT,SWITCH-.12,SWITCH,SWITCH+2*BEAT,SWITCH+6*BEAT,SWITCH+8*BEAT,DURATION],[0,570,600,540,470,510,550,480,420,0])
 if expressive:
  for i in range(8):
   a=LEAD+i*BEAT;p+=45*(ramp(a-.025,.025)-ramp(a+.07,.11))
 u=[]
 for h,n in NOTES:
  depth=np.zeros_like(t)
  for hh,nn,a,b in events_seconds():
   if (h,n)==(hh,nn):depth=np.maximum(depth,.004*ramp(a,.004 if a<SWITCH else .008)*(1-ramp(b,.010)))
  u.append(area_fraction(depth))
 return p,np.array(u)
if __name__=='__main__':
 with (HERE/'score.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['hand','midi','on_s','off_s']);w.writerows(events_seconds())
 print(NOTES,DURATION,len(EVENTS))
