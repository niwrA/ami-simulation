"""El Choclo, opening pickup and four measures; original accompaniment.
Melody: John Chambers (2005) ABC transcription of Villoldo's public-domain composition,
https://abcnotation.com/tunePage?a=trillian.mit.edu%2F~jc%2Fmusic%2Fabc%2FArgentina%2FChoclo%2F0000
Transposed A minor to D minor (down seven semitones), grace notes omitted.
First 2 bars staccato, next 2 legato; 2/4, quarter=92. One pull direction.
"""
import numpy as np
import csv
from pathlib import Path
BPM=92;BEAT=60/BPM;UNIT=BEAT/4;LEAD=.20
# ABC: EEF | FEEA Accf | f2{gf}e2 zeea | aeec cddc | c2{dc}B2 zEEF |
# units are sixteenths. (MIDI in Am, length); None is rest.
MELODY=[[(64,1),(64,1),(65,1)],[(65,1),(64,1),(64,1),(69,1),(69,1),(72,1),(72,1),(77,1)],[(77,2),(76,2),(None,1),(76,1),(76,1),(81,1)],[(81,1),(76,1),(76,1),(72,1),(72,1),(74,1),(74,1),(72,1)],[(72,2),(71,2),(None,1),(64,1),(64,1),(65,1)]]
EVENTS=[];k=0
for bar,seq in enumerate(MELODY):
 for pitch,n in seq:
  if pitch is not None:
   # Key-off before next key-on for staccato. Long notes retain their nominal duration.
   frac=.68 if bar<=2 and n==1 else (.94 if bar<=2 else .98)
   EVENTS.append(('right',pitch-7,k*UNIT,n*UNIT*frac))
  k+=n
# Own reduction: marcato in first two bars, sustained bass and chord in next two.
for bar in range(4):
 a=(3+bar*8)*UNIT
 if bar<2:
  for beat in range(2):
   t=a+beat*BEAT
   EVENTS.extend([('left',38 if beat==0 else 45,t,.32*BEAT),('left',41,t+.5*BEAT,.30*BEAT),('left',45,t+.5*BEAT,.30*BEAT)])
 elif bar==2:
  EVENTS.extend([('left',38,a,1.88*BEAT),('left',41,a+.5*BEAT,1.35*BEAT),('left',45,a+.5*BEAT,1.35*BEAT)])
 else:
  EVENTS.extend([('left',45,a,1.88*BEAT),('left',43,a+.50*BEAT,1.35*BEAT),('left',49,a+.50*BEAT,1.35*BEAT)])
NOTES=sorted(set((h,n) for h,n,a,b in EVENTS));DURATION=LEAD+k*UNIT+.40

def events_seconds():return [(h,n,LEAD+a,LEAD+a+b) for h,n,a,b in EVENTS]
def controls(t,area_fraction,expressive=True):
 def ramp(a,d):return .5-.5*np.cos(np.pi*np.clip((t-a)/d,0,1))
 # Stronger first two bars, softer connected second half; modest beat accents.
 start=LEAD+3*UNIT;switch=start+4*BEAT;end=start+8*BEAT
 p=np.interp(t,[0,.15,start,switch-.10,switch+.12,end-.15,end+.08,DURATION],[0,570,620,600,490,470,410,0])
 for j in range(4):
  at=start+j*BEAT;p+=55*(ramp(at-.025,.025)-ramp(at+.075,.10))
 if not expressive:p=550*ramp(.005,.04)*(1-ramp(DURATION-.25,.20))
 u=[]
 for h,n in NOTES:
  depth=np.zeros_like(t)
  for hh,nn,a,b in events_seconds():
   if (h,n)==(hh,nn):depth=np.maximum(depth,.004*ramp(a,.004 if a<switch else .008)*(1-ramp(b,.010)))
  u.append(area_fraction(depth))
 return p,np.array(u)
if __name__=='__main__':
 with (Path(__file__).parent/'score.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['hand','midi','on_s','off_s']);w.writerows(events_seconds())
 print(NOTES,DURATION,len(EVENTS))
