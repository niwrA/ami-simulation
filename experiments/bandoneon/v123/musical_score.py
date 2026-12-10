"""Original four-bar D-minor lyrical exercise, not the melody of Oblivion.
Each event is (hand,MIDI,start beat,duration in beats). Single pull direction.
"""
import numpy as np
import csv
from pathlib import Path
# 80 bpm, 16 beats, plus precharge and release tail.
BPM=80
LEAD=.20
BEAT=60/BPM
EVENTS=[
 ('left',38,0,1.90),('left',45,1.0,.48),('left',41,2,1.82),('left',45,2.52,.40),
 ('left',43,4,1.92),('left',46,5.02,.52),('left',38,6,1.78),('left',43,6.52,.42),
 ('left',45,8,2.0),('left',41,9.0,.42),('left',45,10,1.86),('left',43,10.48,.46),
 ('left',38,12,3.8),('left',41,13.50,2.10),('left',45,14.0,1.60),
 ('right',65,0,.92),('right',69,.9,.57),('right',74,1.45,1.10),('right',73,2.52,.43),('right',74,2.98,.43),('right',69,3.42,.51),
 ('right',70,4,1.48),('right',69,5.45,.45),('right',67,5.92,.62),('right',65,6.53,1.29),
 ('right',64,8,.95),('right',67,8.94,.53),('right',69,9.46,.50),('right',73,9.97,1.0),('right',69,11,.40),('right',64,11.44,.50),
 ('right',65,12,.76),('right',64,12.76,.32),('right',62,13.10,2.72),
]
NOTES=sorted(set((h,n) for h,n,a,b in EVENTS))
DURATION=LEAD+16*BEAT+.45

def events_seconds():
 return [(h,n,LEAD+a*BEAT,LEAD+(a+b)*BEAT) for h,n,a,b in EVENTS]

def controls(t,area_fraction,expressive=True):
 def ramp(a,d):return .5-.5*np.cos(np.pi*np.clip((t-a)/d,0,1))
 # A low-frequency bellows command with small phrase accents shared by both hands.
 # No per-note gain. Same command and key timing for all physical candidates.
 if expressive:
  times=np.array([0,.15,.25,1.25,2.3,3.2,4.7,5.9,6.2,7.8,9.0,9.5,10.4,11.1,12.0,12.65]);values=np.array([0,500,560,630,550,600,520,490,580,640,610,530,600,450,365,0]);p=np.interp(t,times,values)
 else:p=550*ramp(.005,.04)*(1-ramp(DURATION-.25,.20))
 u=[]
 for h,n in NOTES:
  depth=np.zeros_like(t)
  for hh,nn,a,b in events_seconds():
   if (h,n)!=(hh,nn):continue
   d=.008 if h=='left' else (.004 if b-a<.40 else .009)
   if not expressive:d=.008
   depth=np.maximum(depth,.004*ramp(a,d)*(1-ramp(b,.012)))
  u.append(area_fraction(depth))
 return p,np.array(u)

if __name__=='__main__':
 with (Path(__file__).parent/'score.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['hand','midi','on_s','off_s']);w.writerows(events_seconds())
