import cv2,numpy as np,csv,sys
from pathlib import Path
out=Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=True)
from scipy import signal
from scipy.io import wavfile
p=sys.argv[1]; cap=cv2.VideoCapture(p); cv2.setNumThreads(1)
fs,au=wavfile.read(sys.argv[2]); au=au.astype(float)/32768
# ROI coordinates on half-size frames, selected manually from contact sheet. Left/right are image sides.
windows=[(80,1669,(185,155,227,211),(282,150,310,204)),(101,743,(173,147,213,218),(338,150,375,213)),(105,495,(168,119,215,154),(322,141,363,199)),(22,786,(182,148,220,196),(293,143,319,204))]
rows=[]; traces=[]
for st,f0,*rois in windows:
 cap.set(cv2.CAP_PROP_POS_MSEC,st*1000); ok,im=cap.read(); prev=cv2.cvtColor(cv2.resize(im,(556,256)),cv2.COLOR_BGR2GRAY); tracks=[]
 for x0,y0,x1,y1 in rois:
  mask=np.zeros_like(prev); mask[y0:y1,x0:x1]=255; pts=cv2.goodFeaturesToTrack(prev,80,.005,3,mask=mask); tracks.append(pts)
 series=[]
 for j in range(89):
  ok,im=cap.read();
  if not ok:break
  cur=cv2.cvtColor(cv2.resize(im,(556,256)),cv2.COLOR_BGR2GRAY); obs=[]
  for i,pts in enumerate(tracks):
   nxt,stat,err=cv2.calcOpticalFlowPyrLK(prev,cur,pts,None,winSize=(17,17),maxLevel=2); good=stat[:,0].astype(bool)&(err[:,0]<30); delta=(nxt-pts)[good,0]; obs.extend(np.median(delta,axis=0) if len(delta) else [np.nan,np.nan]); tracks[i]=nxt[good].reshape(-1,1,2)
  series.append(obs);prev=cur
 v=np.array(series); ts=st+(np.arange(len(v))+1)/30
 if not np.isfinite(v).all():print('bad',st);continue
 # displacement integrated from local motion (pixel units), bandpass; differential width
 pos=np.cumsum(v,axis=0); width=pos[:,2]-pos[:,0]; sigs=[pos[:,0],pos[:,1],pos[:,2],pos[:,3],width]
 # narrowband amplitude, sampled on video timebase
 a=au[int(st*fs):int((st+3)*fs)].mean(1); zz=signal.sosfiltfilt(signal.butter(4,[f0-18,f0+18],btype='bandpass',fs=fs,output='sos'),a); env=np.abs(signal.hilbert(zz)); e=np.interp(ts-st,np.arange(len(a))/fs,env); e=e/np.median(e)
 filt=signal.butter(3,[2.5,9],btype='bandpass',fs=30,output='sos'); ef=signal.sosfiltfilt(filt,e); ff,pp=signal.periodogram(ef,30,window='hann'); k=np.where((ff>=2.5)&(ff<=9))[0]; ae=ff[k[np.argmax(pp[k])]]
 for name,s in zip(['left_x','left_y','right_x','right_y','width'],sigs):
  sf=signal.sosfiltfilt(filt,s); ff,pp=signal.periodogram(sf,30,window='hann'); k=np.where((ff>=2.5)&(ff<=9))[0]; mf=ff[k[np.argmax(pp[k])]]; corr=np.corrcoef(ef,sf)[0,1]; rows.append((st,f0,name,ae,mf,np.std(sf),corr,np.std(ef)))
 for j,tt in enumerate(ts):traces.append((tt,st,*pos[j],width[j],e[j]))
 print(st,rows[-5:])
for fn,header,data in [('motion.csv',['window_s','audio_component_hz','motion','audio_mod_hz','motion_mod_hz','motion_band_sd_px_halfsize','zero_lag_corr','audio_band_sd_relative'],rows),('motion_traces.csv',['time_s','window_s','left_x_px','left_y_px','right_x_px','right_y_px','width_px','audio_amplitude_relative'],traces)]:
 with open(out/fn,'w') as w:wr=csv.writer(w);wr.writerow(header);wr.writerows(data)
