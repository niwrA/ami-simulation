"""Local user-supplied MusicXML renderer. Score/audio not included in repo."""
import csv, json, os, sys
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.io.wavfile import write
from scipy.signal import fftconvolve
BASE=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(BASE/'v58'),str(BASE)]
os.environ.setdefault('BANDONEON_LEGACY',str(BASE))
argv=sys.argv;sys.argv=argv[:1]
import benchmark as b
import bandoneon_spatial as sp
sys.argv=argv

def parse(path):
    root=ET.parse(path).getroot();events=[];pending={};offset=0.;div=60;ml=4
    for m in root.find('part').findall('measure'):
        num=int(m.attrib['number']);cur=last=0.
        for e in m:
            if e.tag=='attributes':div=int(e.findtext('divisions',str(div)))
            if e.tag in ('backup','forward'):cur+=float(e.findtext('duration'))/div*(-1 if e.tag=='backup' else 1)
            if e.tag!='note':continue
            dur=float(e.findtext('duration','0'))/div;chord=e.find('chord') is not None;s=last if chord else cur
            if not chord:last=cur;cur+=dur
            if e.find('pitch') is None or dur==0:continue
            n=12*(int(e.findtext('pitch/octave'))+1)+dict(C=0,D=2,E=4,F=5,G=7,A=9,B=11)[e.findtext('pitch/step')]+int(e.findtext('pitch/alter','0'))
            h='right' if e.findtext('staff','1')=='1' else 'left';key=(h,e.findtext('voice','1'),n);ties={i.attrib['type'] for i in e.findall('tie')};row=dict(measure=num,hand=h,midi=n,start=offset+s,end=offset+s+dur)
            if 'stop' in ties and key in pending and abs(pending[key]['end']-row['start'])<1e-6:row=pending[key];row['end']=offset+s+dur
            else:events.append(row)
            if 'start' in ties:pending[key]=row
            else:pending.pop(key,None)
        offset+=ml
    return events

def render(path,out,first,last,bpm=104):
    start=4*(first-1);end=4*last;duration=(end-start)*60/bpm;lead=.25;length=duration+lead+.65;N=round(length*b.SR)
    ev=[dict(e,s=lead+(max(start,e['start'])-start)*60/bpm,z=lead+(min(end,e['end'])-start)*60/bpm) for e in parse(path) if e['end']>start and e['start']<end]
    avail={(h,d,n) for h,d,_,n in b.A.scan.layout()};dirs=[d for d in ['pull','push'] if all((e['hand'],d,e['midi']) in avail for e in ev)]
    missing=[(e['hand'],e['midi']) for e in ev if not any((e['hand'],d,e['midi']) in avail for d in ['pull','push'])];assert not missing,missing
    dry=np.zeros(N);room=np.zeros((N,2));rows=[];groups={}
    for e in ev:groups.setdefault((e['hand'],e['midi']),[]).append(e)
    for (h,n),group in sorted(groups.items()):
        chunks=[]
        for e in sorted(group,key=lambda e:e['s']):
            if chunks and e['s']-chunks[-1][-1]['z']<.45:chunks[-1].append(e)
            else:chunks.append([e])
        src=np.array([2+(.27 if h=='right' else -.27),2.76+((n%4)-1.5)*.018,.77+((n%5)-2)*.012]);ir=.5*(sp.kernel(src,0,'free')+sp.kernel(src,0,'dry'))
        for ch in chunks:
            lo=max(0,round((ch[0]['s']-.08)*b.SR));hi=min(N,round((ch[-1]['z']+.35)*b.SR));t=lo/b.SR+np.arange((hi-lo)*4)/b.FS
            p=np.interp(t,np.r_[0,lead-.05,lead+duration*np.array([0,.15,.25,.5,.82,1]),lead+duration+.25,length],[0,250,270,390,540,360,470,220,0,0]);u=b.A.a.valve(t,[(e['s'],e['z']-.006) for e in ch]);y,x,dp=b.sim(h,n,p,u);dry[lo:hi]+=y
            for ear in range(2):
                z=fftconvolve(y,ir[:,ear]);stop=min(N,lo+len(z));room[lo:stop,ear]+=z[:stop-lo]
            for e in ch:
                a=round((e['s']-lo/b.SR)*b.SR);z=round((e['z']-lo/b.SR)*b.SR);rows.append(dict(e,rms=b.rms(y[a:z]),peak=float(np.max(abs(y[a:z])))))
        print(first,last,h,n,len(group),flush=True)
    out.mkdir(exist_ok=True,parents=True);key=f'm{first}_{last}'
    for name,y in [('dry',dry),('binaural',room)]:write(out/f'{key}_{name}.wav',b.SR,(b.GAIN*y).astype(np.float32));print(key,name,'peak',float(np.max(abs(b.GAIN*y))),flush=True)
    with (out/f'{key}_events.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(sorted(rows,key=lambda x:x['s']))
    meta=dict(first=first,last=last,bpm=bpm,seconds=length,notes=len(ev),common_directions=dirs,gain=b.GAIN,dry_rms=b.rms(dry),binaural_rms=b.rms(room));(out/f'{key}.json').write_text(json.dumps(meta,indent=2));print(meta,flush=True)
if __name__=='__main__':render(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
