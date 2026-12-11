"""Extract exact pitches and beat timings from the specified Tango Arranger preset.
Input must be a local copy of that preset at the documented commit.
"""
import argparse,json,hashlib
from pathlib import Path
COMMIT='bd659fbbf754d276e61d2922e357944ffaa86569'
BLOB='962d9b050c5d7ac17ac46a86a04edb4bc5126bdc'
PATH='src/presets/la-melodia-de-nuestros-adios.json'
def extract(raw):
 sha=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
 if sha!=BLOB:raise ValueError(f'Preset differs from frozen source: {sha}')
 s=json.loads(raw);out=dict(source='niwrA/tango-arranger/'+PATH,commit=COMMIT,blob=BLOB,bpm=s['bpm'],beats=s['beats'],segments=[])
 for a,b in [(0,8),(64,72)]:
  seg=dict(start=a,end=b)
  for h,part in [('right','Bandoneon I'),('left','Contrabass')]:
   seg[h]=[[n['pitch'],n['start'],n['duration']] for n in s['generatedScore'][part] if a<=n['start']<b]
  out['segments'].append(seg)
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('preset',type=Path);p.add_argument('--out',type=Path,default=Path(__file__).parent/'source_excerpt.json');a=p.parse_args();a.out.write_text(json.dumps(extract(a.preset.read_bytes()),indent=2))
