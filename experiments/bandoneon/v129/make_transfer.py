from pathlib import Path
import hashlib,base64,json
p=Path(__file__).parent
files=[*sorted(p.glob('*.py')),p/'README.md',p/'d2_parameters.json',p/'screen/summary.csv',p/'confirm/summary.csv',p/'contraction96_complete.csv',p/'contraction192_complete.csv',p/'musical_spectrum.csv',p/'musical/C_tuned_summary.json',p/'listening.json']
# No score, audio, private per-note rows, or raw source data in Git.
manifest=[];rows=[]
for f in files:
 b=f.read_bytes();name='experiments/bandoneon/v129/'+str(f.relative_to(p));sha=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest();manifest.append(dict(path=name,git_blob=sha,bytes=len(b)));s=base64.b64encode(b).decode();chunks=[s[i:i+1800] for i in range(0,len(s),1800)] or [''];rows.extend(json.dumps([name,sha,i,len(chunks),c],separators=(',',':')) for i,c in enumerate(chunks))
f=p/'RECOVERY.json';b=json.dumps(dict(files=manifest),indent=2).encode()+b'\n';f.write_bytes(b);name='experiments/bandoneon/v129/RECOVERY.json';sha=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest();s=base64.b64encode(b).decode();chunks=[s[i:i+1800] for i in range(0,len(s),1800)];rows.extend(json.dumps([name,sha,i,len(chunks),c],separators=(',',':')) for i,c in enumerate(chunks));(p.parent/'v129-github-transfer.txt').write_text('\n'.join(rows)+'\n');print('files',len(files)+1,'lines',len(rows))
