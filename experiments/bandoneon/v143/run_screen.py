"""Reproduce the coupled runs (Python 3 + Node.js); aggregate and audit existing raw runs.
Usage: python run_screen.py /tmp/v143 --collect-only
       python run_screen.py /tmp/v143 --jobs 2
"""
import argparse,json,math,subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
P=Path(__file__).parent
SPECS=[
'B 96000 650 350 .04 1 none 0',
'B 96000 650 350 .04 10 viscous 0',
'B 96000 650 350 .08 20 viscous 0',
'B 96000 650 350 .16 40 viscous 0',
'B 96000 650 350 .24 60 viscous 0',
'B 96000 650 350 .08 20 none 0',
'B 96000 650 350 .16 40 viscous 20',
'B 192000 650 350 .16 40 viscous 0',
'B 192000 650 350 .16 80 viscous 0',
'B 384000 650 350 .16 80 viscous 0',
'B 192000 650 350 .16 160 viscous 0',
'B 192000 800 200 .16 80 viscous 0',
'C 192000 650 350 .16 80 viscous 0',
'B 192000 650 350 .16 80 viscous 40',
'B 192000 650 350 .16 80 none 0',
]
def comp(a,b):
    pairs=list(zip(a['rows'],b['rows']))
    return [{
        'phase':ra['phase'],'pitchDeltaCents':ra['mechanicalCents']-rb['mechanicalCents'],
        'octaveDeltaHz':ra['octaveHz']-rb['octaveHz'],
        'harmonicRmsDb':math.sqrt(sum((x-y)**2 for x,y in zip(ra['harmonicDb'],rb['harmonicDb']))/64),
        'harmonicMaxAbsDb':max(abs(x-y) for x,y in zip(ra['harmonicDb'],rb['harmonicDb'])),
        'absolute4To8kDeltaDb':ra['bandsDbReOneModelUnit']['4000_8000']-rb['bandsDbReOneModelUnit']['4000_8000']
        } for ra,rb in pairs]
parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);parser.add_argument('--collect-only',action='store_true');parser.add_argument('--jobs',type=int,default=1);args=parser.parse_args()
args.directory.mkdir(parents=True,exist_ok=True)
def file(spec):return args.directory/(spec.replace(' ','_')+'.json')
def run(spec):
    with file(spec).open('w') as f:
        subprocess.run(['node',str(P/'duct_coupled.mjs'),*spec.split()],stdout=f,check=True)
if not args.collect_only:
    with ThreadPoolExecutor(args.jobs) as pool:list(pool.map(run,SPECS))
rows={spec:json.loads(file(spec).read_text()) for spec in SPECS}
base=next(r for r in json.loads((P.parent/'v139/coupled_results.json').read_text()) if (r['name'],r['fs'],r['hi'],r['lo'],r['solver']['tol'])==('B',96000,650,350,1e-9))
control=comp(rows[SPECS[0]],base)
checks={'oneCellVersusV139':control,
        'sameMesh192Versus384':comp(rows[SPECS[8]],rows[SPECS[9]]),
        'mesh40Versus80At192':comp(rows[SPECS[7]],rows[SPECS[8]]),
        'mesh80Versus160At192':comp(rows[SPECS[8]],rows[SPECS[10]]),
        'maximumMidpointEquationResidual':max(r['solver']['maxEq'] for r in rows.values()),
        'maximumDuctStepEnergyResidualJ':max(a['energyErr'] for r in rows.values() for a in r['rows']),
        'maximumWholeRunAccountingResidualJ':max(abs(r['energy']['wholeRunResidual']) for r in rows.values())}
assert max(r['harmonicMaxAbsDb'] for r in control)<1e-6
assert checks['maximumMidpointEquationResidual']<1e-8
assert checks['maximumDuctStepEnergyResidualJ']<1e-10
assert checks['maximumWholeRunAccountingResidualJ']<1e-8
(P/'coupled_results.json').write_text(json.dumps({'specs':SPECS,'runs':list(rows.values()),'verification':checks},separators=(',',':'))+'\n')
print(json.dumps(checks,indent=2))
for spec,r in rows.items():
    print(spec,'attack',r['oscillation']['attack']['threshold50TimeS'])
    for a in r['rows']:
        print(' ',a['phase'],*(round(a[k],2) for k in ('mechanicalCents','octaveHz','h10','h22','h8_16','h17_24','h25_64')),round(a['bandsDbReOneModelUnit']['4000_8000'],2),a['nominalHarmonicComparisonValid'])
