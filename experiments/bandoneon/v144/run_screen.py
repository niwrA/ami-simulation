"""Reproduce the v1.44 D2 screen; collect verified JSON and retain all spectral metrics."""
import argparse,json,math,subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
P=Path(__file__).parent
SPECS=[
'B 96000 650 350 .16 40 thermal 0',
'B 96000 650 350 .16 40 dynamic-viscous 0',
'B 96000 650 350 .12 30 thermal 0',
'B 96000 650 350 .08 20 thermal 0',
'B 96000 650 350 .04 10 thermal 0',
'B 96000 650 350 .16 40 thermal 0 2.2 .5',
'B 96000 650 350 .16 40 thermal 0 2.2 1',
'B 96000 650 350 .16 40 thermal 0 2.2 2',
'B 96000 650 350 .08 20 thermal 0 2.2 1',
'B 192000 650 350 .16 80 thermal 0 2.2 1',
'B 192000 650 350 .16 80 thermal 0 2.2 2',
'B 192000 650 350 .08 40 thermal 0 2.2 1',
]
parser=argparse.ArgumentParser()
parser.add_argument('directory',type=Path);parser.add_argument('--collect-only',action='store_true');parser.add_argument('--jobs',type=int,default=1);args=parser.parse_args()
args.directory.mkdir(parents=True,exist_ok=True)
def file(spec):return args.directory/(spec.replace(' ','_')+'.json')
def run(spec):
    with file(spec).open('w') as f:subprocess.run(['node',str(P/'coupled.mjs'),*spec.split()],stdout=f,check=True)
if not args.collect_only:
    with ThreadPoolExecutor(args.jobs) as pool:list(pool.map(run,SPECS))
rows={spec:json.loads(file(spec).read_text()) for spec in SPECS}
checks={'maximumMidpointEquationResidual':max(r['solver']['maxEq'] for r in rows.values()),
        'maximumDuctStepEnergyResidualJ':max(a['energyErr'] for r in rows.values() for a in r['rows']),
        'maximumWholeRunAccountingResidualJ':max(abs(r['energy']['wholeRunResidual']) for r in rows.values())}
checks['combinedTimeAndMeshRefinement']={}
for a,b in ((6,9),(7,10),(8,11)):
    checks['combinedTimeAndMeshRefinement'][SPECS[b]]=[{
        'phase':ra['phase'],'pitchDeltaCents':rb['mechanicalCents']-ra['mechanicalCents'],
        'harmonicRmsDb':math.sqrt(sum((x-y)**2 for x,y in zip(ra['harmonicDb'],rb['harmonicDb']))/64),
        'absolute4To8kDeltaDb':rb['bandsDbReOneModelUnit']['4000_8000']-ra['bandsDbReOneModelUnit']['4000_8000']
        } for ra,rb in zip(rows[SPECS[a]]['rows'],rows[SPECS[b]]['rows'])]
assert checks['maximumMidpointEquationResidual']<1e-8
assert checks['maximumDuctStepEnergyResidualJ']<1e-10
assert checks['maximumWholeRunAccountingResidualJ']<1e-8
(P/'coupled_results.json').write_text(json.dumps({'specs':SPECS,'runs':list(rows.values()),'verification':checks},separators=(',',':'))+'\n')
print(json.dumps(checks,indent=2))
for spec,r in rows.items():
    print(spec,'attack',r['oscillation']['attack']['threshold50TimeS'],'line loss',r['energy']['lineLoss'],'outlet loss',r['energy']['outletLoss'])
    for a,o in zip(r['rows'],r['oscillation']['rows']):
        print(' ',a['phase'],*(round(a[k],2) for k in ('mechanicalCents','octaveHz','h10','h22','h8_16','h17_24','h25_64')),round(a['bandsDbReOneModelUnit']['4000_8000'],2),'pp',round(o['lower']['peakToPeakMm'],2),a['nominalHarmonicComparisonValid'])
