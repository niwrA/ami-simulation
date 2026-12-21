"""Reproduce the v1.45 D2 series and verify complete runs."""
import argparse,json,math,subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
P=Path(__file__).parent
SPECS=[
'B 96000 650 350 .04 10 0 0 1 1 0',
'B 96000 650 350 .04 10 .08 20 2 4 1',
'B 96000 650 350 .04 10 .08 20 4 4 1',
'B 96000 650 350 .04 10 .08 20 8 4 1',
'B 96000 650 350 .04 10 .08 20 4 1 1',
'B 96000 650 350 .04 10 .08 20 4 2 1',
'B 96000 650 350 .04 10 .16 40 4 4 1',
'B 96000 650 350 .04 10 .16 40 2 4 1',
'B 96000 650 350 .08 20 .08 20 4 2 1',
'B 96000 650 350 .08 20 .08 20 4 4 1',
'B 96000 650 350 .12 30 .08 20 4 2 1',
'B 96000 650 350 .12 30 .08 20 4 4 1',
'B 96000 650 350 .12 30 .08 20 8 4 1',
'B 96000 650 350 .16 40 .08 20 4 4 1',
'B 96000 650 350 .12 30 .16 40 4 4 1',
'B 96000 650 350 .04 10 .08 20 4 4 1 0 2.2 1',
'B 96000 650 350 .04 10 .08 20 4 8 1 0 2.2 1',
'B 96000 650 350 .04 10 .08 20 2 4 1 0 2.2 1',
'B 96000 650 350 .08 20 .08 20 4 4 1 0 2.2 1',
'B 96000 650 350 .04 10 .16 40 4 4 1 0 2.2 1',
'B 192000 650 350 .04 20 .08 40 2 4 1 0 2.2 1',
'B 384000 650 350 .04 20 .08 40 2 4 1 0 2.2 1',
'B 192000 650 350 .04 20 .16 80 4 4 1 0 2.2 1',
'B 192000 650 350 .04 20 .08 40 4 2 1',
'B 192000 800 200 .04 20 .08 40 2 4 1 0 2.2 1',
'C 192000 650 350 .04 20 .08 40 2 4 1 0 2.2 1',
]
parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);parser.add_argument('--collect-only',action='store_true');parser.add_argument('--jobs',type=int,default=1);args=parser.parse_args()
args.directory.mkdir(parents=True,exist_ok=True)
def file(spec):return args.directory/(spec.replace(' ','_')+'.json')
def run(spec):
    with file(spec).open('w') as f:subprocess.run(['node',str(P/'coupled.mjs'),*spec.split()],stdout=f,check=True)
if not args.collect_only:
    with ThreadPoolExecutor(args.jobs) as pool:list(pool.map(run,SPECS))
rows={spec:json.loads(file(spec).read_text()) for spec in SPECS}
def comp(a,b):
    return [{'phase':ra['phase'],'pitchDeltaCents':rb['mechanicalCents']-ra['mechanicalCents'],
      'harmonicRmsDb':math.sqrt(sum((x-y)**2 for x,y in zip(ra['harmonicDb'],rb['harmonicDb']))/64),
      'harmonicMaxDb':max(abs(x-y) for x,y in zip(ra['harmonicDb'],rb['harmonicDb'])),
      'absolute4To8kDeltaDb':rb['bandsDbReOneModelUnit']['4000_8000']-ra['bandsDbReOneModelUnit']['4000_8000']}
      for ra,rb in zip(a['rows'],b['rows'])]
old=json.loads((P.parent/'v144/coupled_results.json').read_text())
ref=old['runs'][old['specs'].index('B 96000 650 350 .04 10 thermal 0')]
checks={'noHousingControl':comp(ref,rows[SPECS[0]]),
        'maximumMidpointEquationResidual':max(r['solver']['maxEq'] for r in rows.values()),
        'maximumDuctStepEnergyResidualJ':max(a['energyErr'] for r in rows.values() for a in r['rows']),
        'maximumWholeRunAccountingResidualJ':max(abs(r['energy']['wholeRunResidual']) for r in rows.values()),
        'refinements':{f'{i}->{j}':comp(rows[SPECS[i]],rows[SPECS[j]]) for i,j in ((17,20),(20,21),(19,22),(5,23))}}
assert max(r['harmonicMaxDb'] for r in checks['noHousingControl'])<1e-6
assert checks['maximumMidpointEquationResidual']<1e-8
assert checks['maximumDuctStepEnergyResidualJ']<1e-10
assert checks['maximumWholeRunAccountingResidualJ']<1e-8
# Split results into two JSON files to keep each manageable and provide all metrics.
for i,sel in enumerate((SPECS[:15],SPECS[15:]),1):
    (P/f'coupled_results_{i}.json').write_text(json.dumps({'specs':sel,'runs':[rows[s] for s in sel]},separators=(',',':'))+'\n')
(P/'verification.json').write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps(checks,indent=2))
for spec,r in rows.items():
    print(spec,'attack',r['oscillation']['attack']['threshold50TimeS'])
    for a,o,p in zip(r['rows'],r['oscillation']['rows'],r['pressureDiagnostics']):
        print(' ',a['phase'],*(round(a[k],2) for k in ('mechanicalCents','octaveHz','h10','h22','h8_16','h17_24','h25_64')),
              round(a['bandsDbReOneModelUnit']['4000_8000'],2),'pp',round(o['lower']['peakToPeakMm'],2),
              'dpAC',round(p['reedDifferential']['rmsAC'],2),a['nominalHarmonicComparisonValid'])
