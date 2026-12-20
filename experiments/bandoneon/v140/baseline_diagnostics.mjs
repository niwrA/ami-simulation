import {readFileSync} from 'node:fs';
import {simulate,analyze} from '../v139/coupled_midpoint.mjs';
import {oscillationDiagnostics,annotateRows} from './reciprocal_inertance.mjs';
const D=JSON.parse(readFileSync(new URL('../v134/d2_parameters.json',import.meta.url),'utf8'));
const [name='B',rate='96000',high='650',low='350']=process.argv.slice(2);
const fs=Number(rate),hi=Number(high),lo=Number(low),s=simulate(D,name,fs,hi,lo);
console.log(JSON.stringify({variant:'v139',name,fs,hi,lo,solver:s.solver,energy:s.energy,rows:annotateRows(D,analyze(D,s)),oscillation:oscillationDiagnostics(D,s)},null,2));
