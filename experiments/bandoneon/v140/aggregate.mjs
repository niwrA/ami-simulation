import {readFileSync, readdirSync} from 'node:fs';
import {annotateRows} from './reciprocal_inertance.mjs';
const D=JSON.parse(readFileSync(new URL('../v134/d2_parameters.json',import.meta.url),'utf8'));
// Run from v140, after redirecting the individual CLI results into *-B-rate-650-350.json.
const rows=readdirSync('.').filter(p=>/^(v139|paired(?:-no-empirical|-balanced-empirical)?)-B-(96000|192000|384000)-650-350\.json$/.test(p)).sort().map(p=>{
 const r=JSON.parse(readFileSync(p,'utf8'));
 return {...r,rows:annotateRows(D,r.rows)};
});
if(rows.length!==11)throw Error('expected 11 full run outputs');
console.log('[\n'+rows.map(r=>JSON.stringify(r)).join(',\n')+'\n]');
