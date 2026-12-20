import {readFileSync,readdirSync} from 'node:fs';
const paths=readdirSync('.').filter(p=>/^(legacy|steady|full|relative)-(legacy|hybrid)-B-(96000|192000|384000)-650-350\.json$/.test(p)).sort();
if(paths.length!==17)throw Error('expected 17 full runs');
console.log('[\n'+paths.map(p=>JSON.stringify(JSON.parse(readFileSync(p,'utf8')))).join(',\n')+'\n]');
