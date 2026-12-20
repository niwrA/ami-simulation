import {readFileSync,readdirSync,writeFileSync} from 'node:fs';
const paths=readdirSync('.').filter(p=>/^(legacy|access|hybrid|rest-matched)-[BC]-(96000|192000|384000)-(650-350|800-200)-(1|4)\.json$/.test(p)).sort();
if(paths.length!==13)throw Error('expected 13 full runs');
const geometryMaps={},runs=paths.map(p=>{
 const {geometry,...r}=JSON.parse(readFileSync(p,'utf8'));
 const id=r.name+'-'+r.reach;
 if(geometryMaps[id]) {
  if(JSON.stringify(geometryMaps[id].staticRatios)!==JSON.stringify(geometry.staticRatios))throw Error('inconsistent rest geometry');
 }else geometryMaps[id]={L:geometry.L,staticRatios:geometry.staticRatios};
 const {staticRatios,L,...dynamic}=geometry;
 return {...r,geometry:{restMap:id,...dynamic}};
});
writeFileSync('geometry_maps.json',JSON.stringify(geometryMaps)+'\n');
writeFileSync('results.json','[\n'+runs.map(r=>JSON.stringify(r)).join(',\n')+'\n]');
