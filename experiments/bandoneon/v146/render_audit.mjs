// Reconstruct the three existing D2 test waveforms without changing physics.
import {readFileSync,writeFileSync,mkdirSync} from "node:fs";
import {resolve} from "node:path";
import {simulate as lumped} from "../v139/coupled_midpoint.mjs";
import {simulate as distributed} from "../v143/duct_coupled.mjs";
import {simulate as housing} from "../v145/coupled.mjs";
const D=JSON.parse(readFileSync(new URL("../v134/d2_parameters.json",import.meta.url),"utf8"));
const which=process.argv[2],output=resolve(process.argv[3]??"/tmp/v146");
if(!["A","B","C"].includes(which))throw Error("A, B or C");
const fs=192000,opts={tol:1e-9,duration:2.2};
const s=which==="A"?lumped(D,"B",fs,650,350,opts):
 which==="B"?distributed(D,"B",fs,650,350,{...opts,L:.16,Ncells:80,lossMode:"viscous",site1:0}):
 housing(D,"B",fs,650,350,{...opts,L:.04,Ncells:20,housingLength:.08,housingCells:40,areaRatio:2,ports:4,exitLossCoefficient:1,junctionNeck:true});
const buf=new Float64Array(s.out.length),jScale=D.gain/(4*Math.PI*343),qScale=D.gain*.35*1.2/(4*Math.PI);
for(let i=1;i<buf.length-1;i++)buf[i]=fs/2*(jScale*(s.mom0[i+1]-s.mom0[i-1]+s.mom1[i+1]-s.mom1[i-1])+qScale*(s.out[i+1]-s.out[i-1]));
mkdirSync(output,{recursive:true});writeFileSync(resolve(output,which+".f64"),Buffer.from(buf.buffer));
