// Independent remeasurement of the v139 reed power balance. The archived
// kernel is not copied or modified on disk. Check its exact blob before
// instrumenting accepted midpoint equations, and verify an unmodified control.
import {readFileSync} from "node:fs";
import {createHash} from "node:crypto";
import {simulate as frozen} from "../v139/coupled_midpoint.mjs";
const kernel = new URL("../v139/coupled_midpoint.mjs", import.meta.url);
const params = new URL("../v134/d2_parameters.json", import.meta.url);
function verified(url, sha) {
  const b=readFileSync(url);
  const id=createHash("sha1").update("blob "+b.length+"\0").update(b).digest("hex");
  if(id!==sha)throw Error("unexpected archive blob "+url+" "+id);
  return b.toString("utf8");
}
let src=verified(kernel,"55e9301ca514a6e4d6bb30e8ca3739b841e21bec");
const D=JSON.parse(verified(params,"fba3040b189cecf583bc8654361a4bbc56b494fb"));
function once(a,b) {
  if(src.split(a).length!==2)throw Error("nonunique instrumentation anchor: "+a);
  src=src.replace(a,b);
}
once("tol=1e-9,limit=40,duration=2.2","tol=1e-9,limit=40,duration=2.2,jetMultiplier=1,dragMultiplier=1,windowStart=1,windowEnd=1.6");
once("let finalEnergy=0;",`let finalEnergy=0;
 const sums=Array.from({length:2},()=>({pressureWork:0,jetWork:0,dragLoss:0,modalLoss:0,deltaE:0}));
 let windowSteps=0, windowGeometry=0,windowGeometryAbs=0;`);
function replaceN(a,b,n) {
  if(src.split(a).length!==n+1)throw Error("unexpected instrumentation anchor count: "+a);
  src=src.replaceAll(a,b);
}
replaceN("jf=-.32*w*dx*.25*rho*jet*Math.abs(jet),",
         "jf=jetMultiplier*(-.32*w*dx*.25*rho*jet*Math.abs(jet)),",2);
replaceN("drag=-Math.sign(localv)*D.drag[r]*Math.max(0,Math.abs(localv)-D.threshold[r])**2*dx*.5;",
         "drag=dragMultiplier*(-Math.sign(localv)*D.drag[r]*Math.max(0,Math.abs(localv)-D.threshold[r])**2*dx*.5);",2);
once("let jwork=0,dragwork=0,loss=0,jdelta=0,gdelta=0,rdelt=0,damp=0,jend=0,rend=0;",
     `let jwork=0,dragwork=0,loss=0,jdelta=0,gdelta=0,rdelt=0,damp=0,jend=0,rend=0;
 const inWindow=i>=Math.round(windowStart*fs)&&i<Math.round(windowEnd*fs);
 if(inWindow)windowSteps++;`);
once("jwork+=dt*jf*localv;dragwork-=dt*drag*localv;",
     "if(inWindow){sums[r].jetWork+=dt*jf*localv;sums[r].dragLoss-=dt*drag*localv;} jwork+=dt*jf*localv;dragwork-=dt*drag*localv;");
once("x[j]=x1;v[j]=v1;rend",
     `if(inWindow){const a=sums[Math.floor(j/3)];a.pressureWork-=dt*area[j]*dp*vm[j];
 a.modalLoss+=dt*c[j]*vm[j]**2;
 a.deltaE+=.5*m[j]*(v1*v1-v[j]*v[j])+.5*k[j]*(x1*x1-x[j]*x[j]);}
 x[j]=x1;v[j]=v1;rend`);
once("geometryWork+=gdelta;geometryAbs+=Math.abs(gdelta);",
     "if(inWindow){windowGeometry+=gdelta;windowGeometryAbs+=Math.abs(gdelta);} geometryWork+=gdelta;geometryAbs+=Math.abs(gdelta);");
once("return {fs,peak,energyErr,jetResidual,jetMax,stiffness,reverseSteps,mom0,mom1,out,xx0,xx1,pressure,solver:",
     "return {audit:{sums,windowSteps,windowGeometry,windowGeometryAbs},fs,peak,energyErr,jetResidual,jetMax,stiffness,reverseSteps,mom0,mom1,out,xx0,xx1,pressure,solver:");
const cli=src.indexOf("if(process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url))");
if(cli<0)throw Error("CLI not found");
const {simulate}=await import("data:text/javascript;base64,"+Buffer.from(src.slice(0,cli)).toString("base64"));

const [caseName="baseline",rate="96000",press="650",durationText="1.6",startText="1",endText="1.6"]=process.argv.slice(2);
const variants={baseline:[1,1],noJet:[0,1],noDrag:[1,0]};
if(!Object.hasOwn(variants,caseName))throw Error("invalid case");
const fs=Number(rate),pressure=Number(press),duration=Number(durationText),windowStart=Number(startText),windowEnd=Number(endText);
if(![fs,pressure,duration,windowStart,windowEnd].every(Number.isFinite)||fs<=0||pressure<=0||windowStart<0||windowEnd<=windowStart||windowEnd>duration)throw Error("invalid arguments");
const [jetMultiplier,dragMultiplier]=variants[caseName];
const options={duration,jetMultiplier,dragMultiplier,windowStart,windowEnd};
const s=simulate(D,"B",fs,pressure,pressure,options);
let parity=null;
if(caseName==="baseline") {
  const ref=frozen(D,"B",fs,pressure,pressure,{duration});
  const names=["mom0","mom1","out","xx0","xx1","pressure"];
  parity=names.every(k=>Buffer.from(s[k].buffer).equals(Buffer.from(ref[k].buffer))) &&
   JSON.stringify(s.energy)===JSON.stringify(ref.energy) &&
   JSON.stringify(s.solver)===JSON.stringify(ref.solver);
  if(!parity)throw Error("unit-multiplier instrumented kernel is not bitwise identical");
}
const elapsed=s.audit.windowSteps/fs, i0=Math.round(windowStart*fs),i1=Math.round(windowEnd*fs);
if(s.audit.windowSteps!==i1-i0)throw Error("invalid window count");
const power=s.audit.sums.map((r,j)=>{
  const p=Object.fromEntries(Object.entries(r).map(([k,v])=>[k,v/elapsed*1e6]));
  const w=(j?s.xx1:s.xx0).subarray(i0,i1);
  let squares=0,peak=0,mean=0;
  for(const x of w){mean+=x;squares+=x*x;peak=Math.max(peak,Math.abs(x));}
  return {...p,closure:p.pressureWork+p.jetWork-p.dragLoss-p.modalLoss-p.deltaE,
    B1MeanMm:mean/w.length*1e3,B1RmsMm:Math.sqrt(squares/w.length)*1e3,B1PeakMm:peak*1e3};
});
const total=Object.fromEntries(["pressureWork","jetWork","dragLoss","modalLoss","deltaE","closure"].map(k=>[k,power.reduce((a,b)=>a+b[k],0)]));
console.log(JSON.stringify({caseName,fs,pressure,duration,windowStart,windowEnd,jetMultiplier,dragMultiplier,parity,
  powerMicrowatts:power,totalMicrowatts:total,windowGeometryJ:s.audit.windowGeometry,windowGeometryAbsJ:s.audit.windowGeometryAbs,
  solver:s.solver,energy:s.energy,peakModalCoordinateOverLength:s.peak},null,2));
