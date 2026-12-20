// Uniform 1D cavity, finite volume pressure nodes and face volume flows.
// No cascade: the last face is the original outlet neck, not a second resonator.
export function makeDuct({C,I,R,rho=1.2,c=343,mu=1.81e-5,L,N,H,loss='viscous',sites=[0,0]}){
 if(!Number.isInteger(N)||N<1||!(L>0)||sites.some(s=>!Number.isInteger(s)||s<0||s>=N))throw Error('bad duct geometry');
 if(!['viscous','none'].includes(loss))throw Error('bad loss');
 const V=C*rho*c*c,A=V/L,dx=L/N,cc=C/N;
 const wallR=loss==='viscous'?2*Math.sqrt(Math.PI*A)*L/A**2*Math.sqrt(rho*mu*2*Math.PI*1000/2):0;
 const vec=()=>new Float64Array(N),p=vec(),q=vec(),pm=vec(),qm=vec(),prev=vec(),a=vec(),b=vec(),inv=vec(),up=vec(),inert=vec(),resist=vec();
 for(let j=0;j<N;j++){
  inert[j]=j===N-1?I:rho*dx/A;resist[j]=j===N-1?R:wallR/N;
  inv[j]=1/(1+H*resist[j]/inert[j]);a[j]=H/inert[j]*inv[j];
 }
 const h=H/cc,diag=vec(),upper=vec();
 for(let j=0;j<N;j++){
  const lower=j?-h*a[j-1]:0;diag[j]=1/(1+h*(a[j]+(j?a[j-1]:0))-(j?lower*upper[j-1]:0));
  upper[j]=j<N-1?-h*a[j]*diag[j]:0;
 }
 function solve(s0,s1){
  for(let j=0;j<N;j++)b[j]=q[j]*inv[j];
  for(let j=0;j<N;j++){
   const src=(j===sites[0]?s0:0)+(j===sites[1]?s1:0);
   const v=p[j]+h*(src+(j?b[j-1]:0)-b[j]);
   up[j]=(v+(j?h*a[j-1]*up[j-1]:0))*diag[j];
  }
  let err=0;
  for(let j=N-1;j>=0;j--){
   pm[j]=up[j]-(j<N-1?upper[j]*pm[j+1]:0);
   err=Math.max(err,Math.abs(pm[j]-prev[j])/1000);prev[j]=pm[j];
   const flow=b[j]+a[j]*(pm[j]-(j<N-1?pm[j+1]:0));
   err=Math.max(err,Math.abs(flow-qm[j])/.001);qm[j]=flow;
  }
  return err;
 }
 function advance(s0,s1,dt){
  let delta=0,energy=0,loss=0,neckLoss=0,eq=0;
  const work=dt*(pm[sites[0]]*s0+pm[sites[1]]*s1);
  for(let j=0;j<N;j++){
   const src=(j===sites[0]?s0:0)+(j===sites[1]?s1:0);
   eq=Math.max(eq,Math.abs(pm[j]-p[j]-h*(src+(j?qm[j-1]:0)-qm[j]))/1000,
    Math.abs(qm[j]-q[j]-H/inert[j]*(pm[j]-(j<N-1?pm[j+1]:0)-resist[j]*qm[j]))/.001);
   const p1=2*pm[j]-p[j],q1=2*qm[j]-q[j];
   delta+=.5*cc*(p1*p1-p[j]*p[j])+.5*inert[j]*(q1*q1-q[j]*q[j]);
   energy+=.5*cc*p1*p1+.5*inert[j]*q1*q1;
   const dissip=dt*resist[j]*qm[j]**2;loss+=dissip;if(j===N-1)neckLoss=dissip;
   p[j]=p1;q[j]=q1;
  }
  return {delta,energy,loss,neckLoss,lineLoss:loss-neckLoss,error:Math.abs(delta-work+loss),eq};
 }
 return {pm,qm,solve,advance,meta:{L,N,loss,sites,V,A,dx,wallR,cc,internalInertance:rho*dx/A,I,R}};
}
