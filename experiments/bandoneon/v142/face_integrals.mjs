// Dimensionless integration of the two-dimensional face pressure in Ricot et al.
// Eq. 6, 8, appendix B. e=aperture, a=face extent (one half-width in our screen).
// y=s/a, r=e/a. y=u^4 resolves the integrable logarithmic edge singularity.
export function direct(r,n=512){
 if(!(r>0)||n%2)throw Error('positive ratio and even subdivision count required');
 let A1=0,A2=0;
 for(let i=1;i<=n;i++){
  const u=i/n,y=u**4,weight=(i===n?1:i%2?4:2)*4*u**3/(3*n);
  const l=-Math.log1p(r/y)/Math.PI;
  A1+=weight*l*l;A2+=weight*(r+y)*l;
 }
 return [A1,A2,(Math.log(2/r)-1)/Math.PI];
}
const lo=Math.log(1e-5),hi=Math.log(100),n=2048,step=(hi-lo)/n,a1=new Float64Array(n+1),a2=new Float64Array(n+1);
for(let i=0;i<=n;i++){const a=direct(Math.exp(lo+i*step),256);a1[i]=a[0];a2[i]=a[1];}
export function lookup(r){
 const x=(Math.log(r)-lo)/step;
 if(x<0||x>=n)return direct(r);
 const j=Math.floor(x),f=x-j;
 return [a1[j]+f*(a1[j+1]-a1[j]),a2[j]+f*(a2[j+1]-a2[j]),(Math.log(2/r)-1)/Math.PI];
}
