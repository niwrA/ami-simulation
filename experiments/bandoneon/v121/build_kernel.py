"""Generate unified kernel from frozen v120/v119 source snapshots."""
from pathlib import Path
from textwrap import dedent,indent
D=Path(__file__).parent
p=(D/'legacy_poly_kernel.py').read_text();v=(D/'legacy_valve_kernel.py').read_text()
# Preserve original reed step and add parallel branch using verbatim v119 formulas.
a=v.index('        for r in range(2):\n            force='); b=v.index('        if valve_mode!=0:',a)
body=indent(dedent(v[a:b]),'    ')
header=p[p.index('@njit(cache=True)\ndef reed_step'):p.index('    flow=0.',p.index('def reed_step'))]
header=header.replace('def reed_step','def parallel_step').replace('q,x,v,xx,mom,power):','q,x,v,xx,mom,power,qex,exposed_cd,exposed_path_scale,force_rule):')
par=header+'    flow=0.\n'+body+'    return flow\n\n'
p=p.replace('@njit(cache=True)\ndef run_poly',par+'@njit(cache=True)\ndef run_poly')
p=p.replace('compensation=0.,feedback_tau=.04):','compensation,feedback_tau,closure,exposed_cd,exposed_path_scale,force_rule,valve_mode,closing_pa,valve_hz,valve_Q,perimeter_factor):')
p=p.replace('    rho=1.2; dt=1/fs; nn=', '    rho=1.2; mu=1.81e-5; dt=1/fs; nn=')
p=p.replace('    k=m*(2*np.pi*f)**2; c=m*2*np.pi*f/modal_q\n    area=', '''    if closure.shape!=(nn,) or valve_mode.shape!=(nn,):raise ValueError('bad closure shape')
    for j in range(nn):
        if closure[j]<0 or closure[j]>1 or (closure[j]==1 and split[j]):raise ValueError('unsupported aperture/split')
        if valve_mode[j]<0 or valve_mode[j]>1 or (valve_mode[j] and closure[j]!=1):raise ValueError('unsupported valve')
        if exposed_cd[j]<=0 or exposed_path_scale[j]<=0 or closing_pa[j]<=0 or valve_hz[j]<=0 or valve_Q[j]<=0 or perimeter_factor[j]<=0:raise ValueError('nonpositive closure parameter')
    k=m*(2*np.pi*f)**2; c=m*2*np.pi*f/modal_q
    area=''')
p=p.replace('q=np.zeros((nn,2,n+1,2)); x=', 'q=np.zeros((nn,2,n+1,2)); qex=q.copy(); x=')
p=p.replace('    for i in range(nt):','''    hrest=.0002
    Av=.4*L*W
    kv=Av*closing_pa.reshape((nn,1))/hrest
    mv=kv/(2*np.pi*valve_hz.reshape((nn,1)))**2
    cv=mv*2*np.pi*valve_hz.reshape((nn,1))/valve_Q.reshape((nn,1))
    perimeter=perimeter_factor.reshape((nn,1))*(2*L+W)
    vg=np.full((nn,2),hrest); vv=np.zeros((nn,2)); vq=np.zeros((nn,2))
    vtrace=np.zeros((nn,2,6,nt))
    for i in range(nt):''')
p=p.replace('            opened[j]=','            if valve_mode[j]:total[j]-=np.sum(Av[j]*vv[j])\n            opened[j]=')
line=next(l for l in p.splitlines() if 'flow[j]=reed_step' in l)
call=line.strip().split(';out[j,i]')[0]
parcall=call.replace('reed_step','parallel_step').replace('power[j])','power[j],qex[j],exposed_cd[j],exposed_path_scale[j],force_rule[j])')
# Valve step copied from dynamic v119 branch; preserve floating point order.
vstart=v.index('            for r in range(2):\n                g=vg[r]');vend=v.index('        out[i]=qo;',vstart)
val=dedent(v[vstart:vend]); val=val.replace('if valve_mode==1:','if True:'); val=val.replace('    if valve_mode==2: vg[r]=fixed_gap[r,0,i]; vv[r]=fixed_gap[r,1,i]\n','')
for name in ['vg','vv','vq','Av','kv','mv','cv','perimeter','vtrace']:
    val=val.replace(name+'[r',name+'[j,r')
val=val.replace('quad=dt*loss/inert','vq_quad=dt*loss/inert').replace('4*quad*abs(zz)','4*vq_quad*abs(zz)')
val=val.replace('flow+=vq[j,r]','flow[j]+=vq[j,r]')
p=p.replace(line,'            if closure[j]==0:\n                '+call+'\n            else:\n                '+parcall+'\n            if valve_mode[j]:\n'+indent(val,'                ')+'            out[j,i]=qo[j];dp[j,i]=pressure')
p=p.replace('    return mom,xx,out,dp,power,trace,inlet','    return mom,xx,out,dp,power,trace,inlet,vtrace')
(D/'poly_kernel.py').write_text(p)
