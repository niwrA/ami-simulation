"""Generate stateful block kernel from unmodified v122 solver snapshot."""
from pathlib import Path
here=Path(__file__).parent
s=(here/'poly_kernel.py').read_text()
def replace(old,new):
 global s
 assert s.count(old)==1,old
 s=s.replace(old,new)
replace('def run_poly(', 'def run_block(')
replace('valve_Q,perimeter_factor):','valve_Q,perimeter_factor,state=None):')
replace('    for i in range(nt):\n        old_pb=pb;', '''    if state is not None:
        q,qex,x,v,pu,pd,qi,qo,flow,started,pb,qslow,vg,vv,vq=state
    for i in range(nt):
        old_pb=pb;''')
replace('    return mom,xx,out,dp,power,trace,inlet,vtrace','    return (mom,xx,out,dp,power,trace,inlet,vtrace),(q,qex,x,v,pu,pd,qi,qo,flow,started,pb,qslow,vg,vv,vq)')
(here/'stateful_kernel.py').write_text(s)
