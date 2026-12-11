from pathlib import Path
p=Path(__file__).parent
s=(p/'geometry_kernel.py').read_text()
s=s.replace('    rho=1.2;', '    assert not split\n    rho=1.2;',1)
s=s.replace('    for i in range(len(p)):', '    vector=np.zeros((3,2,len(p))) # three orientation scales; normal and transverse separately below\n    transverse=vector.copy()\n    for i in range(len(p)):')
s=s.replace('                    momentum+=rho*q[r,j,side]*abs(jet);fr+=q[r,j,side]', '''                    scalar=rho*q[r,j,side]*abs(jet)
                    momentum+=scalar;fr+=q[r,j,side]
                    # Hypothetical jet turns toward the lateral gap as plate overlap disappears.
                    # Unit projection, opposite lateral directions on the two sides.
                    for kdir in range(3):
                        ratio=sep/((.5+ .75*kdir)*(gbase+overlap))
                        norm=1/np.sqrt(1+ratio*ratio)
                        vector[kdir,r,i]+=scalar*norm
                        transverse[kdir,r,i]+=sign*scalar*ratio*norm''')
s=s.replace('return mom,xx,out,dp,power,traces','return mom,xx,out,dp,power,traces,vector,transverse')
(p/'direction_kernel.py').write_text(s)
