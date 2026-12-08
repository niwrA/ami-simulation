from pathlib import Path
s=Path(__file__).with_name('geometry_kernel.py').read_text().replace('def run_geometry(', 'def run_local(').replace('plate,path,edge_power):','plate,path,edge_power,model,outer):')
s=s.replace('inert=rho*path/A; resistance=', 'inert=rho*path/A if model==0 else rho/(width*.5)*(overlap/g+np.log1p(2*outer/g)/np.pi); resistance=')
s=s.replace('ie=rho*path/ae;re=', 'ie=rho*path/ae if model==0 else rho/(w*.5)*(ov/gg+np.log1p(2*outer/gg)/np.pi);re=')
Path(__file__).with_name('local_kernel.py').write_text(s)
