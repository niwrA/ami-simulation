"""Replay the original v19b dry-mode construction (not an independent FE check)."""
import ast
import hashlib
import json
from pathlib import Path
import numpy as np
import scipy
from scipy.linalg import eigh
from scipy.optimize import brentq
ROOT = Path(__file__).resolve().parent.parent


def verified(path, sha):
    blob = path.read_bytes()
    if hashlib.sha1(f'blob {len(blob)}\0'.encode() + blob).hexdigest() != sha:
        raise ValueError(f'archive changed: {path}')
    return blob.decode('utf-8')


source = verified(ROOT / 'bandoneon_v19b.py', '23b582708810a5a6e6e8043945cfd1b0ca34aa7e')
D = json.loads(verified(ROOT / 'v134/d2_parameters.json', 'fba3040b189cecf583bc8654361a4bbc56b494fb'))
# Avoid importing the old Numba/audio driver: execute only the archived,
# hash-pinned structural functions, with their original material constants.
functions = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
             and n.name in {'thickness', 'beam', 'geometry'}]
if len(functions) != 3:
    raise ValueError('missing structural functions')
ns = dict(np=np, eigh=eigh, brentq=brentq, E=200e9, STEEL=7800.)
exec(compile(ast.Module(body=functions, type_ignores=[]), '<archived-v19b-geometry>', 'exec'), ns)
nominal = 440 * 2 ** ((D['midi']-69)/12)
L,W,H,P,M,tip = ns['geometry'](nominal, 'profile')
structural = np.array([ns['beam'](l,w,target=nominal*(r+1),weighted=tip[r]>0)[0]
                       for r,(l,w) in enumerate(zip(L,W))])
check = dict(length=float(np.max(abs(L-D['length']))), width=float(np.max(abs(W-D['width']))),
             thickness=float(np.max(abs(H-D['thickness']))),
             firstModeShape=float(np.max(abs(P-np.array(D['shape_modes'])[:,0]))),
             firstModalMassKg=float(np.max(abs(M-np.array(D['mass'])[:,0]))))
assert all(v < 1e-10 for v in check.values()), check
retuned = np.array(D['frequencies'])[:,0]
print(json.dumps(dict(numpy=np.__version__,scipy=scipy.__version__,tipMassMg=(tip*1e6).tolist(),
                      modalMassMg=(M*1e6).tolist(),dryFrequencyHz=structural.tolist(),
                      storedEffectiveFrequencyHz=retuned.tolist(),
                      retuneCents=(1200*np.log2(retuned/structural)).tolist(),maxAbsDifferences=check),indent=2))
