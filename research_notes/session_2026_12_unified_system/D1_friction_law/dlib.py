"""Common definitions of block D1. Natural units; y^2=8 pi alpha (Dirac), 16 pi alpha (Majorana, both N terms with 1/2)."""
import os, sys, json, math
sys.dont_write_bytecode = True; os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); PI = math.pi
MP, EB = 2.435e18, 2.2e16; UNIT = EB**2/MP; UPL = (EB/MP)**2         # one code mass in GeV and in M_Pl
MGEV = lambda m: m*UNIT
MPLU = lambda m: m*UPL
GBBN = 4.77e-23                                                     # GeV, Gamma=3H at 5.96 MeV (checked in verify_C3)
beta = lambda m, M: math.sqrt(max(1-4*M*M/m/m, 0.))
yuk = lambda al, maj=False: math.sqrt((16 if maj else 8)*PI*al)
def bloch_step(s, B, dt):
    """exact rotation of ds/dt=2 B x s for constant B; arrays (3,n)"""
    b = np.sqrt((B*B).sum(0)); n = B/b; c, z = np.cos(2*b*dt), np.sin(2*b*dt); d = (n*s).sum(0)
    x = np.array([n[1]*s[2]-n[2]*s[1], n[2]*s[0]-n[0]*s[2], n[0]*s[1]-n[1]*s[0]]); return s*c+x*z+n*d*(1-c)
def slim(x): return {str(k): slim(v) for k, v in x.items()} if isinstance(x, dict) else [slim(v) for v in x] if isinstance(x, (list, tuple, np.ndarray)) else x if isinstance(x, (bool, str, int)) or x is None else float("%.6g" % x)
def save(name, d): json.dump(slim(d), open(os.path.join(HERE, name), "w"), indent=0)
