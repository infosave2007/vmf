"""Own units and helpers. Nothing is imported from C3_microphysics."""
import os, sys, math, json
sys.dont_write_bytecode = True; os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
import numpy as np
MP, EB = 2.435e18, 2.2e16; UNIT = EB**2/MP; HB = (EB/MP)**4; R0C = 1.9742296*HB; HS = 6.582119569e-25
CH0 = .5*MP
# g_*(T) for energy and entropy, read off the usual Standard Model curve, from memory, 10 percent
_T = np.log([1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, .1, .15, .2, .4, 1., 3., 10., 30., 60., 100., 200., 1e30])
_E = [3.36, 3.38, 6.5, 10.6, 10.73, 10.76, 12., 17.4, 26., 42., 60., 73., 81., 86., 89., 96., 101., 106., 106.75]
_S = [3.91, 3.93, 6.8, 10.6, 10.73, 10.76, 12., 17.3, 24., 39., 59., 73., 81., 86., 89., 96., 101., 106., 106.75]
ge = lambda T: float(np.interp(math.log(T), _T, _E)); gs = lambda T: float(np.interp(math.log(T), _T, _S))
Hrad = lambda T: math.sqrt(math.pi**2*ge(T)/90)*T*T/MP
def T_at(G):
    lo, hi = math.log(1e-6), math.log(1e18)
    for _ in range(200):
        c = (lo+hi)/2
        if Hrad(math.exp(c)) < G: lo = c
        else: hi = c
    return math.exp(lo)
def save(n, d): json.dump(d, open(os.path.join(HERE, n), "w"), indent=1, default=float)
