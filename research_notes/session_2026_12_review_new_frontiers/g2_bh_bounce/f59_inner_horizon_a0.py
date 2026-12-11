"""Check F59 a=0 inner (Cauchy) horizon search: does the airbag/Hayward metric have r_- for 62 Msun..M87*?"""
import sys, math, numpy as np, importlib.util
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("f55", "/home/user/vmf/verification/nvg_frontier55_airbag_bh_wh_tunneling_echoes_frb_audit.py")
f55 = importlib.util.module_from_spec(spec); spec.loader.exec_module(f55)
ell = f55.ELL_NVG_KM
from scipy.optimize import brentq
for Ms in (10., 62., 4.3e6, 6.5e9):
    M = Ms*f55.M_SUN_KM
    f = lambda r: f55._airbag_metric_f(M, r)
    rg = np.geomspace(0.05*ell, 0.95*2*M, 4000)
    v = [f(r) for r in rg]
    roots = [brentq(f, rg[i], rg[i+1]) for i in range(len(rg)-1) if v[i]*v[i+1] < 0]
    lo_code = 0.3*(2*M*ell**2)**(1/3)
    rm = min(roots) if roots else None
    if rm:
        h = 1e-6*rm; kap_m = abs((f(rm+h)-f(rm-h))/(2*h))/2; rp = max(roots + [2*M]); 
    print(f"M={Ms:g} Msun: f=0 roots (km) = {[round(x,4) for x in roots]}, code search starts at {lo_code:.3f} km -> misses r_- : {rm is not None and rm < lo_code}; kappa_-*M = {kap_m*M:.3g}")
