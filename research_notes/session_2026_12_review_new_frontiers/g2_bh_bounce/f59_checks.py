"""Independent checks of F59: (1) K_max dependence on gate parameters; (2) Boltzmann reflectivity exponent."""
import importlib.util, sys, math, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, "/home/user/vmf/verification")
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
f55 = load("nvg_frontier55_airbag_bh_wh_tunneling_echoes_frb_audit", "/home/user/vmf/verification/nvg_frontier55_airbag_bh_wh_tunneling_echoes_frb_audit.py")
sys.modules["nvg_frontier55_airbag_bh_wh_tunneling_echoes_frb_audit"] = f55
f59 = load("f59", "/home/user/vmf/verification/nvg_frontier59_kerr_airbag_cauchy_stability_and_rw_echo_waveforms_audit.py")
ell = f55.ELL_NVG_KM
def K_of(fun, r, h=None):
    h = h or 1e-5*r
    fm, f0, fp = fun(r-h), fun(r), fun(r+h)
    df = (fp-fm)/(2*h); d2 = (fp-2*f0+fm)/h**2
    return d2**2 + 4*(df/r)**2 + 4*((1-f0)/r**2)**2
KdS = 24/ell**4
for Msun in (10., 62., 1e3):
    M = Msun*f55.M_SUN_KM
    rs = np.geomspace(0.05*ell, 3*M, 20000)
    hay = lambda r: 1 - 2*M*r*r/(r**3 + 2*M*ell**2)
    out = [f"M={Msun:g} pure Hayward Kmax/KdS={max(K_of(hay,r) for r in rs)/KdS:.3f}"]
    for frac in (0.01, 0.05, 0.2):
        for p in (2, 4, 8):
            def g(r, frac=frac, p=p):
                ratio = (48*M*M/r**6)/(frac*48/ell**4); rp = ratio**p; S = rp/(1+rp)
                return 1 - 2*M*r*r/(r**3 + 2*M*ell**2*S)
            out.append(f"frac={frac},p={p}: {max(K_of(g,r) for r in rs)/KdS:.2f}")
    print("; ".join(out))
# Boltzmann reflectivity: code uses exp(-4 omega M) = exp(-omega/(2 pi T_H)); Boltzmann |R|=exp(-omega/(2 T_H)) = exp(-4 pi omega M)
omR = 0.37367
print("R_wall code exp(-4wM) =", math.exp(-4*omR), " Boltzmann exp(-4 pi wM) =", math.exp(-4*math.pi*omR), " ratio", math.exp(-4*omR)/math.exp(-4*math.pi*omR))
orig_exp = np.exp
def patched_part_c():
    # temporarily replace exp(-4*om) by exp(-4*pi*om) inside the function via source edit in memory
    import inspect, textwrap
    src = inspect.getsource(f59._compute_part_c_rw_echoes).replace("np.exp(-4.0 * om_fft)", "np.exp(-4.0 * math.pi * om_fft)").replace("math.exp(-4.0 * om_R)", "math.exp(-4.0 * math.pi * om_R)")
    ns = dict(f59.__dict__); exec(textwrap.dedent(src), ns); return ns["_compute_part_c_rw_echoes"]()
orig = f59._compute_part_c_rw_echoes()
fixed = patched_part_c()
for a, b in zip(orig["echo_scenarios"], fixed["echo_scenarios"]):
    print(a["scenario"], "A1/A0 code %.4f -> Boltzmann-corrected %.4f ; ET SNR %.2f -> %.2f ; O5 SNR %.2f -> %.2f" % (a["first_echo_A1_over_A0"], b["first_echo_A1_over_A0"], a["ET_echo_SNR_est"], b["ET_echo_SNR_est"], a["LIGO_O5_echo_SNR_est"], b["LIGO_O5_echo_SNR_est"]))
