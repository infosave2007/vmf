"""A2: patched CLASS (own build) rerun at the recorded comparison point, fed with my OWN background table; no author Python code."""
import sys, os, json, math
S = os.environ["SCRATCH"] + "/work_verify_audit"; sys.path.insert(0, S + "/classy_own")
import numpy as np
from scipy.interpolate import CubicSpline
from classy import Class
from v2_newton import Late, shape
c = json.load(open("/home/user/infosave2007/cuscuton-cycles/verification/data/v9_class_posteriors.json"))["class_check"]; p = c["parameters"]
OH = 4.183e-5; L = Late(p["omega_m"], p["h"], p["c_de"], p["x_s_over_x0"], 1.0, OH)
N = np.linspace(-7, 0, 2001); B = [L.at(n, L.sol(n), L.lv) for n in N]; q = lambda k: np.array([b[k] for b in B])
rho = q("rhode"); Ptot = q("P"); Hd, H = q("Hd"), q("H")
# p_de = -2Hdot-3H^2-p_r ; dp/dlna by spline; (rho+p)_c=-2Hdot-P_m
pr = -2 * Hd - 3 * H**2 - q("rr") / 3; dp = CubicSpline(N, pr)(N, 1); T = np.column_stack([rho / rho[-1], pr / rho[-1], dp / rho[-1], q("v"), q("V1"), q("V2"), (-2 * Hd - Ptot) / 3])
name = S + "/own_table.dat"
with open(name, "w") as f: f.write("2001 -7.0\n"); np.savetxt(f, T, fmt="%.12e")
b = p["omega_m"] * p["h"]**2; r = {}
k0 = p["h"] / 2997.92458
for u in (0.0, 4 * 1.2247448):
    os.environ["V_U_INI"] = repr(u); m = Class()
    m.set({"h": p["h"], "omega_b": .0224, "omega_cdm": b - .0224 - .06 / 93.14, "N_ur": 2.0308, "N_ncdm": 1, "m_ncdm": .06, "T_ncdm": .71611, "output": "mPk,tCl", "z_max_pk": 3.1, "P_k_max_1/Mpc": 1., "l_max_scalars": 50,
           "Omega_Lambda": 0, "fluid_equation_of_state": "cuscuton", "cuscuton_file": name, "use_ppf": "no", "A_s": 2.1e-9, "n_s": .967, "tau_reio": .058})
    m.compute(); g = [math.sqrt(m.pk_lin(k * k0, 0.) / m.pk_lin(k * k0, 3.)) for k in (1, 3, 10, 30)]; cl = m.raw_cl(12)["tt"]
    r["modulated" if u else "adiabatic"] = {"growth": g, "D_l_2_10": [float(l * (l + 1) / 2 / math.pi * cl[l] * 2.7255e6**2) for l in range(2, 11)]}
r["recorded_growth"] = [x["growth"] for x in c["rows"]]; r["omega_m_note"] = "omega_b, tau chosen here, not recorded in class_check"
json.dump(r, open("v2_class.json", "w"), indent=1); print(json.dumps(r, indent=1))
