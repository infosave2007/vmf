"""A2. Patched CLASS against an own synchronous-gauge integrator, k=3 k0 and 10 k0 (and 1, 30).

Own solver: CDM+baryons as dust, radiation as a perfect fluid, scalar, cuscuton closure; clock ln a from -14.
Two algebraic forms of the closure are compared: with D=k^2/a^2-3Hdot (patch) and the regular one
  pi = -(S/2)/(k^2/a^2 + 3/2 (rho+p)_matter), S = hdot computed without the cuscuton density.
"""
import json, math, os, sys
from pathlib import Path
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
sys.dont_write_bytecode = True
CC = Path("/home/user/infosave2007/cuscuton-cycles/verification"); W = Path(os.environ["AUDIT_SCRATCH"]) / "work_audit"   # folder with data/ and work_audit/
sys.path[:0] = [str(CC), str(CC / "likelihood")]
from bg import Model
P = {"omega_m": 0.3409, "h": 0.6465, "c_de": 1.69555, "x_s_over_x0": 2.28207}
out = {}
# --- symbolic: removable zero of D
K, Hd, Pc, Pm, S, H = sp.symbols("K Hdot P_c P_m S H")
D = K - 3 * Hd
hdot = S / (1 - sp.Rational(3, 2) * Pc / D)          # patch: 4.5 (P_c/3)/D with aH=a'/a
pi = sp.simplify((-hdot / 2 / D).subs(Hd, -(Pc + Pm) / 2))
out["closure"] = {"pi_over_minus_S_half": str(sp.simplify(pi / (-S / 2))), "expected": "1/(K+3 P_m/2)",
                  "residual": str(sp.simplify(pi + S / 2 / (K + sp.Rational(3, 2) * Pm))),
                  "meaning": "the zero of k^2/a^2-3Hdot is removable: after the 00 equation the denominator contains only matter with rho+p>0, as in V5"}
# 00 equation: 2K eta_ - 2H hdot... : hdot H = K eta + (drho)/2 in CLASS sign; drho_c=-3H P_c pi
drc = -3 * H * Pc * (-hdot / 2 / D)
out["closure"]["00_residual"] = str(sp.simplify(H * hdot - (H * S + drc)))
# --- own background: units H0=1, densities in 3H0^2
OM, h, s, d0 = P["omega_m"], P["h"], P["x_s_over_x0"], 1.0
OR = 4.18e-5 / h**2
mo = Model(1.0, V_DE=1.0, c_de=P["c_de"], V_ek=0.0)
def x_of(src, fp):
    c = 1 - fp * fp / 6; x = src / (1 + 2 * d0)
    for _ in range(200):
        dx = (c * x - 2 * d0 * s * math.expm1(-min(x / s, 700)) - src) / (c + 2 * d0 * math.exp(-min(x / s, 700)))
        x -= dx
        if abs(dx) < 1e-15 * x: break
    return x
def bgd(N, phi, fp, A):
    rm, rr = OM * math.exp(-3 * N), OR * math.exp(-4 * N)
    V, V1, V2 = (A * q for q in mo.V(phi))
    x = x_of(rm + rr + V, fp)
    scr = 2 * d0 * math.exp(-min(x / s, 700))
    Pm = 3 * rm + 4 * rr + fp * fp * x                 # rho+p of matter in units H0^2 (8 pi G=1): 3*(..)
    e = -0.5 * Pm / (x * (1 + scr))                    # Hdot/H^2
    return x, rm, rr, V, V1, V2, e, Pm, scr
def shoot(A):
    f = lambda N, y: (lambda b: [y[1], -(3 + b[6]) * y[1] - 3 * b[4] / b[0]])(bgd(N, *y, A))
    r = solve_ivp(f, (-7, 0), [23.64604833, 0], method="DOP853", rtol=1e-11, atol=1e-14, dense_output=True)
    return bgd(0, *r.y[:, -1], A)[0] - 1, r
from scipy.optimize import brentq
V0 = mo.V(23.64604833)[0]
c0 = (1 - OM + 2 * d0 * s) / V0
lo, hi = c0 * math.exp(-2.5), c0 * math.exp(1.2)
print("bracket", shoot(lo)[0], shoot(hi)[0])
A = math.exp(brentq(lambda q: shoot(math.exp(q))[0], math.log(lo), math.log(hi), xtol=1e-13))
sol = shoot(A)[1]
import mcmc_v9 as mc
N_t, x_t, col = mc.late_table(OM, h, P["c_de"], s, d0, 2001)
mine = []
for n in N_t:
    p_, f_ = sol.sol(n); b = bgd(n, p_, f_, A)
    r = b[0] - b[1] - b[2]
    pr = -r - (b[0] * b[6] * 2 + 3 * b[1] + 4 * b[2]) / 3
    mine.append([r, pr, 0, f_ * math.sqrt(b[0]), 3 * b[4], 3 * b[5], b[8] * 2 * b[0] * b[6] / 3])
mine = np.array(mine); r0 = mine[-1, 0]
mine[:, :2] /= r0
mine[:, 2] = CubicSpline(N_t, mine[:, 1])(N_t, 1)
names = ["rho", "p", "dp_dlna", "phidot", "V_phi", "V_phiphi", "P_cuscuton"]
out["table"] = {"V_amplitude": A, "max_abs_difference_over_max": {n: float(np.abs(mine[:, i] - col[:, i]).max() / np.abs(mine[:, i]).max()) for i, n in enumerate(names)}}
drho = CubicSpline(N_t, col[:, 0])(N_t, 1) + 3 * (col[:, 0] + col[:, 1])
out["table"]["continuity_residual_max"] = float(np.abs(drho[5:-5]).max())
out["table"]["sum_rule_residual"] = float(np.abs((col[:, 0] + col[:, 1]) * r0 - (col[:, 3]**2 / 3 + col[:, 6])).max())
print(out, flush=True)
# --- own perturbations, synchronous gauge, CDM frame. y: eta, dm, dr, tr(theta/k), u, w=du/dN
def growth(kk, regular):
    def f(N, y):
        eta, dm, dr, tr, u, w = y
        ph, fp = sol.sol(N) if N > -7 else (23.64604833, 0.0)
        x, rm, rr, V, V1, V2, e, Pm, scr = bgd(N, ph, fp, A)
        H = math.sqrt(x); K = (kk * math.exp(-N))**2      # H0 units
        pi_f = w * H                                       # du/dt
        v = fp * H
        rhs = 3 * rm * dm + 3 * rr * dr + v * pi_f + 3 * V1 * u      # delta rho (8piG=1, H0=1)
        S = (K * eta + rhs / 2) / (H / 2) / 1.0            # hdot without cuscuton: K eta - H hdot/2 = -drho/2
        Pc = scr * 2 * x * e                               # (rho+p)_c
        Pmat = 3 * rm + 4 * rr + v * v
        if regular:
            pi_c = -S / 2 / (K + 1.5 * Pmat); hd = S + (-3 * H * Pc * pi_c) / H
        else:
            D_ = K - 3 * x * e; hd = S / (1 - 1.5 * Pc / D_); pi_c = -hd / 2 / D_
        q = v * u + 3 * rr * 4 / 3 * tr / math.sqrt(K) + Pc * pi_c      # sum (rho+p)theta/k^2 * a -> momentum potential
        etad = q / 2
        kH = math.sqrt(K) / H
        return [etad / H, -hd / 2 / H, -4 / 3 * (kH * tr + hd / 2 / H), kH * dr / 4, w,
                -(3 + e) * w - (K + 3 * V2) / x * u - hd / (2 * H) * fp]
    N0 = -14.0 if kk < 5 else -16.0
    x0 = (kk * math.exp(-N0))**2 / (OR * math.exp(-4 * N0) + OM * math.exp(-3 * N0))   # (k/aH)^2
    d = -x0 / 3 * 1.0
    y0 = [1.0, 0.75 * d, d, 0.0, 0.0, 0.0]
    r = solve_ivp(f, (N0, 0), y0, method="DOP853", rtol=1e-9, atol=1e-12, dense_output=True, max_step=0.05)
    res = {}
    for z in (3.0, 0.0):
        N = -math.log1p(z); y = r.sol(N); ph, fp = sol.sol(N); x, rm, rr, V, V1, V2, e, Pm, scr = bgd(N, ph, fp, A)
        dy = f(N, y); H = math.sqrt(x); K = (kk * math.exp(-N))**2
        hd = -2 * dy[1] * H; al = (hd + 6 * dy[0] * H) / (2 * K)       # alpha/a in time units
        res[z] = (y[1], y[0] - H * al)
    return res[0.0][0] / res[3.0][0], res[0.0][1] / res[3.0][1]
rec = {r["k_over_k0"]: r for r in json.loads((CC / "data/v9_class_posteriors.json").read_text())["class_check"]["rows"]}
from classy import Class
tab = W / "check_audit.dat"; mc.write_table(tab, mc.late_table(OM, h, P["c_de"], s, d0, 4001)[2])
def cl(**kw):
    c = Class(); c.set({"h": h, "omega_b": 0.0224, "omega_cdm": OM * h * h - 0.0224, "N_ur": 3.044, "n_s": 0.966, "A_s": 2.1e-9, "tau_reio": 0.055, "output": "tCl,pCl,lCl,mPk,mTk",
        "lensing": "yes", "z_max_pk": 3.5, "P_k_max_h/Mpc": 1.0, "Omega_Lambda": 0, "fluid_equation_of_state": "cuscuton", "cuscuton_file": str(tab), "use_ppf": "no", **kw}); c.compute(); return c
c = cl(); k0 = h / 2997.92458; tr = [c.get_transfer(z) for z in (3.0, 0.0)]
rows = []
for kk in (1.0, 3.0, 10.0, 30.0):
    a, b = growth(kk, False), growth(kk, True)
    rows.append({"k_over_k0": kk, "own_growth": a[0], "own_growth_regular_form": b[0], "own_potential": a[1],
                 "CLASS_rerun_growth": math.sqrt(c.pk_lin(kk * k0, 0) / c.pk_lin(kk * k0, 3)), "CLASS_rerun_potential": float(np.divide(*[np.interp(kk * k0 / h, q["k (h/Mpc)"], q["phi"]) for q in tr[::-1]])),
                 "recorded_growth": rec[kk]["growth"], "recorded_potential": rec[kk]["potential_ratio"]})
    r = rows[-1]; r["own_over_recorded_growth_minus_1"] = r["own_growth"] / r["recorded_growth"] - 1; r["own_over_recorded_potential_minus_1"] = r["own_potential"] / r["recorded_potential"] - 1
    print(r, flush=True)
out["rows"] = rows
cl_tt = c.lensed_cl(30)["tt"]; T = 2.7255e6
out["low_l_rerun"] = [float(cl_tt[l] * l * (l + 1) / 2 / math.pi * T * T) for l in range(2, 11)]
# Hdot<0 over the fitted range and size of the cuscuton density before recombination
out["fraction_of_rho_plus_p_at_recombination"] = float(abs(col[0, 6]) / (OM * math.exp(21) + OR * math.exp(28)))
json.dump(out, open("a2_class.json", "w"), indent=1)
