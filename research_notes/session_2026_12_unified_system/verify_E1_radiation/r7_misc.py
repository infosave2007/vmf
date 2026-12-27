"""Response dN/dln c_r of modulated reheating in the radiation era and at today's density (matter coupling ~ c^(3/4)), own solver;
damping of phi waves by the linearised source; checks of numbers quoted by the block against its files."""
import json, math
import numpy as np
from scipy.integrate import solve_ivp
from r2_region import Model, RDE, ODE, ZEQ, HERE
from r5_strong import shape, invert
A = json.load(open(HERE / "r1_quanta.json"))
M = Model(C={"phi": A["phi_pair_180"]["charge"], "chi": A["chi_600"]["charge"], "grav": A["grav_900"]["charge"]})
out = {}
V = json.load(open(HERE / "r3_cycle.json"))
for E, c in ((1.6e16, 1e-7), (2.2e16, 3e-8)):
    o = next(x for x in V if x["E"] == E)
    U = RDE / E**4 / ODE
    r0 = (1 - ODE) / (2 + ZEQ); m0 = r0 * (1 + ZEQ)
    AV = o["V_DE_over_rho_c"] / U
    qf = o["q"] / (1 + o["q"])
    res = {}
    for e in (-0.05, 0.05):
        ph = M.early(c * math.exp(e), 0.0)[0] - M.early(c, 0.0)[0] + o["phi_frozen"]
        r, m = r0 * ((1 - qf) * math.exp(e) + qf), m0 * math.exp(0.75 * e)
        rho = lambda N, y: y[1]**2 / 2 + AV * shape(y[0], 1.3)[0] + r * math.exp(-4 * N) + m * math.exp(-3 * N)
        def f(N, y):
            H = math.sqrt(invert(rho(N, y), 1e-3, 1.0) / 3)
            return [y[1] / H, -3 * y[1] - AV * shape(y[0], 1.3)[1] / H]
        ev = lambda N, y: math.log(rho(N, y))
        ev.terminal = True
        N = solve_ivp(f, (-14, 3), [ph, 0.0], rtol=1e-11, atol=1e-14, events=ev).t[-1]
        res[e] = N
    dph = (M.early(c * math.exp(0.05), 0.0)[0] - M.early(c * math.exp(-0.05), 0.0)[0]) / 0.1
    out[f"{E:.3g}_{c:.3g}"] = {"dN_dlnc_today": (res[0.05] - res[-0.05]) / 0.1, "dphi_frozen_dlnc": dph, "expected_-sqrt6/2": -math.sqrt(6) / 2}
# damping: integral of 3 c S v^2 dt from the bounce, pure phi
w = M.w
t = w.t[w.t > w.tb]
q = np.array([w.at(x) for x in t])
S = np.clip(q[:, 2], 0, None)**4 / (np.clip(q[:, 2], 0, None)**4 + 1e-8)
g = 3 * S * q[:, 1]
out["damping_over_c"] = float(np.sum((g[1:] + g[:-1]) / 2 * np.diff(t)))
out["damping_at_3e-8"] = 3e-8 * out["damping_over_c"]
B = HERE.parent / "E1_radiation"
c1 = json.load(open(B / "c1_fits.json"))["rows"]
out["block_c1"] = {"max_change_of_delta_chi2": max(abs(r["delta_chi2_vs_lcdm_new"] - r["delta_chi2_vs_lcdm_old"]) for r in c1), "rise_with_all_nine_held": [r["chi2_new_phi_old_parameters"] - r["chi2_recorded"] for r in c1],
                   "c_de_rise_percent": [100 * (r["c_de"][1] / r["c_de"][0] - 1) for r in c1], "x_s_change_percent": [100 * (r["x_s_over_x0"][1] / r["x_s_over_x0"][0] - 1) for r in c1]}
a5 = json.load(open(B / "a5_claims.json"))[0]
out["phi_today_block_vs_own"] = [a5["phi_today"], next(x for x in V if x["E"] == 1.6e16)["phi_today"]]
print(json.dumps(out, indent=1))
(HERE / "r7_misc.json").write_text(json.dumps(out, indent=1, default=float))
