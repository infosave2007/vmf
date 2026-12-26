"""A5. Tensions not in the fit, negative inferred density over the posterior samples, growth against constant G, trial factor."""
import json, math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.stats import norm
import a5_like as A
m = A.m
main = json.load(open("a5_like_main.json")); L = {r["data"]: r for r in main if r["model"] == "lcdm"}
out = {"external_values": {"H0_SH0ES_2112.04510": [73.04, 1.04], "S8_KiDS_Legacy_2503.19441": [0.815, 0.0185], "S8_DES_Y3_2105.13549": [0.776, 0.017], "remark": "S8 surveys assume LCDM growth; symmetric errors used"}}
rows = []
for r, q in zip(main, A.rec):
    sh = 100 * q["posterior"]["h"]["sd"]; h0 = 100 * q["posterior"]["h"]["mean"]
    S8 = r["S8"]; e8 = 0.010
    t = {"data": r["data"], "delta0": r["delta0"], "H0_mean_sd": [h0, sh], "H0_tension_sigma": (73.04 - h0) / math.hypot(1.04, sh), "S8": S8,
         "S8_minus_KiDS_sigma": (S8 - 0.815) / math.hypot(0.0185, e8), "S8_minus_DESY3_sigma": (S8 - 0.776) / math.hypot(0.017, e8), "age_Gyr": r["age_Gyr"]}
    if r["model"] != "lcdm":
        b = L[r["data"]]
        t["delta_chi2"] = r["chi2"] - b["chi2"]
        d = {k: v - b["parts"][k] for k, v in r["parts"].items()}
        t["CMB_and_priors"] = d["plik"] + d["low_TT"] + d["lensing"] + d["priors"]; t["DESI"] = d["desi_dr2"]
        t["SN"] = sum(v for k, v in d.items() if k in m.SN_SETS)
        t["delta_chi2_with_H0_added"] = t["delta_chi2"] + ((73.04 - 100 * r["h"])**2 - (73.04 - 100 * b["h"])**2) / 1.04**2
        s = np.array(q["samples"])[::5]
        neg = []
        for om, h, c, xs in s:
            try:
                late = m.v8.late_universe(om, h, c, max(xs, 1e-3), r["delta0"]); neg.append(late["rho_de"].min() < 0)
            except Exception: pass
        t["posterior_fraction_with_negative_inferred_density"] = float(np.mean(neg)); t["samples_used"] = len(neg)
        # growth: Newtonian with constant G on the same background, z=3 to 0, and f sigma8 at z=0.5
    def growth(om, h, c=None, xs=None, d0=1.0):
        if c is None:
            N = np.linspace(-7, 0, 2001); x = om * np.exp(-3 * N) + 4.18e-5 / h**2 * np.exp(-4 * N); x += 1 - x[-1]
        else: N, x, _ = m.late_table(om, h, c, xs, d0)
        lx = CubicSpline(N, np.log(x))
        g = solve_ivp(lambda n, y: [y[1], -(2 + lx(n, 1) / 2) * y[1] + 1.5 * om * math.exp(-3 * n - lx(n)) * y[0]], (-7, 0), [1, 1], rtol=1e-9, atol=1e-10, dense_output=True)
        n5 = -math.log(1.5); a, b_ = g.sol(n5), g.sol(0.0)
        return a[1] / b_[0], b_[0] / g.sol(-math.log(4))[0]
    p = q["best"]; gg = growth(p["Omega_m"], p["h"], *( (p["c_de"], p["x_s_over_x0"], r["delta0"]) if r["model"] != "lcdm" else ()))
    t["f_sigma8_z0.5"] = float(gg[0] * r["sigma8"])
    rows.append(t); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in t.items()}, flush=True)
out["rows"] = rows
# small-scale growth against constant G for the A2 point
N, x, _ = m.late_table(0.3409, 0.6465, 1.69555, 2.28207, 1.0)
lx = CubicSpline(N, np.log(x))
g = solve_ivp(lambda n, y: [y[1], -(2 + lx(n, 1) / 2) * y[1] + 1.5 * 0.3409 * math.exp(-3 * n - lx(n)) * y[0]], (-7, 0), [1, 1], rtol=1e-10, atol=1e-12, dense_output=True)
a2 = json.load(open("a2_class.json"))["rows"][-1]
G0 = float(g.sol(0)[0] / g.sol(-math.log(4))[0])
Gx = {}
for f in (0.5, 0.9, 1.1):
    q = solve_ivp(lambda n, y: [y[1], -(2 + lx(n, 1) / 2) * y[1] + 1.5 * (f if n > -1.2 else 1) * 0.3409 * math.exp(-3 * n - lx(n)) * y[0]], (-7, 0), [1, 1], rtol=1e-9, atol=1e-11, dense_output=True, max_step=0.02)
    Gx[str(f)] = float(q.sol(0)[0] / q.sol(-math.log(4))[0])
out["small_scale_growth_z3_0"] = {"constant_G_on_same_background": G0, "own_linear_system_k30": a2["own_growth"], "ratio": a2["own_growth"] / G0,
    "control_growth_if_G_were_multiplied_after_z=2.3": Gx, "background_response_today": 1 / (1 + 2 * math.exp(-1 / 2.28207)),
    "why": "source of the constraint: pi=-(S/2)/(K+3P_m/2), so drho_c/drho_m = -3 f (P_c/rho_m) H^2/K falls as (aH/k)^2; the local gravity of a minimally coupled body is GR with stress of order rho_crit"}
sig = json.load(open(A.CC / "data/v9_significance.json"))["significance"]; tr = []
for s in sig:
    q = s["max_over_delta0"]; pp = q["p_toys"]
    tr.append({"data": s["data"], "sigma_max_over_delta0": q["sigma_toys"], "after_10_trials": float(norm.isf(min(1, 10 * pp) / 2)), "after_5_trials": float(norm.isf(min(1, 5 * pp) / 2)), "delta0=1": s["delta0=1"]["sigma_toys"]})
out["trial_factor"] = {"rows": tr, "note": "10 = five supernova choices times two model regions (weak or strong screening); an upper estimate, the choices are correlated"}
json.dump(out, open("a5_extra.json", "w"), indent=1); print(json.dumps(out["small_scale_growth_z3_0"], indent=1), json.dumps(tr, indent=1))
