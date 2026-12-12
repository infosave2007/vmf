#!/usr/bin/env python3
"""Claim 3.7 (second half): where do (w0, wa) = (-0.7474, -0.9151) come from, and what does the
f109 'test' on DESI DR2 13x13 show?  Own chi2 code for the DESI part; the f19 objective is imported
read-only from the repo to re-run its fit from other starting points."""
import json, math, sys
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize
sys.dont_write_bytecode = True
sys.path.insert(0, "../../../verification")
import nvg_frontier19_desi_w0wa_s8_cuscuton as f19

out = {}
# ---------- A. f19: (w0, wa) is a free 4-parameter fit ----------
def obj(x):
    return f19._chi2_bao_cmb(float(x[0]), float(x[1]), float(x[2]), float(x[3]))["chi2_total"] + ((float(x[0]) - 0.315) / 0.012) ** 2
B = [(0.28, 0.34), (0.64, 0.72), (-1.10, -0.60), (-1.50, 0.20)]
fits = {}
for tag, x0 in {"repo_start(-0.76,-0.88)": [0.312, 0.678, -0.76, -0.88], "start_LCDM(-1,0)": [0.312, 0.678, -1.0, 0.0],
                "start(-0.9,-0.3)": [0.31, 0.68, -0.9, -0.3], "start(-0.65,-1.3)": [0.32, 0.66, -0.65, -1.3]}.items():
    r = minimize(obj, np.array(x0), bounds=B, method="L-BFGS-B")
    fits[tag] = {"Om": r.x[0], "h": r.x[1], "w0": r.x[2], "wa": r.x[3], "objective": float(r.fun)}
out["f19_refit_from_different_starts"] = fits
out["f19_objective_at_LCDM_bestfit_w0wa_fixed"] = float(minimize(lambda x: obj([x[0], x[1], -1.0, 0.0]), [0.312, 0.676], bounds=B[:2], method="L-BFGS-B").fun)
# profile: how flat is the f19 objective along (w0, wa)?
prof = {}
for w0, wa in ((-0.7474, -0.9151), (-0.752, -0.86), (-0.838, -0.62), (-0.667, -1.09), (-0.894, -0.146), (-0.9, -0.3), (-1.0, 0.0)):
    r = minimize(lambda x: obj([x[0], x[1], w0, wa]), [0.312, 0.676], bounds=B[:2], method="L-BFGS-B")
    prof[f"({w0},{wa})"] = float(r.fun)
out["f19_objective_profiled_over_Om_h"] = prof
out["f19_data"] = {"n_bao_points": len(f19.DESI_BAO_BENCHMARKS), "source": "hand-entered list in script lines 68-81, diagonal errors",
                   "first_rows": f19.DESI_BAO_BENCHMARKS[:3], "Om_prior_in_fit": "0.315 +- 0.012 (line 356)", "CMB": "R, l_A hand-entered (lines 83-86)"}

# ---------- B. own DESI DR2 13x13 chi2 ----------
z = np.load("../../../verification/data/planck2018_plik_lite_lensing_desi_dr2.npz", allow_pickle=False)
dz, dv, dq, cov = z["desi_z"], z["desi_val"], [str(q) for q in z["desi_qty"]], z["desi_cov"]
ic = np.linalg.inv(cov)
out["dr1_table_in_f19_vs_dr2_bundle"] = [
    {"z_f19": r["z_eff"], "kind": r["kind"], "f19_val": r["val"], "f19_err": r["err"]} for r in f19.DESI_BAO_BENCHMARKS]
out["dr2_bundle"] = [{"z": float(a), "qty": b, "val": float(c), "err": float(math.sqrt(cov[i, i]))} for i, (a, b, c) in enumerate(zip(dz, dq, dv))]

def chi2(om, hrd, w0, wa, h=0.68):
    omr = 4.15e-5 / h**2; ode = 1 - om - omr
    E = lambda x: math.sqrt(om * (1 + x)**3 + omr * (1 + x)**4 + ode * (1 + x)**(3 * (1 + w0 + wa)) * math.exp(-3 * wa * x / (1 + x)))
    pref = 299792.458 / (100 * hrd); pred = []
    cache = {}
    for zz, q in zip(dz, dq):
        zz = float(zz)
        if zz not in cache: cache[zz] = (pref * quad(lambda x: 1 / E(x), 0, zz, epsrel=1e-10)[0], pref / E(zz))
        dm, dh = cache[zz]
        pred.append({"DM_over_rs": dm, "DH_over_rs": dh, "DV_over_rs": (zz * dm * dm * dh)**(1 / 3)}[q])
    d = np.array(pred) - dv
    return float(d @ ic @ d)

def prof2(w0, wa):
    r = minimize(lambda x: chi2(x[0], x[1], w0, wa), [0.30, 100.0], bounds=[(0.15, 0.5), (85, 120)], method="L-BFGS-B")
    return {"chi2": float(r.fun), "Om": float(r.x[0]), "h_rd": float(r.x[1])}
t = {}
t["LCDM_2free"] = prof2(-1.0, 0.0)
t["F19_fitted_w0wa_2free"] = prof2(-0.747415, -0.915113)
t["F19_thawing_theta_ODE_w0wa_2free(-0.894,-0.146)"] = prof2(-0.894, -0.146)
t["DESI_published_like(-0.752,-0.86)_2free"] = prof2(-0.752, -0.86)
t["DESI_published_like(-0.838,-0.62)_2free"] = prof2(-0.838, -0.62)
t["DESI_published_like(-0.667,-1.09)_2free"] = prof2(-0.667, -1.09)
r = minimize(lambda x: chi2(x[0], x[1], x[2], x[3]), [0.305, 100.0, -0.75, -0.9], bounds=[(0.15, 0.5), (85, 120), (-1.5, -0.3), (-2.5, 1.0)], method="L-BFGS-B")
t["free_CPL_4free_repo_bounds"] = {"chi2": float(r.fun), "Om": float(r.x[0]), "h_rd": float(r.x[1]), "w0": float(r.x[2]), "wa": float(r.x[3])}
r = minimize(lambda x: chi2(x[0], x[1], x[2], x[3]), [0.305, 100.0, -0.75, -0.9], bounds=[(0.15, 0.6), (85, 120), (-2.0, 0.5), (-5.0, 2.0)], method="L-BFGS-B")
t["free_CPL_4free_wide_bounds"] = {"chi2": float(r.fun), "Om": float(r.x[0]), "h_rd": float(r.x[1]), "w0": float(r.x[2]), "wa": float(r.x[3])}
# model-consistent evaluations: NVG c6=2pi CMB point (Om=0.302236), h*rd from CAMB (100.579, see c31_c37 json) or f109 hand value (100.647)
for tag, hrd in (("hrd_CAMB_100.579", 100.5793), ("hrd_f109_hand_100.647", 0.721483 * 139.50)):
    t[f"NVG_point_LCDM_w_fixed_all_{tag}"] = chi2(0.302236, hrd, -1.0, 0.0, h=0.721483)
    t[f"NVG_point_F19_w0wa_fixed_all_{tag}"] = chi2(0.302236, hrd, -0.747415, -0.915113, h=0.721483)
r = minimize(lambda x: chi2(0.302236, x[0], -0.747415, -0.915113, h=0.721483), [98.0], bounds=[(85, 120)], method="L-BFGS-B")
t["NVG_point_F19_w0wa_fixed_Om_profiled_hrd"] = {"chi2": float(r.fun), "h_rd": float(r.x[0])}
t["Planck_LCDM_fixed_all_hrd_CAMB_100.480"] = chi2(0.3043915, 100.48008, -1.0, 0.0, h=0.6817371)
t["Planck_LCDM_fixed_all_f109_hand(Om=0.3037,rd=147.09)"] = chi2(0.3037, 0.6817371 * 147.09, -1.0, 0.0, h=0.6817371)
out["desi_dr2_13x13_own_chi2"] = t
json.dump(out, open("c37_w0wa_own.json", "w"), indent=1, default=float)
for k, v in fits.items(): print("f19 refit", k, {a: round(float(b), 4) for a, b in v.items()})
print("f19 LCDM objective", round(out["f19_objective_at_LCDM_bestfit_w0wa_fixed"], 3)); print("f19 profile", {k: round(v, 3) for k, v in prof.items()})
for k, v in t.items(): print(k, ({a: round(b, 3) for a, b in v.items()} if isinstance(v, dict) else round(v, 3)))
