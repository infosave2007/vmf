#!/usr/bin/env python3
"""Claims 3.1 / 3.7: is CAMB really called, do the likelihood reference checks pass,
and are f109's hand-entered sound horizons consistent with CAMB for the same parameter points?
Uses repo likelihood classes read-only (no repo file is written)."""
import json, math, sys, time
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, "../../../verification")
import camb
import nvg_frontier27c_plik_lite_lensing_desi_dr2_mcmc_audit as f27c
import nvg_frontier27d_act_dr6_pantheon_ricci_trigger_audit as f27d
import nvg_frontier27e_dim6_scale_and_s8_triprobe_audit as f27e

out = {"camb_version": camb.__version__}
t0 = time.time()
like = f27c.OfficialCosmoLikelihood()
out["plik_bit_exact"] = like.verify_plik_bit_exact()
ul = f27d.UltraLeagueLikelihood()
ref = ul.verify_official_act_reference()
out["act_reference_check"] = {k: (v if not isinstance(v, np.ndarray) else None) for k, v in ref.items()}
out["pantheon"] = {"n_bins": int(len(ul.sn_z_bins)), "n_sne_raw": ul.sn_n_raw, "compression_dchi2_diff": ul.sn_comp_diff}

z = np.load("../../../verification/data/planck2018_plik_lite_lensing_desi_dr2.npz", allow_pickle=False)
dz, dv, dq, dcov = z["desi_z"], z["desi_val"], [str(q) for q in z["desi_qty"]], z["desi_cov"]
icov = np.linalg.inv(dcov)

def desi_chi2_from_camb(res, rd=None):
    rd = float(res.get_derived_params()["rdrag"]) if rd is None else rd
    pred = []
    for zz, q in zip(dz, dq):
        dm = float(res.comoving_radial_distance(float(zz))); dh = 299792.458 / float(res.hubble_parameter(float(zz)))
        pred.append({"DM_over_rs": dm, "DH_over_rs": dh, "DV_over_rs": (zz * dm * dm * dh) ** (1 / 3)}[q] / rd)
    d = np.array(pred) - dv
    return float(d @ icov @ d)

# LCDM (27c best fit, same point f80 uses)
pl = dict(f27c.DEFAULT_BEST_PARAMS["LCDM_noSH0ES"])
pars_l, _ = f27d.build_camb_params_27d("lcdm", pl["H0"], pl["ombh2"], pl["omch2"], pl["ns"], pl["As_1e9"], pl["tau"], 0.0, 0.85, 3500.0, lens_acc=1)
res_l = camb.get_results(pars_l)
# NVG c6 = 2 pi (27e point, same as f80 uses)
pn = json.load(open("../../../verification/nvg_frontier27e_dim6_scale_and_s8_triprobe_audit_results.json"))["part_a_dim6_scale"]["fixed_c6_models"]["c6_2pi_one_loop"]
v0 = f27e.v0_fac_from_c6(2 * math.pi, pn["H0"], pn["ombh2"], pn["omch2"])
pars_n, extra = f27d.build_camb_params_27d("nvg_ricci", pn["H0"], pn["ombh2"], pn["omch2"], pn["ns"], pn["As_1e9"], pn["tau"], v0, 0.85, 3500.0, lens_acc=1)
res_n = camb.get_results(pars_n)
rows = {}
for name, pars, res, rd_f109 in (("LCDM_27c_bestfit", pars_l, res_l, 147.09), ("NVG_c6_2pi", pars_n, res_n, 139.50)):
    rd = float(res.get_derived_params()["rdrag"])
    rows[name] = {"H0": float(pars.H0), "Omega_m": float(pars.omegam), "rdrag_CAMB_Mpc": rd, "h_rd_CAMB": float(pars.H0) / 100 * rd,
                  "rd_hand_entered_in_f109": rd_f109, "h_rd_f109": float(pars.H0) / 100 * rd_f109,
                  "chi2_DESI13_own_with_CAMB_rd": desi_chi2_from_camb(res),
                  "chi2_DESI13_own_with_f109_rd": desi_chi2_from_camb(res, rd_f109),
                  "chi2_DESI13_repo_like": like.desi_dr2_chi2(res),
                  "sigma8": float(res.get_sigma8()[0]), "S8": float(res.get_sigma8()[0]) * math.sqrt(float(pars.omegam) / 0.3)}
out["desi_chi2_camb_vs_f109_hand_rd"] = rows
out["f109_stored"] = {"Planck_F80_LCDM_fixed": 18.344, "NVG_F80_EarlyEDE_w_minus1": 13.905}
out["wall_s"] = time.time() - t0
json.dump(out, open("c31_c37_camb_live_check.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
