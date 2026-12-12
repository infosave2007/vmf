"""Verifier 5.3 (+5.2 side): spectra from repo functions (imported, main() not run), fits by OWN solver:
exhaustive active-set (all subsets, plain lstsq, keep feasible best) instead of scipy.nnls."""
import sys, json, itertools, math
sys.dont_write_bytecode = True
sys.path.insert(0, "/home/user/vmf/verification")
import numpy as np
import nvg_frontier5_hades_spectral_dileptons as f5
import nvg_frontier91_hades_hepdata_acceptance_chi2_audit as f91
import nvg_frontier92_multi_experiment_hades_star_dalitz_audit as f92
import nvg_frontier98_star_full_qgp_omega_dileptons_audit as f98

def subset_ls(cols, y, sig):
    """non-negative LS by enumeration; returns coef, chi2, and unconstrained coef"""
    w = 1/sig; X = np.column_stack([c*w for c in cols]); b = y*w; n = X.shape[1]
    best = None
    for k in range(0, n+1):
        for S in itertools.combinations(range(n), k):
            c = np.zeros(n)
            if S:
                c[list(S)] = np.linalg.lstsq(X[:, S], b, rcond=None)[0]
            if np.any(c < 0): continue
            chi = float(np.sum((b - X@c)**2))
            if best is None or chi < best[1] - 1e-12: best = (c, chi)
    unc = np.linalg.lstsq(X, b, rcond=None)[0]
    return best[0], best[1], unc

out = {}
p5, win = f5.load_b5_winner_params(); kg = f5.b5._gl_grid()
pts = [p for p in f91._load_hepdata_points(f91.FIG3_PATH) if 130.0 <= p["M_ee_MeV"] <= 980.0]
m = np.array([p["M_ee_MeV"] for p in pts]); y = np.array([p["yield_per_pi0_GeVinv"] for p in pts]); e = np.array([p["err_total"] for p in pts])
out["hades_nbins"] = len(m); out["hades_m_range"] = [float(m.min()), float(m.max())]
sp = f91._fireball_spectrum_at_masses(p5, kg, m)
wt = np.power(np.minimum(m/320.0, 1.0), 1.2)
dal = f92._kroll_wada_dalitz_shape(m, T_mev=65.0)
H = {}
for nm in ("NVG_ArchA", "BrownRho_control", "Vacuum_VMD"):
    c1, chi_raw, _ = subset_ls([sp[nm]], y, e)
    c2, chi_w, _ = subset_ls([sp[nm]*wt], y, e)
    c3, chi_wd, unc = subset_ls([sp[nm]*wt, dal], y, e)
    c4, chi_d, unc4 = subset_ls([sp[nm], dal], y, e)
    H[nm] = dict(chi2_raw_1norm=chi_raw, chi2_weight_only=chi_w, chi2_weight_plus_dalitz=chi_wd,
                 A_thermal=float(c3[0]), A_Dalitz=float(c3[1]), unconstrained_A_Dalitz=float(unc[1]),
                 chi2_noweight_plus_dalitz=chi_d, A_Dalitz_noweight=float(c4[1]))
# featureless thermal control and dalitz-only control
for T in (60., 70., 71.8, 80.):
    H[f"smooth_M1.5exp_T{T}"] = subset_ls([m**1.5*np.exp(-m/T)], y, e)[1]
H["dalitz_only"] = subset_ls([dal], y, e)[1]
out["hades"] = H
# STAR
for tag, path, args in (("19p6", f92.STAR_T4_PATH, dict(T0=150.0, Tfo=105.0, n0_rat=0.65, nfo_rat=0.05)),
                        ("200", f92.STAR_T5_PATH, dict(T0=170.0, Tfo=110.0, n0_rat=0.15, nfo_rat=0.02))):
    rows = f92._load_star_binned_table(path)
    out[f"star_{tag}_nbins"] = len(rows)
    out[f"star_{tag}_main_call"] = None
out["f98_main_args_src"] = [l.strip() for l in open("/home/user/vmf/verification/nvg_frontier98_star_full_qgp_omega_dileptons_audit.py") if "_eval_full_star(" in l and "def " not in l]
json.dump(out, open("v53_nnls_zero.json", "w"), indent=1)
print(json.dumps(out, indent=1))
