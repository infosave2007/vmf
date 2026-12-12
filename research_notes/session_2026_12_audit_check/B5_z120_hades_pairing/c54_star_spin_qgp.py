#!/usr/bin/env python3
"""Check 5.4: f107 (c_flu) and f115 (imports). Own re-implementation; repo modules only parsed/imported read-only."""
import ast, json, math, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
VER = HERE.parents[2] / "verification"
import numpy as np
from scipy.optimize import brentq
out = {}

# ---------- f107: own re-implementation ----------
W0 = 859.0; g_omega = 12.207573350244255; m_s = 486.0; g_phi = g_omega / 2.2
E = [7.7, 11.5, 19.6, 27.0, 39.0, 62.4, 200.0]
def thermo(rs):
    mu = 1308.0 / (1 + 0.273 * rs)
    T = max(135.0, min(165.0, 165.0 - 25.0 * (mu / 500.0) ** 1.5))
    nb = 0.08 + 1.85 * (7.7 / max(rs, 2.4)) ** 0.88
    return T, nb
def scan(c_flu, kfac=0.07):
    rows = []
    for rs in E:
        T, nb = thermo(rs)
        e2 = c_flu * W0 ** 4 * nb ** 0.72 * (150.0 / T) ** 2
        d = min(4 * g_phi ** 2 / (15 * m_s ** 2 * T ** 2) * e2, 0.08)
        rows.append((rs, T, nb, e2 ** 0.25, 1 / 3 + d, 1 / 3 + kfac * d))
    return rows
def bes_mean(c_flu, kfac=0.07):
    r = [x for x in scan(c_flu, kfac) if 11.5 <= x[0] <= 62.4]
    return float(np.mean([x[4] for x in r])), float(np.mean([x[5] for x in r]))
PHI, PHI_E = 0.3512, math.hypot(0.0017, 0.0017); KS, KS_E = 0.3356, math.hypot(0.0034, 0.0043)
nom = bes_mean(3.20e-5)
c_exact = brentq(lambda c: bes_mean(c)[0] - PHI, 1e-6, 1e-3)
out["f107"] = {
    "code_value_c_flu": 3.20e-5,
    "rho00_phi_BES_mean_at_code_c_flu": nom[0], "rho00_Kstar_BES_mean": nom[1],
    "z_phi": (nom[0] - PHI) / PHI_E, "z_Kstar": (nom[1] - KS) / KS_E,
    "chi2_joint": ((nom[0] - PHI) / PHI_E) ** 2 + ((nom[1] - KS) / KS_E) ** 2,
    "chi2_null": ((1 / 3 - PHI) / PHI_E) ** 2 + ((1 / 3 - KS) / KS_E) ** 2,
    "c_flu_that_gives_exactly_0p3512": c_exact, "ratio_code_over_exact": 3.20e-5 / c_exact,
    "c_flu_1sigma_window": [brentq(lambda c: bes_mean(c)[0] - (PHI - PHI_E), 1e-6, 1e-3), brentq(lambda c: bes_mean(c)[0] - (PHI + PHI_E), 1e-6, 1e-3)],
    "sensitivity_rho00_phi_mean": {f"{c:.2e}": round(bes_mean(c)[0], 4) for c in (1e-5, 2e-5, 3.2e-5, 5e-5, 1e-4, 2.9e-3)},
    "rms_field_MeV_at_19p6": scan(3.20e-5)[2][3],
    "Kstar_factor_exact_for_0p3356": (KS - 1 / 3) / (nom[0] - 1 / 3),
    "energy_scan": [dict(zip(("sqrt_s", "T", "nb_over_n0", "rms_field_MeV", "rho00_phi", "rho00_Kstar"), [round(v, 4) for v in r])) for r in scan(3.20e-5)],
    "CHSH": {"200_periph": 2 * math.sqrt(2) * math.exp(-0.18 * thermo(200.0)[1]), "11p5_central": 2 * math.sqrt(2) * math.exp(-0.55 * thermo(11.5)[1])},
}
# hand-set numbers in f107 (literal constants in main)
src107 = (VER / "nvg_frontier107_star_phi_spin_alignment_hepdata_bell_audit.py").read_text()
out["f107"]["source_lines"] = {i + 1: l.strip()[:170] for i, l in enumerate(src107.splitlines()) if any(t in l for t in ("c_flu = ", "g_phi_eff = ", "m_s_mev = ", "0.07 * d_rho_phi", "v_bell_cent =", "v_bell_periph =", "calibrated", "nb_rat ** 0.72"))}
stored = json.loads((VER / "nvg_frontier107_star_phi_spin_alignment_hepdata_bell_audit_results.json").read_text())
out["f107"]["stored_json"] = stored["bes_average_comparison"]

# ---------- f115: imports and W0 usage ----------
p115 = VER / "nvg_frontier115_qgp_shear_bulk_viscosity_kss_elliptic_flow_audit.py"
src = p115.read_text(); tree = ast.parse(src)
imps = sorted({(n.module if isinstance(n, ast.ImportFrom) else a.name) for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in (n.names if isinstance(n, ast.Import) else [None])})
names = [n.id for n in ast.walk(tree) if isinstance(n, ast.Name)]
KSS = 1 / (4 * math.pi); TC = 156.5
def cs2(t): return max(0.11, 1 / 3 - 0.185 * math.exp(-0.5 * ((t - TC) / 28.0) ** 2) - 0.11 / (1 + math.exp((t - 140.0) / 14.0)))
def eta(t):
    x = t / TC
    return KSS + 0.032 + (0.14 * (1 - x) ** 1.6 if t <= TC else 0.095 * math.log(x) ** 1.35)
def zeta(t, c=34.0): return c * eta(t) * (1 / 3 - cs2(t)) ** 2
def damp(e, z, k=0.80): return 1 / (1 + (e + 0.35 * z) / k)
pts = [(0.6, 0.068, 0.056, 0.005), (1.2, 0.132, 0.109, 0.009), (2.0, 0.194, 0.158, 0.014)]
def chi2v2(k=0.80, T=190.0): return sum(((vi * damp(eta(T), zeta(T), k) - ve) / er) ** 2 for _, vi, ve, er in pts)
out["f115"] = {
    "imports": imps, "imports_from_nvg_modules": [i for i in imps if i and "nvg" in i],
    "W0_MEV_name_uses_incl_definition": names.count("W0_MEV"), "TC_MEV_uses": names.count("TC_MEV"),
    "eta_over_s_at_Tc": eta(TC), "equals_KSS_plus_0p032": abs(eta(TC) - (KSS + 0.032)) < 1e-15, "KSS": KSS,
    "cs2_at_Tc": cs2(TC), "zeta_over_s_at_140": zeta(140.0), "zeta_over_s_at_Tc": zeta(TC),
    "damping_at_190": damp(eta(190.0), zeta(190.0)), "chi2_v2": chi2v2(),
    "ratio_exp_over_ideal_inputs": [round(ve / vi, 4) for _, vi, ve, er in pts],
    "chi2_v2_vs_knudsen_scale": {str(k): round(chi2v2(k), 3) for k in (0.4, 0.6, 0.8, 1.0, 1.5, 1e9)},
    "chi2_v2_constant_factor_best": min((sum(((vi * f - ve) / er) ** 2 for _, vi, ve, er in pts), f) for f in np.arange(0.7, 1.0, 0.001)),
    "stored_json_chi2": json.loads(p115.with_name(p115.stem + "_results.json").read_text())["chi2_v2_3bins"],
}
(HERE / "c54_star_spin_qgp.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out, indent=1, default=float))
