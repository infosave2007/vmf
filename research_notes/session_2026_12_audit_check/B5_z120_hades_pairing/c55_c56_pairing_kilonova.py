#!/usr/bin/env python3
"""Checks 5.5 (kilonova inputs) and 5.6 (M* proxy; crust parameters vs Bridge 9A). Read-only wrt repo."""
import ast, json, math, re, subprocess, sys, warnings
from pathlib import Path
sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
VER = HERE.parents[2] / "verification"
sys.path.insert(0, str(VER))
import numpy as np
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid
from scipy.optimize import brentq, fsolve
out = {}
F72 = VER / "nvg_frontier72_ab_initio_pairing_and_gw170817_kilonova_audit.py"
src72 = F72.read_text()

# ================= 5.5 kilonova =================
tree = ast.parse(src72)
fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_kilonova_two_comp_luminosity")
out["5.5_kilonova_function_args"] = [a.arg for a in fn.args.args]
out["5.5_lines_with_12.96_or_577.6"] = {i + 1: l.strip()[:150] for i, l in enumerate(src72.splitlines()) if "12.96" in l or "577.6" in l}
out["5.5_lines_with_hand_set_ejecta"] = {i + 1: l.strip()[:150] for i, l in enumerate(src72.splitlines()) if re.search(r"M_dyn_Msun = |v_dyn_c = |M_wind_Msun = |v_wind_c = |M_wind_Msun, v_wind_c, 0.5", l)}
out["5.5_functions_defined"] = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
# rerun on a copy with R and Lambda replaced: light curve must be bit-identical if they are not inputs
def run_copy(tag, subs):
    s = src72
    for a, b in subs:
        s = s.replace(a, b)
    p = HERE / "reruns" / f"f72_copy_{tag}.py"; p.write_text(s)
    o = HERE / "reruns" / f"f72_copy_{tag}_results.json"
    r = subprocess.run([sys.executable, "-B", str(p), "--output", str(o)], capture_output=True, text=True)
    return json.loads(o.read_text()) if o.exists() else {"error": r.stderr[-400:]}
base = run_copy("asis", [])
alt = run_copy("R10_L100", [('"bridge8_R1p4_km": 12.96', '"bridge8_R1p4_km": 10.0'), ('"bridge8_Lambda1p4": 577.6', '"bridge8_Lambda1p4": 100.0')])
stored = json.loads(F72.with_name(F72.stem + "_results.json").read_text())
lc = lambda d: [(r["t_day"], r["L_total_erg_s"], r["model_over_obs"]) for r in d["part_b_bridge8_gw170817_kilonova"]["lightcurve_epochs"]]
out["5.5_rerun_copy_matches_stored_lightcurve"] = lc(base) == lc(stored)
out["5.5_lightcurve_identical_after_changing_R_and_Lambda"] = lc(base) == lc(alt)
out["5.5_lightcurve_model_over_obs"] = [(t, round(r, 3)) for t, _, r in lc(base)]
# own independent light curve (same physics, own code) + alternative ejecta sets
MSUN, C, DAY = 1.98847e33, 2.99792458e10, 86400.0
def L_comp(td, M, v, kap):
    Mg = M * MSUN; tdiff = math.sqrt(3 * kap * Mg / (4 * math.pi * C * v * C)) / DAY
    t = np.linspace(1e-3, td, 4000); tin = 1.4 * math.sqrt(M / 0.01) * (0.1 / v); tau = t / max(tin, 0.05)
    fth = 0.36 * (np.exp(-0.56 * tau) + np.log1p(0.34 * tau ** 0.74) / np.maximum(0.34 * tau ** 0.74, 1e-6))
    q = 2e10 * t ** -1.3 * fth * Mg; x = t / tdiff
    return float(np.trapz(2 * x / tdiff * np.exp(x * x - (td / tdiff) ** 2) * q, t))
ep = [0.5, 1.0, 1.5, 5.0, 10.0]; obs = [1.0e42, 5.2e41, 3.2e41, 7.0e40, 1.6e40]
def ratios(blue, red, extra=None):
    return [round((L_comp(t, *blue) + L_comp(t, *red) + (L_comp(t, *extra) if extra else 0)) / o, 3) for t, o in zip(ep, obs)]
out["5.5_own_lightcurve_ratio_code_ejecta"] = ratios((0.020, 0.27, 0.5), (0.032, 0.14, 10.0))
out["5.5_own_ratio_red_mass_halved_0p016"] = ratios((0.020, 0.27, 0.5), (0.016, 0.14, 10.0))
out["5.5_own_ratio_red_mass_doubled_0p064"] = ratios((0.020, 0.27, 0.5), (0.064, 0.14, 10.0))
out["5.5_own_ratio_blue_only"] = [round(L_comp(t, 0.020, 0.27, 0.5) / o, 3) for t, o in zip(ep, obs)]

# ================= 5.6a effective mass =================
proxy = lambda x: 1.0 / (1.0 + 0.61 * x / (1.0 + 0.35 * x))
out["5.6_proxy_at_n0"] = proxy(1.0)
out["5.6_code_comment_formula_at_n0"] = 1 - 0.38 / 1.25
out["5.6_lines_proxy"] = {i + 1: l.strip()[:170] for i, l in enumerate(src72.splitlines()) if "0.61 *" in l or "1 - 0.38" in l}
import nvg_frontier5_hades_spectral_dileptons as f5
p5, win = f5.load_b5_winner_params(); b5 = f5.b5
out["5.6_bridge8_winner_M_eff_over_M_N"] = win["M_eff_over_M_N"]
HC = p5["hbar_c"]; n0 = p5["n0_fm3"]
c_LV = 2 * p5["Lambda_v"] * p5["g_omega"] ** 2 * p5["g_rho"] ** 2; zeta_A = p5["zeta_g"] * p5["q_phi"] ** 4
def ns_T0(kF, M):
    EF = math.hypot(kF, M)
    return (M / (2 * math.pi ** 2)) * (kF * EF - M * M * math.log((kF + EF) / M))     # degeneracy 2
def mstar_T0(n_fm3, xp):
    """Own zero-temperature mean-field solution of the repo field equations (same residuals as b5 solver, analytic Fermi integrals)."""
    B = n_fm3 * HC ** 3; nn, npr = B * (1 - xp), B * xp
    kn = (3 * math.pi ** 2 * nn) ** (1 / 3); kp = (3 * math.pi ** 2 * npr) ** (1 / 3) if npr > 0 else 0.0
    def res(x):
        W, s, A0, r0 = x
        M = max(p5["g_W"] * W - p5["g_s_ch"] * s, 1.0)
        ns = ns_T0(kn, M) + (ns_T0(kp, M) if kp > 0 else 0.0)
        return [(p5["lam_W"] * W * (W * W - p5["W0"] ** 2) + p5["g_W"] * ns - p5["q_phi"] ** 2 * W * A0 * A0) / p5["W0"] ** 3,
                (b5.U_s_p(s, p5) - p5["g_s_ch"] * ns) / 1e6,
                ((p5["q_phi"] ** 2 * W * W + zeta_A * A0 * A0 + c_LV * r0 * r0) * A0 - p5["g_omega"] * B) / 1e6,
                ((p5["m_rho"] ** 2 + c_LV * A0 * A0) * r0 + 0.5 * p5["g_rho"] * (nn - npr)) / 1e6]
    x0 = [p5["W0"], 30.0 * n_fm3 / n0, 25.0 * n_fm3 / n0, -3.0 * (1 - 2 * xp) * n_fm3 / n0]
    sol, info, ier, msg = fsolve(res, x0, full_output=True, xtol=1e-12)
    M = p5["g_W"] * sol[0] - p5["g_s_ch"] * sol[1]
    return M / p5["M_N"], ier, float(np.max(np.abs(info["fvec"])))
rows = []
for x in (0.05, 0.1, 0.154, 0.211, 0.3, 0.4905, 0.6, 0.7968, 1.0, 1.5):
    ms_pnm, i1, r1 = mstar_T0(x * n0, 0.0); ms_snm, i2, r2 = mstar_T0(x * n0, 0.5)
    rows.append({"n_over_n0": x, "proxy": round(proxy(x), 4), "own_T0_PNM": round(ms_pnm, 4), "own_T0_SNM": round(ms_snm, 4), "conv": [i1, i2, f"{max(r1, r2):.1e}"],
                 "proxy_minus_PNM": round(proxy(x) - ms_pnm, 4)})
out["5.6_Mstar_table"] = rows
b9a = json.loads((VER / "nvg_unified_ns_microphysics_results.json").read_text())
prof = b9a["winner_microphysics"]["beta_equilibrium_profile"]
out["5.6_bridge9A_beta_eq_Mstar"] = [{"n_over_n0": round(r["n_over_n0"], 3), "x_p": round(r["x_p"], 4), "M_eff_over_M_N": round(r["M_eff_over_M_N"], 4), "proxy": round(proxy(r["n_over_n0"]), 4),
                                      "own_T0_same_xp": round(mstar_T0(r["n_fm3"], r["x_p"])[0], 4)} for r in prof[:12:2]]
# effect on the gap: own BCS solver with vacuum-fitted (G, a) taken from stored JSON
G = stored["part_a_ab_initio_1S0_pairing"]["G_vacuum_MeV_fm3"]; a = stored["part_a_ab_initio_1S0_pairing"]["a_gaussian_fm"]
out["5.6_G_a"] = [G, a]
MN = 938.918
def gap(kF, ms):
    m = MN * ms; mu = (HC * kF) ** 2 / (2 * m); k = np.linspace(0, 8, 20001)
    eps = (HC * k) ** 2 / (2 * m) - mu; pk = np.exp(-a * a * k * k)
    f = lambda d: G / (4 * math.pi ** 2) * np.trapz(k * k * pk * pk / np.sqrt(eps ** 2 + (d * pk) ** 2 + 1e-30), k) - 1
    if f(1e-8) <= 0: return 0.0
    return brentq(f, 1e-8, 25.0, xtol=1e-10) * math.exp(-a * a * kF * kF)
grows = []
for kF in (0.2, 0.4, 0.6, 0.8, 0.85, 0.9, 1.0, 1.2, 1.4, 1.55):
    n = kF ** 3 / (3 * math.pi ** 2); x = n / 0.16
    st = next((r for r in stored["part_a_ab_initio_1S0_pairing"]["bcs_gap_curve"] if abs(r["k_F_fm_inv"] - kF) < 1e-9), None)
    ms_true = mstar_T0(n, 0.0)[0]
    grows.append({"kF": kF, "n_over_n0": round(x, 4), "proxy_M": round(proxy(x), 4), "bridge8_PNM_M": round(ms_true, 4),
                  "gap_free_own": round(gap(kF, 1.0), 3), "gap_proxy_own": round(gap(kF, proxy(x)), 3), "gap_bridge8_PNM_M_own": round(gap(kF, ms_true), 3),
                  "gap_proxy_stored": round(st["Delta_NVG_mass_MeV"], 3), "gap_free_stored": round(st["Delta_free_mass_MeV"], 3)})
out["5.6_gap_table"] = grows

# ================= 5.6b crust parameters vs Bridge 9A =================
F77 = VER / "nvg_frontier77_pulsar_glitches_nuclear_pasta_rsf_audit.py"; src77 = F77.read_text()
out["5.6_f77_lines"] = {i + 1: l.strip()[:170] for i, l in enumerate(src77.splitlines()) if re.search(r"^\s*(n_cc = |P_cc_mev_fm3 = |delta_R_cm = |R_km = 12|R_cm = 12|u_to_n = )|Bridge8-Soft \(J", l)}
w9 = next(s for s in b9a["survivor_microphysics"] if s["L_MeV"] == 60.0 and s["M_eff_over_M_N"] == 0.62 and abs(s["zeta_RMF"] - 0.0165) < 1e-9)
st77 = json.loads(F77.with_name(F77.stem + "_results.json").read_text())
MEVFM3 = 1.602176634e33; Cc = 2.99792458e10; Gc = 6.6743e-8
def LP(P_mev, n_cc, R_km=12.96, M=1.4):
    P = P_mev * MEVFM3; R = R_km * 1e5; Mg = M * 1.98847e33; beta = Gc * Mg / (R * Cc * Cc)
    # Link-Epstein-Lattimer 1999 / Lattimer-Prakash 2007 approximate formula
    frac = (28 * math.pi * P * R ** 3) / (3 * Mg * Cc * Cc) * (1 - 1.67 * beta - 0.6 * beta * beta) / beta / (1 + 2 * P * (1 + 5 * beta - 14 * beta * beta) / (n_cc * 1.6749e15 * Cc * Cc * beta * beta))
    return frac
out["5.6_crust_compare"] = {
    "f77_n_cc_fm3": st77["part_a_pasta_and_cw_mountains"]["crust_core_n_cc_fm3"], "f77_P_cc_MeV_fm3": st77["part_a_pasta_and_cw_mountains"]["crust_core_P_cc_MeV_fm3"],
    "f77_I_crust_over_I": st77["part_b_vela_glitches_pinning"]["I_crust_over_I_tot"], "f77_delta_R_km": 1.25, "f77_R_km": 12.96,
    "b9A_winner_dynamical": {k: w9["core_crust_transition"]["dynamical"][k] for k in ("n_t_fm3", "P_t_MeV_fm3")},
    "b9A_winner_thermodynamical": {k: w9["core_crust_transition"]["thermodynamical"][k] for k in ("n_t_fm3", "P_t_MeV_fm3")},
    "b9A_winner_I_crust_over_I": w9["star_1_4_crustal_inertia"]["I_crust_over_I"], "b9A_winner_delta_R_km": w9["star_1_4_crustal_inertia"]["Delta_R_crust_km"], "b9A_winner_R_km": w9["star_1_4_crustal_inertia"]["R_km"],
    "b9A_all_survivors_P_t_dyn_range": [min(s["core_crust_transition"]["dynamical"]["P_t_MeV_fm3"] for s in b9a["survivor_microphysics"]), max(s["core_crust_transition"]["dynamical"]["P_t_MeV_fm3"] for s in b9a["survivor_microphysics"])],
    "b9A_all_survivors_I_crust_range": [min(s["star_1_4_crustal_inertia"]["I_crust_over_I"] for s in b9a["survivor_microphysics"]), max(s["star_1_4_crustal_inertia"]["I_crust_over_I"] for s in b9a["survivor_microphysics"])],
    "own_LP_formula_P0p305": LP(0.305, 0.0785), "own_LP_formula_P0p455_b9A_dyn": LP(0.4551, 0.0785), "own_LP_formula_P0p612_b9A_thermo": LP(0.6116, 0.0890),
    "ratio_P_f77_over_b9A_dyn": 0.305 / w9["core_crust_transition"]["dynamical"]["P_t_MeV_fm3"],
    "pasta_density_map_max_n_fm3": 0.020 + 0.085, "pasta_phases_above_own_n_cc": [ph["phase"] for ph in st77["part_a_pasta_and_cw_mountains"]["pasta_sequence"] if ph["n_range_fm3"][1] > 0.0785],
}
out["5.6_bridge8_soft_definitions"] = {"f77_comment": "J=32, L=52 MeV (f77 line ~114)", "f40_code": "J=31.5, L=48 MeV (nvg_frontier40 line 663)"}
(HERE / "c55_c56_pairing_kilonova.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out, indent=1, default=float))
