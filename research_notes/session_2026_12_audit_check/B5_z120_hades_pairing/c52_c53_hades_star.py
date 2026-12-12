#!/usr/bin/env python3
"""Checks 5.2 (in-medium rho pole) and 5.3 (NNLS amplitudes at zero). Read-only wrt repo."""
import json, math, sys, warnings
from pathlib import Path
sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
VER = HERE.parents[2] / "verification"
sys.path.insert(0, str(VER))
import numpy as np
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid
from scipy.optimize import nnls
import nvg_frontier5_hades_spectral_dileptons as f5
import nvg_frontier91_hades_hepdata_acceptance_chi2_audit as f91
import nvg_frontier92_multi_experiment_hades_star_dalitz_audit as f92
import nvg_frontier98_star_full_qgp_omega_dileptons_audit as f98

out = {}
p5, win = f5.load_b5_winner_params()
kg = f5.b5._gl_grid()
hc3 = p5["hbar_c"] ** 3; n0 = p5["n0_fm3"]
out["params"] = {k: float(p5[k]) for k in ("m_rho", "m_omega", "g_omega", "g_rho", "Lambda_v", "q_phi", "W0", "n0_fm3", "M_N")}
c_LV = 2 * p5["Lambda_v"] * p5["g_omega"] ** 2 * p5["g_rho"] ** 2
out["c_LV"] = float(c_LV)

# ---- 5.2: rho pole along the f91 HADES trajectory (same T(t), n(t) as f91 lines ~122-126) ----
def traj_poles(Ts, nrs, delta=0.20, guess=None):
    rows = []; guess = guess or (p5["W0"], 18.0, 12.0, -2.0, 860.0, 10.0)
    for Tv, nr in zip(Ts, nrs):
        bn = float(nr * n0 * hc3)
        st = f5.b5._solve_fixed_BDT_point(p5, float(Tv), bn, delta * bn, guess=guess, k_grid=kg)
        guess = (st["W"], st["s"], st["A0"], st["rho0"], st["mu_B"], st["mu_D"])
        A0 = float(st["A0"])
        own = math.sqrt(p5["m_rho"] ** 2 + c_LV * A0 * A0)          # own evaluation of the formula
        rep = f5.vector_pole_masses(p5, st)
        rows.append({"T": round(float(Tv), 2), "n_over_n0": round(float(nr), 3), "A0_MeV": round(A0, 3), "m_rho_eff_own_MeV": round(own, 1),
                     "m_rho_eff_repo_MeV": round(rep["m_rho_eff_MeV"], 1), "m_rho_BR_MeV": round(rep["m_rho_brown_rho_control_MeV"], 1),
                     "m_omega_T_MeV": round(rep["m_omega_T_MeV"], 1), "Mstar_over_MN": round(float(st["M"]) / p5["M_N"], 3)})
    return rows
times = np.linspace(1.0, 11.0, 16); frac = (times - 1.0) / 10.0
nrs = 2.8 * np.power(0.35 / 2.8, np.power(frac, 1.15)); Ts = 82.0 * np.power(52.0 / 82.0, np.power(frac, 0.90))
hp = traj_poles(Ts, nrs)
out["5.2_hades_trajectory"] = hp
out["5.2_hades_summary"] = {"m_rho_eff_max": max(r["m_rho_eff_own_MeV"] for r in hp), "m_rho_eff_min": min(r["m_rho_eff_own_MeV"] for r in hp),
                           "steps_with_pole_inside_window_le_950": sum(r["m_rho_eff_own_MeV"] <= 950 for r in hp), "n_steps": len(hp)}
out["5.2_static_points"] = traj_poles([70, 70, 70, 90, 105, 105], [1.0, 2.0, 2.8, 3.0, 3.5, 4.0])

# where does the emission-weighted pole sit? weight = vol * rate at M=500 MeV per step
fig3 = [p for p in f91._load_hepdata_points(f91.FIG3_PATH) if 130.0 <= p["M_ee_MeV"] <= 980.0]
m23 = np.array([p["M_ee_MeV"] for p in fig3]); y23 = np.array([p["yield_per_pi0_GeVinv"] for p in fig3])
et23 = np.array([p["err_total"] for p in fig3]); es23 = np.array([p["err_stat"] for p in fig3])
out["hades_fig3"] = {"n_bins": len(m23), "M_min": float(m23.min()), "M_max": float(m23.max())}
sp23 = f91._fireball_spectrum_at_masses(p5, kg, m23)

# own rebuild of the NVG spectrum + variants on the same trajectory
def spectrum(masses, mrho_of_step, mom_of_step, with_rho=True, with_omega=True):
    r = np.zeros((16, len(masses)))
    for it, (Tv, nr) in enumerate(zip(Ts, nrs)):
        vol = 300.0 / (nr * n0); gr = 120.0 * nr / 1.5; go = 50.0 * nr / 1.5
        for j, M in enumerate(masses):
            M = float(M)
            if M > 2 * f5.M_PI:
                gpp = f5.GAMMA_RHO_VAC * (f5.M_RHO_VAC / M) * ((M * M - 4 * f5.M_PI ** 2) / (f5.M_RHO_VAC ** 2 - 4 * f5.M_PI ** 2)) ** 1.5
            else:
                gpp = 0.0
            gt = gpp + gr
            mr = mrho_of_step[it]; mo = mom_of_step[it]
            rho = (M * gt) if mr is None else (mr ** 4 * M * gt) / ((M * M - mr * mr) ** 2 + (M * gt) ** 2)   # None => pole at infinity
            om = (1 / 9) * (mo ** 4 * M * go) / ((M * M - mo * mo) ** 2 + (M * go) ** 2)
            bose = 1.0 / math.expm1(M / Tv)
            r[it, j] = vol * (f5.ALPHA_EM ** 2) / (3 * math.pi ** 3 * M) * bose * ((rho if with_rho else 0) + (om if with_omega else 0))
    return np.trapz(r, times, axis=0)
mr_nvg = [r["m_rho_eff_own_MeV"] for r in hp]; mo_nvg = [r["m_omega_T_MeV"] for r in hp]
own_nvg = spectrum(m23, mr_nvg, mo_nvg)
out["own_vs_repo_NVG_spectrum_max_rel_diff"] = float(np.max(np.abs(own_nvg / sp23["NVG_ArchA"] - 1)))
def chi1(pred, y=y23, e=et23):
    w = 1 / e ** 2; A = np.sum(y * pred * w) / np.sum(pred ** 2 * w); return float(np.sum((y - A * pred) ** 2 * w)), float(A)
mask20 = m23 >= 225.0
variants = {
    "NVG_ArchA_repo": sp23["NVG_ArchA"], "BrownRho_repo": sp23["BrownRho_control"], "Vacuum_repo": sp23["Vacuum_VMD"],
    "own_NVG": own_nvg,
    "rho_pole_at_infinity_omega_NVG": spectrum(m23, [None] * 16, mo_nvg),
    "rho_pole_fixed_3000MeV": spectrum(m23, [3000.0] * 16, mo_nvg),
    "rho_vacuum_775_with_same_collisional_width": spectrum(m23, [f5.M_RHO_VAC] * 16, mo_nvg),
    "no_rho_term_at_all_omega_only": spectrum(m23, mr_nvg, mo_nvg, with_rho=False),
    "no_omega_term_rho_NVG_only": spectrum(m23, mr_nvg, mo_nvg, with_omega=False),
    "pure_thermal_M1p5_exp_T70": m23 ** 1.5 * np.exp(-m23 / 70.0),
    "pure_thermal_M1p5_exp_T72": m23 ** 1.5 * np.exp(-m23 / 71.8),
}
out["5.2_chi2_one_norm"] = {k: {"chi2_23bins_tot": round(chi1(v)[0], 2), "chi2_20bins_ge225_tot": round(chi1(v[mask20], y23[mask20], et23[mask20])[0], 2)} for k, v in variants.items()}
# fraction of NVG yield coming from the rho term vs omega term in the window
rho_only = variants["no_omega_term_rho_NVG_only"]; om_only = variants["no_rho_term_at_all_omega_only"]
out["5.2_rho_fraction_of_NVG_yield"] = {str(int(m)): round(float(a / (a + b)), 3) for m, a, b in zip(m23[::4], rho_only[::4], om_only[::4])}
# does the time-integrated NVG spectrum have a local maximum (peak) inside 140..950 or up to 2500?
mfine = np.linspace(150, 2500, 236); sfine = spectrum(mfine, mr_nvg, mo_nvg)
loc = [float(mfine[i]) for i in range(1, len(mfine) - 1) if sfine[i] > sfine[i - 1] and sfine[i] > sfine[i + 1]]
out["5.2_local_maxima_of_time_integrated_NVG_spectrum_MeV"] = loc
# static rho spectral function peak (without Bose factor) at peak compression
out["5.2_note"] = "rho Breit-Wigner peak is at M = m_rho_eff of each step; see trajectory table"

# ---- 5.3 HADES: two-component NNLS ----
wt = f92._subthreshold_offshell_weight(m23); dal = f92._kroll_wada_dalitz_shape(m23, T_mev=65.0)
def two(y, e, th, d):
    w = 1 / e; c, _ = nnls(np.column_stack((th * w, d * w)), y * w); pred = c[0] * th + c[1] * d
    return {"A_thermal": float(c[0]), "A_Dalitz": float(c[1]), "chi2": float(np.sum(((y - pred) * w) ** 2))}
def two_unconstrained(y, e, th, d):
    w = 1 / e; c, *_ = np.linalg.lstsq(np.column_stack((th * w, d * w)), y * w, rcond=None); pred = c[0] * th + c[1] * d
    return {"A_thermal": float(c[0]), "A_Dalitz": float(c[1]), "chi2": float(np.sum(((y - pred) * w) ** 2))}
h = {}
for nm in ("NVG_ArchA", "BrownRho_control", "Vacuum_VMD"):
    th = sp23[nm] * wt
    h[nm] = {"nnls_tot": two(y23, et23, th, dal), "nnls_stat": two(y23, es23, th, dal), "unconstrained_lstsq_tot": two_unconstrained(y23, et23, th, dal),
             "one_norm_raw_no_weight_no_dalitz_chi2": chi1(sp23[nm])[0], "one_norm_with_weight_no_dalitz_chi2": chi1(th)[0]}
out["5.3_hades_two_component"] = h
# sensitivity of the hand-set weight min(M/M0,1)^p
sens = {}
for M0 in (280.0, 320.0, 360.0, 400.0):
    for p in (0.0, 0.6, 1.2, 1.8, 2.4):
        sens[f"M0={int(M0)},p={p}"] = round(chi1(sp23["NVG_ArchA"] * np.power(np.minimum(m23 / M0, 1.0), p))[0], 2)
out["5.3_hades_weight_sensitivity_chi2_NVG_one_norm"] = sens
best = min(((chi1(sp23["NVG_ArchA"] * np.power(np.minimum(m23 / M0, 1.0), p))[0], M0, p) for M0 in np.arange(200, 501, 10.0) for p in np.arange(0, 3.01, 0.1)))
out["5.3_hades_weight_best_on_grid"] = {"chi2": round(best[0], 3), "M0": best[1], "p": round(best[2], 2)}
# Brown-Rho/Vacuum with their own best weight (fair comparison)
for nm in ("BrownRho_control", "Vacuum_VMD"):
    b = min(((chi1(sp23[nm] * np.power(np.minimum(m23 / M0, 1.0), p))[0], M0, p) for M0 in np.arange(200, 501, 10.0) for p in np.arange(0, 3.01, 0.1)))
    out[f"5.3_hades_weight_best_on_grid_{nm}"] = {"chi2": round(b[0], 3), "M0": b[1], "p": round(b[2], 2)}

# ---- 5.3 STAR: three-component NNLS (own rebuild with repo shapes) ----
def star(path, T0, Tfo, n0r, nfr, Tq):
    rows = f92._load_star_binned_table(path)
    mf = np.linspace(150.0, 2900.0, 276)
    sp = f92._fireball_custom(p5, kg, mf, T0, Tfo, n0r, nfr); wf = f92._subthreshold_offshell_weight(mf)
    q = f98._qgp_qqbar_spectrum(mf, 155.0, Tq); om = f98._freezeout_omega_spectrum(mf, 20.0)
    def ba(a):
        o = np.zeros(len(rows))
        for i, r in enumerate(rows):
            mk = (mf >= r["M_lo_MeV"]) & (mf <= r["M_hi_MeV"]); o[i] = np.trapz(a[mk], mf[mk]) / max(mf[mk][-1] - mf[mk][0], 1.0)
        return o
    y = np.array([r["yield"] for r in rows]); e = np.array([r["err_tot"] for r in rows]); w = 1 / e
    res = {"bins": [(r["M_lo_MeV"], r["M_hi_MeV"]) for r in rows]}
    bq, bo = ba(q), ba(om)
    for nm in ("NVG_ArchA", "BrownRho_control", "Vacuum_VMD"):
        bh = ba(sp[nm] * wf)
        c, _ = nnls(np.column_stack((bh * w, bo * w, bq * w)), y * w); pred = c[0] * bh + c[1] * bo + c[2] * bq
        cu, *_ = np.linalg.lstsq(np.column_stack((bh * w, bo * w, bq * w)), y * w, rcond=None)
        res[nm] = {"A_hadronic": float(c[0]), "A_omega": float(c[1]), "A_QGP": float(c[2]), "chi2": float(np.sum(((y - pred) * w) ** 2)),
                   "unconstrained_A_had_om_qgp": [float(x) for x in cu], "unconstrained_chi2": float(np.sum(((y - np.column_stack((bh, bo, bq)) @ cu) * w) ** 2)),
                   "hadronic_only_chi2_normA": chi1(bh, y, e)}
    # no-model control: QGP + omega only (no hadronic fireball of any kind)
    c, _ = nnls(np.column_stack((bo * w, bq * w)), y * w)
    res["QGP_plus_omega_only_no_hadronic_model"] = {"A_omega": float(c[0]), "A_QGP": float(c[1]), "chi2": float(np.sum(((y - c[0] * bo - c[1] * bq) * w) ** 2))}
    # poles on this trajectory
    n_steps = 12; t = np.linspace(0.8, 12.0, n_steps); fr = (t - 0.8) / 11.2
    res["rho_pole_range_MeV"] = [r["m_rho_eff_own_MeV"] for r in traj_poles(T0 * np.power(Tfo / T0, np.power(fr, 0.85))[[0, -1]], n0r * np.power(nfr / n0r, np.power(fr, 1.1))[[0, -1]], delta=0.10, guess=(p5["W0"], 20.0, 5.0, -1.0, 400.0, 5.0))]
    return res
out["5.3_star_19p6"] = star(f92.STAR_T4_PATH, 150.0, 105.0, 0.65, 0.05, 215.0)
out["5.3_star_200"] = star(f92.STAR_T5_PATH, 170.0, 110.0, 0.15, 0.02, 320.0)
(HERE / "c52_c53_hades_star.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
