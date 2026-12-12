#!/usr/bin/env python3
"""Claim 1.2: spectral Dirac-Hartree(-BCS) solver accuracy.
A: re-run repo solver on six nuclei (winner params), collect two-formula energy diff and particle-number error.
B: repo analytic benchmarks.
C: OWN independent check: shooting (RK, scipy) radial Dirac eigenvalues in the converged repo potentials.
D: BCS run for Sn120/Sn132 (repo function).
"""
import json, math, os, sys, time
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"; sys.dont_write_bytecode = True
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..", "verification")))
import nvg_two_condensate_unified_audit as law2
import nvg_unified_calibration_envelope_probe as b6
import nvg_unified_dirac_hartree_probe as dh
import nvg_unified_primary_gate_pairing_bridge as b8

OUT = {}
p = b6.calibrate_envelope_point(0.16, 0.62, 60.0, zeta_rmf=0.0165)
fp = p.to_frozen_dict()
EXP = b6.EXP_SIX_NUCLEI
rows = []
t0 = time.time()
for name, Z, N in b6.SIX_NUCLEI:
    res = dh.solve_nucleus_dirac_hartree(Z, N, fp, M_field=64, n_basis=36, n_quad=96, tol=1e-8)
    e = res["energies"]; pn = res["particle_numbers"]; c = res["convergence"]
    rows.append({"nucleus": name, "B_over_A_eig_MeV": e["B_over_A_eig_MeV"], "exp": EXP[name]["B_over_A_MeV"],
                 "R_ch_fm": res["radii"]["R_ch_fm"], "exp_R_ch": EXP[name]["R_ch_fm"],
                 "skin_fm": res["radii"]["Delta_R_np_fm"],
                 "E_diff_total_MeV": e["energy_formula_diff_MeV"], "E_diff_per_A_MeV": e["energy_formula_diff_per_A_MeV"],
                 "Z_rel_err": pn["Z_rel_err"], "N_rel_err": pn["N_rel_err"],
                 "scf_update_MeV": c["scf_field_update_MeV"], "field_res_max_rel": c["field_residuals"]["max_rel"],
                 "orb_norm_err": c["max_orbital_norm_error"], "iterations": c["iterations"],
                 "W_center_over_W0": res["central_fields"]["W_center_over_W0"],
                 "SO": res["spin_orbit_splittings_MeV"]})
OUT["A_six_nuclei_rerun"] = rows
OUT["A_runtime_s"] = time.time() - t0
ba = [r["B_over_A_eig_MeV"] - r["exp"] for r in rows]
rc = [100 * (r["R_ch_fm"] - r["exp_R_ch"]) / r["exp_R_ch"] for r in rows]
OUT["A_summary"] = {"max_E_diff_per_A_MeV": max(r["E_diff_per_A_MeV"] for r in rows),
                    "max_E_diff_total_MeV": max(r["E_diff_total_MeV"] for r in rows),
                    "max_particle_rel_err": max(max(r["Z_rel_err"], r["N_rel_err"]) for r in rows),
                    "rms_BA_err_MeV": float(np.sqrt(np.mean(np.square(ba)))), "rms_Rch_pct": float(np.sqrt(np.mean(np.square(rc)))),
                    "BA_err_by_nucleus": dict(zip([r["nucleus"] for r in rows], ba)),
                    "Rch_pct_by_nucleus": dict(zip([r["nucleus"] for r in rows], rc))}

# higher resolution run for Pb208 and O16: does the answer move?
hi = {}
for name, Z, N in (("O16", 8, 8), ("Pb208", 82, 126)):
    r2 = dh.solve_nucleus_dirac_hartree(Z, N, fp, M_field=104, n_basis=54, n_quad=150, tol=1e-10)
    lo = next(r for r in rows if r["nucleus"] == name)
    hi[name] = {"dBA_MeV": r2["energies"]["B_over_A_eig_MeV"] - lo["B_over_A_eig_MeV"],
                "dRch_fm": r2["radii"]["R_ch_fm"] - lo["R_ch_fm"],
                "E_diff_per_A_hi": r2["energies"]["energy_formula_diff_per_A_MeV"],
                "part_err_hi": max(r2["particle_numbers"]["Z_rel_err"], r2["particle_numbers"]["N_rel_err"])}
OUT["A_resolution_check"] = hi

b = dh.run_analytical_dirac_benchmarks()
OUT["B_analytic"] = {"free_box_max_abs_err_MeV": b["free_spherical_box"]["max_abs_error_MeV"],
                     "dirac_ho_max_abs_err_MeV": b["spin_symmetric_dirac_ho"]["max_abs_error_MeV"],
                     "dirac_coulomb_max_rel_err": b["dirac_coulomb_sommerfeld"]["max_rel_error"],
                     "spurious_states_in_gap": b["spurious_states_in_mass_gap"], "pass": b["pass"]}

# ---- C: own shooting check in converged potentials ----
HC = dh.HBARC_MEV_FM
def shoot_levels(Z, N, levels, M_field=64):
    res = dh.solve_nucleus_dirac_hartree(Z, N, fp, M_field=M_field, n_basis=36, n_quad=96, tol=1e-8, include_profiles=True)
    pr = res["profiles"]; pp = dh.normalize_params(fp)
    A = Z + N; rbox = 16.0 if A <= 50 else 20.0
    grid = dh.EvenChebyshevGrid(rbox, m_intervals=M_field)
    w = np.array(pr["W_MeV"]); s = np.array(pr["s_MeV"]); a0 = np.array(pr["A0_MeV"]); r0 = np.array(pr["rho0_MeV"])
    meff = pp["M_N"] * w / pp["W0"] - pp["g_s"] * s
    vn = pp["g_omega"] * a0 - 0.5 * pp["g_rho"] * r0
    def pot(r):
        t = np.atleast_1d(np.clip(r / rbox, 0, 1))
        Mi = grid.interp_matrix(t)
        return float((Mi @ meff)[0]), float((Mi @ vn)[0])
    def rhs(E, kap):
        def f(r, y):
            M, V = pot(r)
            G, F = y
            return [-kap / r * G + (E - V + M) * F / HC, kap / r * F - (E - V - M) * G / HC]
        return f
    def mismatch(E, kap, rm=3.0):
        l = kap if kap > 0 else -kap - 1
        r_in = 1e-4
        M0, V0 = pot(r_in)
        if kap < 0:
            G0 = r_in ** (l + 1); F0 = (E - V0 - M0) / HC * r_in ** (l + 2) / (2 * l + 3) * (-1)
        else:
            F0 = r_in ** l; G0 = (E - V0 + M0) / HC * r_in ** (l + 1) / (2 * l + 1)
        so = solve_ivp(rhs(E, kap), [r_in, rm], [G0, F0], rtol=1e-11, atol=1e-14, method="DOP853")
        si = solve_ivp(rhs(E, kap), [rbox, rm], [0.0, 1.0], rtol=1e-11, atol=1e-200, method="DOP853")
        Go, Fo = so.y[:, -1]; Gi, Fi = si.y[:, -1]
        return (Go * Fi - Fo * Gi) / math.sqrt((Go**2 + Fo**2) * (Gi**2 + Fi**2))
    out = []
    shells = {sh["label"]: sh for sh in res["occupied_shells"]["neutron"]}
    for lab in levels:
        sh = shells[lab]; E_rep = sh["E_MeV"]; kap = sh["kappa"]
        E_own = None
        for half in (0.02, 0.2, 1.0):
            fa, fb = mismatch(E_rep - half, kap), mismatch(E_rep + half, kap)
            if fa * fb < 0:
                E_own = brentq(lambda E: mismatch(E, kap), E_rep - half, E_rep + half, xtol=1e-10)
                break
        out.append({"shell": lab, "kappa": kap, "E_repo_MeV": E_rep, "E_own_shooting_MeV": E_own,
                    "diff_MeV": None if E_own is None else E_own - E_rep})
    return out
OUT["C_own_shooting_O16_neutron"] = shoot_levels(8, 8, ["1s1/2", "1p3/2", "1p1/2"])
OUT["C_own_shooting_Pb208_neutron"] = shoot_levels(82, 126, ["1s1/2", "1g9/2", "1i13/2", "3p1/2"])

# ---- D: BCS ----
bcs = {}
for name, Z, N in (("Sn120", 50, 70), ("Sn132", 50, 82)):
    r = b8.solve_nucleus_rh_bcs(Z, N, fp, pairing_C_n_MeV=21.0, core_n=28)
    bcs[name] = {k: r[k] for k in ("B_over_A_MeV", "R_ch_fm", "Delta_n_MeV", "bcs_eq_residual", "two_energy_formula_diff_MeV",
                                   "particle_rel_err", "max_field_residual_rel", "collapsed_to_normal") if k in r}
OUT["D_bcs"] = bcs
json.dump(OUT, open(os.path.join(HERE, "c12_solver.json"), "w"), indent=1, default=float)
print(json.dumps({k: OUT[k] for k in OUT if k != "A_six_nuclei_rerun"}, indent=1, default=float))
for r in rows: print({k: v for k, v in r.items() if k != "SO"})
