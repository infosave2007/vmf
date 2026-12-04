#!/usr/bin/env python3
"""C1 + C2: the author's frozen NVG-Bridge8 EOS (used by every Cycle 8-10 frontier) through the session's
held-out joint verdict (verification/nvg_heldout_joint_likelihood_audit.py, evaluate_table), plus blind
observables (J0737-3039A moment of inertia, R(1.0), R(1.8), Lambda(1.8), K_sym) for Bridge8 and comparators.

Nothing is fitted.  Bridge8 = b6.calibrate_envelope_point(0.16, 0.62, 60, zeta_rmf=0.0165) (the Stage-A winner of
verification/nvg_unified_primary_gate_pairing_results.json); parameters are checked against the frozen record.
Writes only into this directory.
Run: cd /home/user/vmf && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=verification .venv-research/bin/python -B <this file>
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import nvg_heldout_joint_likelihood_audit as HL
import nvg_forward_band_propagation_audit as FB
import nvg_two_condensate_unified_audit as law2
import nvg_unified_calibration_envelope_probe as b6

OUT = Path(__file__).resolve().parent / "c1_c2_results.json"
T0 = time.time()
HC = law2.HBAR_C
HC3 = HC ** 3
M_J0737A = 1.338185  # Msun, Kramer et al. 2021 PRX 11 041050 (timing mass of pulsar A)
G_CGS, C_CGS, MSUN_G = 6.67430e-8, 2.99792458e10, 1.98841e33


def save(obj):
    OUT.write_text(json.dumps(obj, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating,)) else (bool(o) if isinstance(o, np.bool_) else str(o))))


# ---------------------------------------------------------------- Bridge8 model
def bridge8():
    p = b6.calibrate_envelope_point(0.16, 0.62, 60.0, zeta_rmf=0.0165)
    ref = json.loads((Path("verification") / "nvg_unified_primary_gate_pairing_results.json").read_text())
    fz = p.to_frozen_dict()
    wf = ref["stage_a_widened_primary_gate"]["winner_frozen_params"]
    dev = max(abs(fz[k] - wf[k]) / max(abs(wf[k]), 1e-30) for k in wf)
    return p, {"max_rel_dev_vs_frozen_winner": dev, "winner_record": ref["stage_a_widened_primary_gate"]["winner"],
               "skins_record": ref["stage_b1_blind_six_nuclei_winner"]["summary_metrics"]}


def beta_table(p, x_lo=0.1, x_hi=12.0, per_decade=250):
    n0 = p.n0_fm3
    xs = np.logspace(math.log10(x_lo), math.log10(x_hi), int(per_decade * math.log10(x_hi / x_lo)) + 1)
    rows, g = [], None
    # start at n0 and continue outward both ways (stable continuation of the tracked branch)
    i0 = int(np.argmin(np.abs(xs - 1.0)))
    order = list(range(i0, len(xs))) + list(range(i0 - 1, -1, -1))
    res = {}
    for k, i in enumerate(order):
        if i == i0 - 1:
            g = (res[i0]["W_MeV"], res[i0]["Phi_s_MeV"], res[i0]["A0_MeV"])
        b = law2.solve_beta_point(p, float(xs[i] * n0), g)
        g = (b["W_MeV"], b["Phi_s_MeV"], b["A0_MeV"])
        res[i] = b
    rows = [res[i] for i in range(len(xs))]
    n = np.array([r["n_fm3"] for r in rows]); e = np.array([r["eps_MeV_fm3"] for r in rows]); P = np.array([r["P_MeV_fm3"] for r in rows])
    # thermodynamic consistency: P = n^2 d(eps/n)/dn (spline derivative) vs the field-theory pressure
    from scipy.interpolate import CubicSpline
    cs = CubicSpline(np.log(n), e / n)
    P_td = n * cs(np.log(n), 1)  # n^2 d(e/n)/dn = n * d(e/n)/dlnn
    mid = slice(5, -5)
    gibbs = float(np.max(np.abs(P_td[mid] - P[mid]) / np.maximum(np.abs(P[mid]), 1e-3)))
    hvh = float(max(r["hvh_pressure_rel"] for r in rows))
    return {"n_fm3": n, "eps": e, "P": P, "x": n / n0, "rows": rows, "gibbs_rel_max_spline": gibbs, "hvh_rel_max": hvh}


def snm_state(p, n_fm3, delta=0.0, guess=None):
    nn = n_fm3 * HC3
    return law2.solve_zero_t_state(p, 0.5 * (1 - delta) * nn, 0.5 * (1 + delta) * nn, guess)


def nuclear_terms(p):
    out = {}
    n10 = 0.10
    st = snm_state(p, n10)
    # S_2 by central difference in delta of E/A (exact definition of the prereg) and the closed form
    EA = lambda d: snm_state(p, n10, d)["eps"] / (n10 * HC3) - p.M_N
    h = 0.02
    S2_num = 0.5 * (EA(h) - 2 * EA(0.0) + EA(-h)) / h ** 2
    S2_cf = law2.symmetry_energy_at_density(p, n10)["S_total_MeV"]
    pnm = law2.solve_zero_t_state(p, 0.0, n10 * HC3)
    out["S2_0p10_numeric"] = S2_num
    out["S2_0p10_closed_form"] = S2_cf
    out["EPNM_0p10"] = pnm["eps"] / (n10 * HC3) - p.M_N
    # saturation + J, L, K_sym from the closed-form S(n) (validated against the numeric S2 at 0.10)
    n0 = p.n0_fm3
    S = lambda n: law2.symmetry_energy_at_density(p, n)["S_total_MeV"]
    hh = 0.004
    out["J"] = S(n0)
    out["L"] = 3 * n0 * (S(n0 + hh) - S(n0 - hh)) / (2 * hh)
    out["K_sym"] = 9 * n0 ** 2 * (S(n0 + hh) - 2 * S(n0) + S(n0 - hh)) / hh ** 2
    E0 = lambda n: snm_state(p, n)["eps"] / (n * HC3) - p.M_N
    out["E_A_n0"] = E0(n0)
    out["K0"] = 9 * n0 ** 2 * (E0(n0 + hh) - 2 * E0(n0) + E0(n0 - hh)) / hh ** 2
    out["Q0"] = 27 * n0 ** 3 * (E0(n0 + 2 * hh) - 2 * E0(n0 + hh) + 2 * E0(n0 - hh) - E0(n0 - 2 * hh)) / (2 * hh ** 3)
    return out


def snm_fields(p, ngrid):
    S, V = np.zeros_like(ngrid), np.zeros_like(ngrid)
    # march from n0 down and up for continuation
    i0 = int(np.argmin(np.abs(ngrid - p.n0_fm3)))
    g = None
    for idx in list(range(i0, len(ngrid))) + list(range(i0 - 1, -1, -1)):
        if idx == i0 - 1:
            g = g0
        n = ngrid[idx]
        if n <= 0:
            S[idx], V[idx] = 0.0, 0.0
            continue
        st = snm_state(p, float(n), 0.0, g)
        g = (st["W"], st["Phi"], st["A0"])
        if idx == i0:
            g0 = g
        S[idx] = st["M"] - p.M_N
        V[idx] = p.g_omega * st["A0"]
    return S, V


# ---------------------------------------------------------------- ground-state (Lee-Wick-type) check on a 2-D field grid
def _kin(nspec_nat, M):
    """deg=2 Fermi sea energy density (vectorised in M >= 0)."""
    if nspec_nat <= 0:
        return np.zeros_like(M)
    k = (3.0 * math.pi ** 2 * nspec_nat) ** (1.0 / 3.0)
    Mm = np.maximum(M, 1e-9)
    E = np.sqrt(k * k + Mm * Mm)
    return 2.0 / (16.0 * math.pi ** 2) * (k * E * (2 * k * k + Mm * Mm) - Mm ** 4 * np.arcsinh(k / Mm))


def _vector_value(p, W, n_nat, n3_nat):
    """Stationary value F* of the vector sector (A0, rho0) for given W (vectorised over W)."""
    W = np.asarray(W, float)
    A0 = p.g_omega * n_nat / (p.q_phi ** 2 * W ** 2)  # start (linear)
    c = 2.0 * p.Lambda_v * p.g_omega ** 2 * p.g_rho ** 2
    for _ in range(200):
        rho0 = 0.5 * p.g_rho * n3_nat / (p.m_rho ** 2 + c * A0 ** 2)
        G = (p.q_phi ** 2 * W ** 2 + p.zeta_g * p.q_phi ** 4 * A0 ** 2 + c * rho0 ** 2) * A0 - p.g_omega * n_nat
        dG = p.q_phi ** 2 * W ** 2 + 3 * p.zeta_g * p.q_phi ** 4 * A0 ** 2 + c * rho0 ** 2
        A0n = np.maximum(A0 - G / dG, 0.3 * A0)
        if np.max(np.abs(A0n - A0) / np.maximum(A0, 1e-12)) < 1e-14:
            A0 = A0n
            break
        A0 = A0n
    rho0 = 0.5 * p.g_rho * n3_nat / (p.m_rho ** 2 + c * A0 ** 2)
    F = 0.5 * p.q_phi ** 2 * W ** 2 * A0 ** 2 + 0.75 * p.zeta_g * p.q_phi ** 4 * A0 ** 4 + 0.5 * p.m_rho ** 2 * rho0 ** 2 + 1.5 * c * A0 ** 2 * rho0 ** 2
    return F, A0


def energy_grid(p, n_p_nat, n_n_nat, W, Phi):
    n_nat = n_p_nat + n_n_nat
    n3 = n_p_nat - n_n_nat
    F, _ = _vector_value(p, W, n_nat, n3)
    WW, PP = np.meshgrid(W, Phi, indexing="ij")
    M = p.g_W * WW - PP
    E = _kin(n_p_nat, M) + _kin(n_n_nat, M) + 0.25 * p.lam_W * (WW ** 2 - p.W0 ** 2) ** 2 + law2.U_ch_from_phi(PP, p) + F[:, None]
    E = np.where(M >= 0.0, E, np.inf)
    return E


def ground_state_check(p, n_p_nat, n_n_nat, tracked):
    E_tr = tracked["eps"]
    W = np.linspace(0.02 * p.W0, 1.6 * p.W0, 321)
    Phi = np.linspace(-300.0, 1.2 * p.M_N, 481)
    E = energy_grid(p, n_p_nat, n_n_nat, W, Phi)
    i, j = np.unravel_index(np.argmin(E), E.shape)
    # local refinement from the grid minimum (Nelder-Mead on (W, Phi))
    def f(x):
        Wv, Ph = x
        if Wv <= 0 or p.g_W * Wv - Ph < 0:
            return 1e30
        return float(energy_grid(p, n_p_nat, n_n_nat, np.array([Wv]), np.array([Ph]))[0, 0])
    r = minimize(f, [W[i], Phi[j]], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-6 * abs(E_tr), "maxiter": 4000})
    E_min = min(r.fun, float(E[i, j]))
    # consistency: the grid functional evaluated at the tracked fields must equal the tracked eps
    E_at_tr = f([tracked["W"], tracked["Phi"]])
    tol = 1e-7 * abs(E_tr) + 1e-6
    return {"E_tracked": E_tr, "E_functional_at_tracked": E_at_tr, "functional_consistency_rel": abs(E_at_tr - E_tr) / abs(E_tr),
            "E_global_min_grid_refined": E_min, "W_at_min": float(r.x[0]), "M_at_min": float(p.g_W * r.x[0] - r.x[1]),
            "M_tracked": tracked["M"], "tracked_is_global_min": bool(E_tr <= E_min + tol), "dE_rel": (E_min - E_tr) / abs(E_tr)}


# ---------------------------------------------------------------- blind observables from an EOS
def blind_block(eos, label):
    br, log, tov = HL.branch_logged(eos, None, HL.P_SURF, masses=(1.0, 1.338185, 1.36, 1.4, 1.6, 1.8, 2.0))
    out = {"M_max": br["M_max"], "R_of_M": br["R_of_M"], "Lambda_of_M": br["Lambda_of_M"]}
    Pc, M1, R1 = HL.pc_for_mass(eos, br, log, M_J0737A, tov, tol=2e-5)
    rs = HL.rotating_star(eos, Pc, [44.054])  # J0737-3039A spin 44.05 Hz (22.7 ms)
    Ms, Rs = rs["M_static"], rs["R_static"]
    I_cgs = rs["I_over_MR2"] * (Ms * MSUN_G) * (Rs * 1e5) ** 2
    # validation: Yagi-Yunes 2013 I-Love fit at the same star (Lambda by a direct TOV solve)
    Mt, Rt, k2t, Lt = FB.solve_tov_tidal(eos, Pc, **tov)
    x = math.log(Lt)
    Ibar_YY = math.exp(1.47 + 0.0817 * x + 0.0149 * x ** 2 + 2.87e-4 * x ** 3 - 3.64e-5 * x ** 4)
    M_cm = Ms * MSUN_G * G_CGS / C_CGS ** 2
    I_YY = Ibar_YY * M_cm ** 3 * C_CGS ** 2 / G_CGS
    beta = Ms * 1.4766250 / Rs
    I_LS = 0.237 * (Ms * MSUN_G) * (Rs * 1e5) ** 2 * (1 + 4.2 * Ms / Rs + 90 * (Ms / Rs) ** 4)  # Lattimer-Schutz 2005 (M in Msun, R in km)
    out["J0737A"] = {"M": Ms, "R_km": Rs, "Lambda": Lt, "I_over_MR2": rs["I_over_MR2"], "I_1e45_gcm2": I_cgs / 1e45,
                     "I_YagiYunes_1e45": I_YY / 1e45, "rel_dev_vs_YagiYunes": I_cgs / I_YY - 1.0,
                     "I_LattimerSchutz_1e45": I_LS / 1e45, "rel_dev_vs_LS": I_cgs / I_LS - 1.0, "compactness": beta}
    L136 = br["Lambda_of_M"].get("1.36")
    out["Lambda_tilde_1p36_equal"] = L136
    return out


def eos_rmf(name):
    m = HL.build_rmf(name)
    sat = m.saturation()
    tab = m.build_table(0.1, 12.0, 250)
    eos, info = FB.build_eos({"n_fm3": tab["n_fm3"], "eps": tab["eps"], "P_cons": tab["P_cons"], "P_author": tab["P_cons"],
                              "x": tab["n_fm3"] / sat["n0"]}, crust="sly", match="eps", pressure="consistent")
    return eos


def main():
    res = {"script": str(Path(__file__).name), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    p, prov = bridge8()
    res["bridge8_provenance"] = prov
    vac = law2.check_global_vacuum_stability(p)
    res["vacuum"] = {"no_false_vacuum_or_runaway": vac["no_false_vacuum_or_runaway"], "U_W0_MeV4": law2.U_W(0.0, p)}
    tab = beta_table(p)
    res["table"] = {"n_points": int(len(tab["n_fm3"])), "gibbs_rel_max_spline": tab["gibbs_rel_max_spline"], "hvh_rel_max": tab["hvh_rel_max"],
                    "x_range": [float(tab["x"][0]), float(tab["x"][-1])]}
    nuc = nuclear_terms(p)
    res["nuclear"] = nuc
    Sg, Vg = snm_fields(p, HL.N_GRID)
    save(res)
    print("table+nuclear done", time.time() - T0, flush=True)

    # ground state on the tracked branch: SNM at the declared x, PNM/SNM at 0.10, beta rows from 0.5 n0 upwards (every 6th)
    gs = {"snm": {}, "beta": [], "pnm_0p10": None}
    for x in HL.GS_X_SNM:
        nn = x * p.n0_fm3 * HC3
        st = law2.solve_zero_t_state(p, 0.5 * nn, 0.5 * nn)
        gs["snm"][str(x)] = ground_state_check(p, 0.5 * nn, 0.5 * nn, st)
    st = law2.solve_zero_t_state(p, 0.0, 0.10 * HC3)
    gs["pnm_0p10"] = ground_state_check(p, 0.0, 0.10 * HC3, st)
    res["ground_state_partial"] = gs
    save(res)
    print("gs snm done", time.time() - T0, flush=True)

    # held-out joint verdict
    ev = HL.evaluate_table(tab["n_fm3"], tab["eps"], tab["P"], S2_0p10=nuc["S2_0p10_numeric"], EPNM_0p10=nuc["EPNM_0p10"],
                           fields=(HL.N_GRID, Sg, Vg), n0_fm3=p.n0_fm3, rotation=True, ground_state_valid=None,
                           vacuum_ok=bool(vac["no_false_vacuum_or_runaway"]), vacuum_applicable=True, label="NVG-Bridge8")
    nc = ev["stars"]["n_c_Mmax_fm3"]
    for r in tab["rows"][::6]:
        if 0.5 * p.n0_fm3 <= r["n_fm3"] <= nc * 1.0001:
            nn = r["n_fm3"] * HC3
            st = law2.solve_zero_t_state(p, r["x_p"] * nn, (1 - r["x_p"]) * nn, (r["W_MeV"], r["Phi_s_MeV"], r["A0_MeV"]))
            c = ground_state_check(p, r["x_p"] * nn, (1 - r["x_p"]) * nn, st)
            c["n_fm3"] = r["n_fm3"]
            gs["beta"].append(c)
    G_ok = bool(all(v["tracked_is_global_min"] for v in gs["snm"].values()) and gs["pnm_0p10"]["tracked_is_global_min"]
                and all(v["tracked_is_global_min"] for v in gs["beta"]))
    ev["joint_verdict"] = HL.joint_verdict(ev, G_ok, bool(vac["no_false_vacuum_or_runaway"]), vacuum_applicable=True)
    res["ground_state"] = {"valid": G_ok, "n_beta_checked": len(gs["beta"]),
                           "max_functional_consistency_rel": max([v["functional_consistency_rel"] for v in gs["snm"].values()] +
                                                                 [v["functional_consistency_rel"] for v in gs["beta"]] + [gs["pnm_0p10"]["functional_consistency_rel"]]),
                           "min_dE_rel": min([v["dE_rel"] for v in gs["snm"].values()] + [v["dE_rel"] for v in gs["beta"]] + [gs["pnm_0p10"]["dE_rel"]])}
    res["heldout_eval"] = ev
    res["summary_row"] = HL.summary_row("NVG-Bridge8", ev)
    save(res)
    print("heldout done", time.time() - T0, flush=True)

    # validation: the producer reproduces its stored TW99 row
    tw = HL.evaluate_model("TW99")
    res["validation_TW99"] = {k: HL.summary_row("TW99", tw)[k] for k in ("chi2", "z_PIT_J0614", "split_16O_1p_LDA", "M_max")}
    res["validation_TW99"]["stored"] = HL.SESSION_REFERENCE["TW99"]
    save(res)
    print("TW99 validation done", time.time() - T0, flush=True)

    # C2 blind observables
    eos_b8, info = FB.build_eos({"n_fm3": tab["n_fm3"], "eps": tab["eps"], "P_cons": tab["P"], "P_author": tab["P"], "x": tab["x"]},
                                crust="sly", match="eps", pressure="consistent")
    blind = {"NVG-Bridge8": blind_block(eos_b8, "NVG-Bridge8")}
    blind["NVG-Bridge8"]["K_sym"] = nuc["K_sym"]
    save({**res, "blind": blind})
    for name in ("TW99", "DD-ME2", "FSUGold", "NL3"):
        blind[name] = blind_block(eos_rmf(name), name)
        save({**res, "blind": blind})
        print(name, "blind done", time.time() - T0, flush=True)
    # NVG single-field island member (session class)
    pm = HL.NVG_MEMBERS["NVG_island_y0.84_a5min"]
    sm = FB.scalar_model(pm, pm["scalar"])
    jet = sm["jet"]
    iso = FB.isovector(jet, pm["J"], pm["L"], pm["form"])
    t2 = FB.build_beta_table(jet, iso, FB.x_grid(HL.SETTINGS), rearrangement=True, global_check=True)
    eos_is, _ = FB.build_eos(t2, crust="sly", match="eps", pressure="consistent")
    blind["NVG_island_y0.84"] = blind_block(eos_is, "NVG_island")
    res["blind"] = blind
    res["wall_s"] = time.time() - T0
    save(res)
    print("all done", res["wall_s"], flush=True)


if __name__ == "__main__":
    main()
