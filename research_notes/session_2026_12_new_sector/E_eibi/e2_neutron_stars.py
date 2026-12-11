#!/usr/bin/env python3
"""E_eibi step 2 (C8): EiBI neutron stars with kappa fixed by rho_c = U_W(0), kappa < 0 (bouncing sign),
through the pre-registered 8-term joint likelihood of verification/nvg_heldout_joint_likelihood_audit.py.

Method (exact, Delsate & Steinhoff 2012): EiBI + perfect fluid == GR for the auxiliary metric q with an apparent
barotropic perfect fluid
    rho_q = rho_c (tau - 1) + tau (rho + 3p)/2,   p_q = -rho_c (tau - 1) + tau (rho - p)/2      (kappa = -1/rho_c)
    tau = [(1 - rho/rho_c)(1 + p/rho_c)^3]^(-1/2),   g_mn = q_ma tau (delta - k T)^a_n.
Outside the star g = q (vacuum), so M, the exterior quadrupole/Love number and frame dragging computed in q are
those of g; the physical circumferential radius at the surface differs from the q one by sqrt(tau (1 + p/rho_c))
- 1 ~ rho_surf/rho_c (reported).  The full SLy-crust + core EOS of the producer (FB.build_eos, eps-continuity
match) is mapped, then the producer's star_block (TOV + Hinderer + Hartle-Thorne) and likelihood_block are called
unchanged on the mapped EOS.  The host EOS and the likelihood are not modified.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

VER = Path("/home/user/vmf/verification")
sys.path.insert(0, str(VER))
import nvg_heldout_joint_likelihood_audit as JL  # noqa: E402
import nvg_forward_band_propagation_audit as FB  # noqa: E402

OUT = Path(__file__).with_suffix(".json")
HBARC = 197.3269804
RHO_C_MEVFM3 = 1.4292e11 / HBARC ** 3          # 18601 MeV/fm^3


class ApparentEOS:
    """q-frame (apparent) EOS of a physical EOS object under EiBI with kappa = sign/rho_c."""

    def __init__(self, phys, rho_c=RHO_C_MEVFM3, sign=-1, P_lo=1e-13, n_grid=40000):
        self.phys, self.rho_c, self.sign = phys, float(rho_c), int(sign)
        P = np.logspace(math.log10(P_lo), math.log10(phys.p_max), n_grid)
        P[-1] = phys.p_max
        rows = np.array([self.map(p) for p in P])
        self.P_phys = P
        self.pq = rows[:, 1]
        self.rq = rows[:, 0]
        if not np.all(self.pq > 0):
            raise ValueError(f"apparent pressure <= 0 at P = {P[np.argmin(self.pq)]}")
        self.monotone = bool(np.all(np.diff(self.pq) > 0))
        if not self.monotone:
            raise ValueError("p_q(P) not monotone")
        self.lnpq = np.log(self.pq)
        self.lnP = np.log(P)
        self.p_max = float(self.pq[-1])
        self.p_min_q = float(self.pq[0])
        self.jumps = []
        cq2 = np.diff(self.pq) / np.diff(self.rq)
        self.cq2_seg, self.pq_seg_hi = cq2, self.pq[1:]

    def tau_m1(self, e, P):
        s = self.sign
        # tau = [(1 + s e/rc)(1 - s P/rc)^3]^(-1/2)
        return math.expm1(-0.5 * (math.log1p(s * e / self.rho_c) + 3.0 * math.log1p(-s * P / self.rho_c)))

    def map(self, P, with_deriv=False):
        e, dedp = self.phys.eps_dedp(P)
        rc, s = self.rho_c, self.sign
        tm1 = self.tau_m1(e, P)
        tau = 1.0 + tm1
        k = s / rc
        # rho_q = (1 - tau)/k + tau (e + 3P)/2 ; p_q = (tau - 1)/k + tau (e - P)/2
        rq = -tm1 / k + tau * (e + 3 * P) / 2
        pq = tm1 / k + tau * (e - P) / 2
        if not with_deriv:
            return rq, pq
        dlnt = -0.5 * (s * dedp / (rc + s * e) - 3.0 * s / (rc - s * P))
        dt = tau * dlnt
        drq = -dt / k + dt * (e + 3 * P) / 2 + tau * (dedp + 3) / 2
        dpq = dt / k + dt * (e - P) / 2 + tau * (dedp - 1) / 2
        return rq, pq, drq, dpq, e, tau

    def P_of_pq(self, pq):
        lp = math.log(pq)
        P = math.exp(float(np.interp(lp, self.lnpq, self.lnP)))
        for _ in range(3):
            rq, p1, drq, dpq, e, tau = self.map(P, True)
            dP = (pq - p1) / dpq
            P = min(max(P + dP, 1e-300), self.phys.p_max)
            if abs(dP) < 1e-13 * P:
                break
        return P

    def eps_dedp(self, pq):
        if pq > self.p_max * (1 + 1e-12):
            raise ValueError(f"P_q={pq} above table p_max={self.p_max}")
        if pq <= 0.0:
            return 0.0, 1.0
        if pq < self.p_min_q:
            # below the tabulated range: GR to accuracy rho/rho_c < 1e-12
            return self.phys.eps_dedp(pq)
        P = self.P_of_pq(pq)
        rq, p1, drq, dpq, e, tau = self.map(P, True)
        return rq, drq / dpq

    def n_of_P(self, pq):
        return self.phys.n_of_P(self.P_of_pq(pq))

    def max_cs2_below(self, pq):
        """physical c_s^2 (same convention as the producer) at the physical pressure."""
        return self.phys.max_cs2_below(self.P_of_pq(pq))

    def max_cq2_below(self, pq):
        m = self.pq_seg_hi <= pq
        return float(self.cq2_seg[m].max()), float(self.cq2_seg[m].min())


def hydrostatic_check(app, Pc_q, n_pts=12):
    """Physical equilibrium dP/dr = -(e + P) dPhi_g/dr, Phi_g = Phi_q + 0.5 ln[tau (1 + s e/rho_c)] along the q solution."""
    K, MS = JL.K_CONV, JL.M_SUN_KM
    r, Y = JL.background_pass(app, Pc_q)
    m, Pq, nu = Y[0], Y[1], Y[2]
    rows = []
    idx = np.linspace(5, len(r) - 5, n_pts).astype(int)
    Pphys = np.array([app.P_of_pq(p) for p in Pq])
    e = np.array([app.phys.eps_dedp(p)[0] for p in Pphys])
    tau = np.array([1 + app.tau_m1(ee, pp) for ee, pp in zip(e, Pphys)])
    Phi_g = 0.5 * nu + 0.5 * np.log(tau * (1 + app.sign * e / app.rho_c))
    dPdr = np.gradient(Pphys, r)
    dPhidr = np.gradient(Phi_g, r)
    for i in idx:
        lhs = dPdr[i]
        rhs = -(e[i] + Pphys[i]) * dPhidr[i]
        rows.append({"r_km": float(r[i]), "P_phys": float(Pphys[i]), "rel_residual": float((lhs - rhs) / max(abs(lhs), 1e-300))})
    # the same with the GR Phi_q only (shows the EiBI term matters)
    dPhiq = np.gradient(0.5 * nu, r)
    rows_q = [float((dPdr[i] + (e[i] + Pphys[i]) * dPhiq[i]) / abs(dPdr[i])) for i in idx if Pphys[i] > 1.0]
    R = r[-1]
    surf_corr = math.sqrt(tau[-1] * (1 - app.sign * Pphys[-1] / app.rho_c)) - 1
    inner = [x for x in rows if x["P_phys"] > 1.0]
    return {"rows": rows, "max_abs_rel_residual": max(abs(x["rel_residual"]) for x in inner),
            "note": "max over points with P_phys > 1 MeV/fm^3; near-surface rows are limited by finite differences of the adaptive grid (the same size with Phi_q only)",
            "same_with_Phi_q_only_rel": rows_q, "R_q_km": float(R), "M_Msun": float(m[-1]),
            "surface_radius_correction_rel": float(surf_corr)}


def run_model(label, tab, nuc, rho_c, sign, rotation=True):
    t0 = time.time()
    eos, info = FB.build_eos(tab, crust="sly", match="eps", pressure="consistent")
    if rho_c is None:
        use = eos
    else:
        use = ApparentEOS(eos, rho_c=rho_c, sign=sign)
    stars = JL.star_block(use, rotation=rotation)
    rec = {"label": label, "rho_c_MeVfm3": rho_c, "sign_kappa": sign, "crust_match_P_m": info.get("P_m")}
    if stars["status"] != "ok":
        rec["status"] = "no_branch"
        return rec
    br, _, _ = JL.branch_logged(use, masses=(1.4, 2.0))
    lik = JL.likelihood_block(stars, nuc)
    pr = lik["primary_rotation"]
    rec.update(status="ok", M_max=stars["M_max"], R_at_Mmax=stars["R_at_Mmax"], Pc_Mmax=stars["M_max_Pc"],
               n_c_Mmax_fm3=stars["n_c_Mmax_fm3"], R_1p4=br["R_of_M"].get("1.4"), R_2p0=br["R_of_M"].get("2.0"),
               Lambda_1p4=br["Lambda_of_M"].get("1.4"), R_of_M=stars["R_of_M"], Lambda_of_M=stars["Lambda_of_M"],
               max_cs2_phys_stellar_branch=stars["max_cs2_stellar_branch"],
               chi2=pr["chi2"], p_chi2_nu8=pr["p_chi2_nu"], p_MC=pr["p_replicated_MC"], z_PIT=pr["z_PIT"],
               max_abs_z_PIT=pr["max_abs_z_PIT"], chi2_terms=pr["chi2_terms"], predictions=pr["predictions"],
               flags=pr["flags"], passes_S=pr["passes_S"], box=pr["box"],
               no_J0614=lik["sensitivity_no_J0614"]["chi2"], static_chi2=lik["secondary_static"]["chi2"],
               static_passes_S=lik["secondary_static"]["passes_S"], declared_8_term=lik["declared_8_term_statistic"])
    if rho_c is not None:
        pc = stars["M_max_Pc"]
        e_c = use.eps_dedp(pc)[0]
        P_phys_c = use.P_of_pq(pc)
        e_phys_c = eos.eps_dedp(P_phys_c)[0]
        rec["centre_Mmax"] = {"P_q": pc, "P_phys": P_phys_c, "eps_phys": e_phys_c, "eps_q": e_c, "x=eps/rho_c": e_phys_c / use.rho_c}
        rec["cq2_range_stellar_branch"] = use.max_cq2_below(pc)
        rec["hydrostatic_check_Mmax"] = hydrostatic_check(use, pc)
        rec["hydrostatic_check_1.4"] = hydrostatic_check(use, JL.pc_for_mass(use, *JL.branch_logged(use)[:2], 1.4, JL.branch_logged(use)[2])[0])
    rec["wall_s"] = time.time() - t0
    return rec


def tw99_inputs():
    m = JL.build_rmf("TW99")
    sat = m.saturation()
    tab = m.build_table(0.1, 12.0, 250)
    return tab, {"S2_0p10": sat["S2_0p10"], "EPNM_0p10": sat["EPNM_0p10"]}


def bridge8_inputs(J=31.0, L=60.0):
    import nvg_unified_calibration_envelope_probe as env
    import nvg_two_condensate_unified_audit as b2
    orig = env.FIXED_J_MEV
    try:
        env.FIXED_J_MEV = J
        p = env.calibrate_envelope_point(0.16, 0.62, L, zeta_rmf=0.0165)
    finally:
        env.FIXED_J_MEV = orig
    xs = np.logspace(math.log10(0.1), math.log10(12.0), 220)
    rows = [b2.solve_beta_point(p, float(x * 0.16)) for x in xs]
    n = np.array([r["n_fm3"] for r in rows]); e = np.array([r["eps_MeV_fm3"] for r in rows]); P = np.array([r["P_MeV_fm3"] for r in rows])
    tab = {"n_fm3": n, "eps": e, "P_cons": P, "P_author": P, "x": n / 0.16}
    s2 = float(b2.symmetry_energy_at_density(p, 0.10)["S_total_MeV"])
    n10 = 0.10 * p.hbar_c ** 3
    st = b2.solve_zero_t_state(p, n10, 0.0)
    epnm = float(st["eps"]) / n10 - p.M_N
    return tab, {"S2_0p10": s2, "EPNM_0p10": epnm}


def main():
    which = sys.argv[1:] or ["TW99", "Bridge8", "Bridge8_Soft"]
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    out["rho_c_MeV_fm3"] = RHO_C_MEVFM3
    for name in which:
        if name == "TW99":
            tab, nuc = tw99_inputs()
        elif name == "Bridge8":
            tab, nuc = bridge8_inputs(31.0, 60.0)
        elif name == "Bridge8_Soft":
            tab, nuc = bridge8_inputs(31.5, 48.0)
        else:
            raise SystemExit(name)
        res = {"nuclear": nuc}
        res["GR"] = run_model(name + "_GR", tab, nuc, None, 0)
        res["GR_via_map_rho_c_1e30"] = run_model(name + "_map_k0", tab, nuc, 1e30, -1, rotation=True)
        res["EiBI_kappa_neg"] = run_model(name + "_EiBI", tab, nuc, RHO_C_MEVFM3, -1)
        res["EiBI_kappa_pos_info_only"] = run_model(name + "_EiBI_pos", tab, nuc, RHO_C_MEVFM3, +1)
        out[name] = res
        OUT.write_text(json.dumps(out, indent=1, default=float))
        for k in ("GR", "GR_via_map_rho_c_1e30", "EiBI_kappa_neg", "EiBI_kappa_pos_info_only"):
            r = res[k]
            print(name, k, {q: r.get(q) for q in ("M_max", "R_1p4", "R_2p0", "Lambda_1p4", "chi2", "p_chi2_nu8", "max_abs_z_PIT", "passes_S", "no_J0614", "static_chi2")}, flush=True)
            if "z_PIT" in r:
                print("   z_PIT", r["z_PIT"], "pred", r["predictions"])
            if "hydrostatic_check_Mmax" in r:
                print("   hydro", r["hydrostatic_check_Mmax"]["max_abs_rel_residual"], r["hydrostatic_check_1.4"]["max_abs_rel_residual"],
                      "Phi_q-only", max(abs(v) for v in r["hydrostatic_check_Mmax"]["same_with_Phi_q_only_rel"]),
                      "centre", r["centre_Mmax"], "cq2", r["cq2_range_stellar_branch"], "surf", r["hydrostatic_check_Mmax"]["surface_radius_correction_rel"])


if __name__ == "__main__":
    main()
