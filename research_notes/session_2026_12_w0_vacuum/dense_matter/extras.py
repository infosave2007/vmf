#!/usr/bin/env python3
"""Thresholds ('minimal parameter' statements) for direction 2.

1. Negative-control one-component model (vector mass frozen, NOT the action), beta equilibrium, U_MS(E_vac):
   E_vac^(1/4) at which the fixed-n switch to the W = 0 global minimum happens at n = 5.94 n0 (centre of the
   Bridge8 2.097 Msun star) -- the largest dilaton scale for which a W = 0 phase could appear inside NVG stars.
2. Brief's bag EOS (massless nucleons + leptons, beta): B^(1/4) below which W = 0 matter is absolutely stable
   (E/A(p = 0) < 930 MeV) -- then ordinary matter would convert and every compact star would be a bag star.
3. Same EOS: B^(1/4) at which the Maxwell transition with Bridge8 sits exactly at the centre of the hadronic
   maximum-mass star (p_t = P_c(M_max)).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

import dm_core as D

HERE = Path(__file__).resolve().parent


def n_star_beta(e14, gom=D.G_OMEGA_ORIG, q=D.Q_PHI):
    D.EVAC["MSx"] = e14 ** 4
    m = D.OneComp(g_omega=gom, q_phi=q, pot="MSx", vec="nc")
    def yg(x):
        return D.scan_fixed_n(m, "beta", x * D.N0)["y_glob"]
    a, b = 0.5, 400.0
    if yg(a) <= 0.1:
        return a
    for _ in range(45):
        c = math.sqrt(a * b)
        if yg(c) > 0.1:
            a = c
        else:
            b = c
    return math.sqrt(a * b)


def main():
    out = {}
    tov = json.loads((HERE / "partial_tov.json").read_text())
    x_c = 5.94  # n_c(M_max)/n0 of Bridge8 (Paper 2: 0.951 fm^-3)
    p8 = D.bridge8_params()
    for lab, gom, q in (("orig_g10.12", D.G_OMEGA_ORIG, D.Q_PHI), ("bridge8_g12.2076", p8.g_omega, p8.q_phi)):
        f = lambda e: n_star_beta(e, gom, q) - x_c
        e_thr = brentq(f, 200.0, 400.0, xtol=0.05)
        out[f"nc_one_component_beta_Evac14_for_n_star_eq_{x_c}n0_{lab}"] = {"E_vac_quarter_MeV": e_thr,
                                                                             "n_star_at_250MeV_over_n0": n_star_beta(250.0, gom, q),
                                                                             "n_star_at_300MeV_over_n0": n_star_beta(300.0, gom, q)}
        print(lab, out[f"nc_one_component_beta_Evac14_for_n_star_eq_{x_c}n0_{lab}"], flush=True)
    # 2. absolute stability of the massless bag (beta): E/A(p=0) = mu_n(p=0) scales as B^(1/4)
    e250 = D.bag_beta_of_mu(brentq(lambda mu: D.bag_beta_of_mu(mu, 250.0 ** 4)["p"], 10, 1e4), 250.0 ** 4)
    EA250 = e250["eps"] / e250["n"]
    out["bag_beta_absolute_stability_B14_MeV"] = 250.0 * 930.0 / EA250
    out["bag_snm_absolute_stability_B14_MeV"] = 250.0 * 930.0 / ((6 * D.PI2 * 250.0 ** 4) ** 0.25)
    # bag star M_max at that B (Witten scaling from the quartic pure bag star)
    pb = tov["pure_bag_stars"]["quartic|beta_massless"]
    out["bag_star_M_max_at_absolute_stability_threshold_Msun"] = pb["M_max"] * (D.B_QUARTIC ** 0.25 / out["bag_beta_absolute_stability_B14_MeV"]) ** 2
    # 3. B at which p_t = P_c(M_max) of Bridge8, using the hadronic table mu(P)
    import run_dense_matter as RD
    tab, eos_h, info = RD.hadronic_bridge8(p8)
    PcM = tov["V5_bridge8_reproduction"]["P_c_Mmax_MeV_fm3"]
    sel = tab["P_cons"] > 0
    mu_c = float(np.interp(PcM, tab["P_cons"][sel], tab["mu"][sel]))
    # bag p(mu_c) = PcM  ->  solve for B: p_bag(mu; B) = p_bag(mu; 0) - B
    p0 = D.bag_beta_of_mu(mu_c, 0.0)["p"] / D.HC3
    B_star = (p0 - PcM) * D.HC3
    out["bag_B14_for_transition_at_Bridge8_Mmax_centre_MeV"] = B_star ** 0.25
    out["mu_n_at_Bridge8_Mmax_centre_MeV"] = mu_c
    (HERE / "partial_extras.json").write_text(json.dumps(out, indent=1, default=float))
    print(out, flush=True)


if __name__ == "__main__":
    main()
