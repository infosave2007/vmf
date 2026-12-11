#!/usr/bin/env python3
"""E_eibi step 3: C2 (dust collapse and the vacuum junction), C4 (dust/matter gradient instability, surface
singularities), C3 (Sun, white dwarfs) for EiBI with kappa = -1/rho_c (8 pi G = c = 1 inside formulas).

1. Homogeneous marginally bound dust interior = EiBI flat dust FLRW (e1): bounce at rho_c, K = 192/ell^4.
   Junction: the outermost dust particle of a sharp-edged ball sits in vacuum (g = q, Schwarzschild, Birkhoff)
   and must move on a radial geodesic, Rdot^2 = 2M/R.  The interior gives Rdot^2 = H^2(rho) R^2.  The 'effective
   mass' M_eff = H^2 R^3/2 would have to equal the constant M; its ratio M_eff/M = H^2_EiBI/H^2_GR is tabulated.
   In addition g_tt jumps at a sharp edge by the factor tau (1 - x) = sqrt(1 - x) and the q-frame Israel condition
   needs p_q = 0 at the edge while p_q < 0 inside.
2. Apparent sound speed of dust c_q^2 = dp_q/drho_q (exact, 40 digits): negative for every x > 0 ->
   Hadamard ill-posed inhomogeneous dust collapse; growth rate Gamma(k) = k c |c_q|.
3. Outermost particle (rho -> 0, exact GR neighbourhood): proper time from r_s to R = 0 and K = 48 M^2/R^6.
4. Surface singularity (Pani & Sotiriou 2012): physical curvature correction near a polytropic surface
   delta R ~ (1/4) rho_E''/rho_c (from Phi_g = Phi_q + (1/4)(rho/rho_c) c^2), compared with the GR tidal
   curvature 2GM/(c^2 R^3); SLy outer crust (Gamma = 1.58425) and a cold WD (Gamma = 5/3).
5. Sun / white dwarf interior: delta Phi / Phi.
"""
import json
import math
from pathlib import Path

import mpmath as mp

OUT = Path(__file__).with_suffix(".json")
G, C = 6.67430e-11, 299792458.0
MSUN = 1.98892e30
RHO_C_KG = 3.3159088575689007e19        # rho_c / c^2 (e1)
ELL_M = 2201.7
KAPPA_A = C ** 2 / RHO_C_KG             # m^5 kg^-1 s^-2 (Banados-Ferreira / Avelino convention)


def fluid_mp(x, w):
    k = mp.mpf(-1); p = w * x
    A, B = 1 + k * x, 1 - k * p
    tau = (A * B ** 3) ** mp.mpf(-0.5)
    rq = (1 - tau) / k + tau * (x + 3 * p) / 2
    pq = (tau - 1) / k + tau * (x - p) / 2
    return tau, rq, pq


def H2_mp(x, w):
    k = mp.mpf(-1); p = w * x
    tau, rq, pq = fluid_mp(x, w)
    U = (1 - k * p) ** 1.5 / mp.sqrt(1 + k * x)
    dlnX = -3 * (x + p) * (k / (1 + k * x) - k * w / (1 - k * p))
    return U * (rq / 3) / (1 + dlnX / 4) ** 2


def cq2(x, w=0):
    with mp.workdps(40):
        x = mp.mpf(x); w = mp.mpf(w)
        return float(mp.diff(lambda t: fluid_mp(t, w)[2], x) / mp.diff(lambda t: fluid_mp(t, w)[1], x))


def main():
    out = {"kappa_A_m5_kg-1_s-2": KAPPA_A, "kappa_geom_m2": ELL_M ** 2 / 3}
    # 1. junction mismatch
    rows = []
    with mp.workdps(30):
        for x in (1e-6, 1e-3, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.999999):
            x_ = mp.mpf(x)
            ratio = H2_mp(x_, 0) / (x_ / 3)
            tau, rq, pq = fluid_mp(x_, 0)
            rows.append({"x": x, "M_eff_over_M": float(ratio), "p_q_over_rho_c": float(pq), "rho_q_over_rho_c": float(rq),
                         "gtt_jump_factor_sqrt(1-x)": float(mp.sqrt(1 - x_))})
    out["junction_sharp_edge"] = rows
    # 2. dust apparent sound speed
    out["dust_cq2"] = [{"x": x, "cq2": cq2(x), "cq2_over_x": cq2(x) / x} for x in (1e-12, 1e-6, 1e-3, 0.01, 0.1, 0.5, 0.9)]
    # growth: modes of wavelength lam at x for t ~ ell/c (bounce time scale) and at x = 0.01 over a free-fall time
    gr = {}
    for lam in (1e3, 1.0, 1e-3, 1e-15):
        for x in (1e-3, 0.1, 0.5):
            gam = 2 * math.pi / lam * C * math.sqrt(-cq2(x))
            gr[f"lam={lam}m,x={x}"] = {"Gamma_s^-1": gam, "efolds_per_ell_over_c": gam * ELL_M / C}
    out["dust_gradient_growth"] = gr
    # 3. outermost particle: marginally bound geodesic from r_s to 0: tau = (2/3) r_s / c
    edge = {}
    for M in (3.0, 10.0, 1e6):
        rs = 2 * G * M * MSUN / C ** 2
        edge[str(M)] = {"r_s_m": rs, "proper_time_rs_to_0_s": 2.0 / 3.0 * rs / C,
                        "K_at_R=ell_m-4": 12 * rs ** 2 / ELL_M ** 6, "K_at_R=1m_m-4": 12 * rs ** 2 / 1.0,
                        "K_bounce_interior_192/ell^4": 192 / ELL_M ** 4}
    out["edge_particle"] = edge
    # 4. surface singularity: SLy piece 0 (cgs, c = 1 rest-mass density), and cold WD n = 3/2
    K0, G0 = 6.80110e-9, 1.58425          # P[dyn/cm^2]/c^2 = K rho^Gamma in Read et al. units (rho in g/cm^3, P in g/cm^3)
    surf = {}
    for name, (K, Gam, M, R) in {"NS_SLy_outer_crust_1.4Msun_R12km": (K0, G0, 1.4, 1.2e6),
                                 "WD_cold_nonrel_Gamma5/3_0.6Msun_R8700km": (None, 5.0 / 3.0, 0.6, 8.7e8)}.items():
        g_s = 6.67430e-8 * M * MSUN * 1e3 / R ** 2
        if K is None:
            # non-relativistic electron degeneracy, mu_e = 2: P = 1.0036e13 (rho/mu_e)^(5/3) dyn/cm^2
            Kc = 1.0036e13 / 2 ** (5 / 3) / (2.99792458e10) ** 2      # P/c^2 in g/cm^3 units
        else:
            Kc = K
        # hydrostatic near surface: d P/dd = rho g_s/c^2 (P/c^2 units) -> rho(d) = [(Gam-1) g_s d/(Kc Gam c^2)]^(1/(Gam-1))
        c2 = (2.99792458e10) ** 2
        n = 1.0 / (Gam - 1)
        A = ((Gam - 1) * g_s / (Kc * Gam * c2)) ** n             # rho = A d^n  [g/cm^3, d in cm]
        rho_c_cgs = RHO_C_KG * 1e-3
        GR_tidal = 2 * 6.67430e-8 * M * MSUN * 1e3 / (c2 * R ** 3)   # cm^-2
        tab = []
        for d in (1e5, 1e2, 1.0, 1e-2, 1e-4, 1e-8):
            rho = A * d ** n
            rho2 = A * n * (n - 1) * d ** (n - 2)
            dR = 0.25 * rho2 / rho_c_cgs                         # cm^-2 (geometric: rho/rho_c dimensionless per cm^2)
            tab.append({"depth_cm": d, "rho_gcc": rho, "rho_pp_gcc_cm2": rho2, "deltaR_EiBI_cm-2": dR, "ratio_to_GR_tidal": dR / GR_tidal})
        d_eq = (GR_tidal * 4 * rho_c_cgs / (A * n * (n - 1))) ** (1.0 / (n - 2))
        surf[name] = {"Gamma": Gam, "singular_if_Gamma_gt_1.5": Gam > 1.5, "rho_pp_exponent": n - 2, "GR_tidal_cm-2": GR_tidal,
                      "depth_where_EiBI_equals_GR_cm": d_eq, "rho_at_that_depth_gcc": A * d_eq ** n, "table": tab,
                      "Kretschmann_EiBI_part_diverges_as_depth^": 2 * (n - 2)}
    out["surface_singularity"] = surf
    # 5. Sun and WD interior potentials
    sun_rho_c = 1.5e5
    out["Sun"] = {"x_centre": sun_rho_c / RHO_C_KG, "deltaPhi_m2s2": KAPPA_A * sun_rho_c / 4,
                  "Phi_N_centre_m2s2": 3.0 * G * MSUN / 6.957e8, "ratio": (KAPPA_A * sun_rho_c / 4) / (3.0 * G * MSUN / 6.957e8),
                  "helioseismology_bound_recalled_kappa_A": "|kappa| <~ 3e5 m^5 kg^-1 s^-2 (Casanellas, Pani, Lopes, Cardoso 2012, recalled, not checked)",
                  "margin": 3e5 / KAPPA_A}
    wd_rho = 1e10
    out["WD_centre_1e10kgm3"] = {"x": wd_rho / RHO_C_KG, "deltaPhi_over_c2": wd_rho / RHO_C_KG / 4,
                                 "Phi_N_over_c2_1Msun_R5000km": G * MSUN / 5e6 / C ** 2}
    # NS self-gravity bound of Avelino 2012a: kappa < G R^2
    out["Avelino_selfgravity_kappa_lt_GR2_R10km"] = {"G_R2": G * 1e8, "kappa_A": KAPPA_A, "ratio": KAPPA_A / (G * 1e8)}
    # nuclear-scale size of the EiBI term if applied to the microscopic density (continuous-fluid caveat)
    nuc = {}
    for name, rho_E_MeVfm3 in {"saturation_n0_150MeVfm3": 150.0, "PNM_0.10fm3_94MeVfm3": 94.0, "proton_interior_~400MeVfm3": 400.0}.items():
        x = rho_E_MeVfm3 / 18601.0
        nuc[name] = {"x": x, "deltaPhi_over_c2=x/4": x / 4, "times_mN_MeV": x / 4 * 938.92}
    out["microscopic_size_estimate"] = nuc
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
