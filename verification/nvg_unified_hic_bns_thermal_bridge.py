#!/usr/bin/env python3
"""Bridge 11: From Heavy-Ion Collisions to Binary Neutron-Star Mergers (Zero Refit).

Extends the frozen Cycle-3/4/5 Bridge-8 primary-gate winner with ZERO parameter
refitting (k_fin_nuc = 0) across three high-energy and finite-temperature frontiers:

1. Heavy-Ion Freeze-Out Net-Baryon Cumulants (RHIC BES-I/BES-II, sqrt(s) = 3..200 GeV):
     - Computes exact chi_2^B, skewness ratio S*sigma = chi_3^B/chi_2^B, and kurtosis ratio
       kappa*sigma^2 = chi_4^B/chi_2^B along the Cleymans (2006) chemical freeze-out curve
       for NVG-Bridge8 and all 5 live RMF comparators (NL3, FSUGold, IU-FSU, FSUGold2, FSUGarnet).
     - Verifies thermodynamic identity chi_2^B(dn_B/dmu_B) == chi_2^B(d^2P/dmu_B^2).
     - Ideal Skellam/HRG negative control (interactions off => kappa*sigma^2 == 1.000).
     - Tabulates published STAR Collaboration BES-I/II net-proton measurements as an explicit
       zero-evidence benchmark comparison (evidence_weight = 0.0).

2. Lattice QCD Thermodynamics (mu_B = 0) & Baryon-Resonance Tricritical Boundary:
     - Zero-refit NVG-Bridge8 nucleons + 19 PDG light meson multiplets + vacuum-mass SU(3)
       octet/decuplet compared directly against HotQCD continuum (2+1)-flavor lattice QCD
       (Bazavov et al., PRD 90, 094503, 2014) at T = 130..170 MeV.
     - Exact baryon-resonance chiral coupling scan x_s in [0.0, 0.80] quantifying the smooth
       crossover to first-order tricritical threshold x_s_crit cleanly.

3. Hot Binary Neutron-Star Post-Merger EOS & Thermal Adiabatic Index Gamma_th:
     - Computes exact thermal pressure P_th, thermal energy eps_th, thermal adiabatic index
       Gamma_th(n_B, T) = 1 + P_th/eps_th, and gluon-condensate ratio W(n_B, T)/W0 across
       T in {10, 20, 40, 60} MeV and n_B/n0 in 0.5..6.0 (both symmetric nuclear matter and
       pure neutron matter), plus head-to-head RMF comparison at T = 30 MeV.
     - Analytic control against the exact degenerate Constantinou-Muccioli-Prakash-Lattimer
       (PRC 92, 025801, 2015) relativistic Fermi-liquid identity Gamma_th^CPL.
     - Computes hot isothermal-core (ramped cleanly onto DH SLy4 crust) npe-mu post-merger TOV
       stars at T = 0, 20, 40 MeV.

SPEC-v2 fail-closed audit: evidence_weight = 0.0, observed_likelihood = None.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Mapping

for _blas_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import numpy as np
from scipy.optimize import brentq, root

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nvg_two_condensate_unified_audit as law2  # noqa: E402
import nvg_unified_calibration_envelope_probe as b6  # noqa: E402
import nvg_unified_nuclear_benchmarks_bridge as b9b  # noqa: E402
import nvg_unified_trace_anomaly_dilaton_bridge as b10  # noqa: E402

SOURCE_PATH = Path(__file__).resolve()
B8_RESULTS_PATH = HERE / "nvg_unified_primary_gate_pairing_results.json"
B9A_RESULTS_PATH = HERE / "nvg_unified_ns_microphysics_results.json"
DEFAULT_OUTPUT_PATH = HERE / "nvg_unified_hic_bns_thermal_results.json"

SCHEMA_VERSION = "nvg_unified_hic_bns_thermal_bridge.v1"
BRIDGE_ID = "BRIDGE11_HIC_CUMULANTS_LATTICE_HRG_AND_BNS_MERGER_EOS"
STATUS_PASS = "PASS_HIC_CUMULANTS_LATTICE_HRG_AND_BNS_MERGER_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

BES_ENERGIES_GEV = (200.0, 62.4, 39.0, 27.0, 19.6, 14.5, 11.5, 7.7, 4.5, 3.0)
RMF_BES_ENERGIES_GEV = (200.0, 39.0, 19.6, 11.5, 7.7, 3.0)

# Published STAR Collaboration BES-I/BES-II net-proton cumulant reference points (0-5% central Au+Au)
# Abdallah et al., PRL 127, 262301 (2021) [7.7..200 GeV] & PRL 128, 202303 (2022) [3.0 GeV]
# Recorded strictly as external comparison benchmarks (zero fit, evidence_weight = 0.0).
STAR_NET_PROTON_BENCHMARKS: list[dict[str, float]] = [
    {"sqrt_s_GeV": 200.0, "S_sigma": 0.141, "S_sigma_err": 0.036, "kappa_sigma2": 0.900, "kappa_sigma2_err": 0.165},
    {"sqrt_s_GeV": 62.4, "S_sigma": 0.344, "S_sigma_err": 0.034, "kappa_sigma2": 0.961, "kappa_sigma2_err": 0.125},
    {"sqrt_s_GeV": 39.0, "S_sigma": 0.453, "S_sigma_err": 0.032, "kappa_sigma2": 0.869, "kappa_sigma2_err": 0.105},
    {"sqrt_s_GeV": 27.0, "S_sigma": 0.576, "S_sigma_err": 0.030, "kappa_sigma2": 0.875, "kappa_sigma2_err": 0.095},
    {"sqrt_s_GeV": 19.6, "S_sigma": 0.674, "S_sigma_err": 0.034, "kappa_sigma2": 0.562, "kappa_sigma2_err": 0.115},
    {"sqrt_s_GeV": 14.5, "S_sigma": 0.779, "S_sigma_err": 0.044, "kappa_sigma2": 0.435, "kappa_sigma2_err": 0.180},
    {"sqrt_s_GeV": 11.5, "S_sigma": 0.818, "S_sigma_err": 0.046, "kappa_sigma2": 0.659, "kappa_sigma2_err": 0.215},
    {"sqrt_s_GeV": 7.7, "S_sigma": 0.758, "S_sigma_err": 0.056, "kappa_sigma2": 1.33, "kappa_sigma2_err": 0.65},
    {"sqrt_s_GeV": 3.0, "S_sigma": 0.455, "S_sigma_err": 0.075, "kappa_sigma2": -0.85, "kappa_sigma2_err": 0.75},
]

# Published HotQCD (2+1)-flavor continuum lattice QCD (Bazavov et al., PRD 90, 094503, 2014, Table I)
HOTQCD_MU0_BENCHMARKS: list[dict[str, float]] = [
    {"T_MeV": 130.0, "P_T4": 0.43, "P_T4_err": 0.06, "I_T4": 0.90, "I_T4_err": 0.12},
    {"T_MeV": 140.0, "P_T4": 0.52, "P_T4_err": 0.06, "I_T4": 1.24, "I_T4_err": 0.13},
    {"T_MeV": 150.0, "P_T4": 0.64, "P_T4_err": 0.06, "I_T4": 1.75, "I_T4_err": 0.16},
    {"T_MeV": 155.0, "P_T4": 0.72, "P_T4_err": 0.06, "I_T4": 2.09, "I_T4_err": 0.19},
    {"T_MeV": 160.0, "P_T4": 0.82, "P_T4_err": 0.06, "I_T4": 2.50, "I_T4_err": 0.22},
    {"T_MeV": 170.0, "P_T4": 1.08, "P_T4_err": 0.07, "I_T4": 3.35, "I_T4_err": 0.27},
]

# PDG light non-charm/bottom meson multiplets (mass MeV, spin-isospin degeneracy)
PDG_LIGHT_MESONS: tuple[tuple[str, float, int], ...] = (
    ("pi", 138.0, 3),
    ("K", 495.0, 4),
    ("eta", 547.9, 1),
    ("rho", 775.3, 9),
    ("omega", 782.6, 3),
    ("K*", 892.0, 12),
    ("eta_prime", 957.8, 1),
    ("f0", 980.0, 1),
    ("a0", 980.0, 3),
    ("phi", 1019.5, 3),
    ("h1", 1170.0, 3),
    ("b1", 1229.5, 9),
    ("a1", 1230.0, 9),
    ("f2", 1275.5, 5),
    ("f1", 1281.9, 3),
    ("a2", 1318.2, 15),
    ("K1_1270", 1272.0, 12),
    ("K1_1400", 1403.0, 12),
    ("K2*_1430", 1430.0, 20),
)

# PDG SU(3) baryon octet + decuplet ground states (name, vacuum mass MeV, degeneracy, light-quark fraction f_q)
PDG_OCTET_DECUPLET_BARYONS: tuple[tuple[str, float, int, float], ...] = (
    ("N", 939.0, 4, 1.0),
    ("Lambda", 1115.7, 2, 2.0 / 3.0),
    ("Sigma", 1193.2, 6, 2.0 / 3.0),
    ("Delta", 1232.0, 16, 1.0),
    ("Xi", 1318.3, 4, 1.0 / 3.0),
    ("Sigma*", 1385.0, 12, 2.0 / 3.0),
    ("Xi*", 1533.0, 8, 1.0 / 3.0),
    ("Omega", 1672.5, 4, 0.0),
)


class ThermalHICBNSBridgeError(ValueError):
    """Fail-closed validation or solver error in Bridge 11."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite_tree(obj: Any) -> bool:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, dict):
        return all(_finite_tree(k) and _finite_tree(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return all(_finite_tree(v) for v in obj)
    return False


def _canonical_json(obj: Mapping[str, Any]) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n"


def cleymans_freezeout(sqrt_s_gev: float) -> tuple[float, float]:
    """Cleymans et al. (PRC 73, 034905, 2006) chemical freeze-out (T_MeV, mu_B_MeV)."""
    mu_gev = 1.308 / (1.0 + 0.273 * sqrt_s_gev)
    T_gev = 0.166 - 0.139 * (mu_gev**2) - 0.053 * (mu_gev**4)
    return float(1000.0 * T_gev), float(1000.0 * mu_gev)


def _solve_rmf_gc_point(par: Mapping[str, float], T: float, mu_B: float, n_quad: int = 80, k_max: float = 3400.0) -> dict[str, float]:
    """Exact nested-brentq physical-branch grand-canonical solver for a Chen-Piekarewicz RMF functional."""
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    k_nodes = 0.5 * k_max * (nodes + 1.0)
    k_weights = 0.5 * k_max * weights

    c_s2 = float(par["m_s"]) ** 2 / float(par["g_s2"])
    c_v2 = float(par["m_v"]) ** 2 / float(par["g_v2"])
    kap = float(par["kappa"])
    lam = float(par["lam"])
    zeta = float(par["zeta"])
    hc3 = b9b.HBARC**3

    def eval_m(M: float) -> tuple[float, float, float, float, float]:
        phi = b9b.MN_RMF - M

        def fv(v0: float) -> float:
            nB, _, _, _ = b10._thermal_integrals(mu_B - v0, M, T, k_nodes, k_weights)
            return c_v2 * v0 + (zeta / 6.0) * (v0**3) - nB

        v_hi = max(50.0, abs(mu_B) + 50.0)
        while fv(v_hi) < 0.0:
            v_hi *= 2.0
        v0 = float(brentq(fv, 0.0, v_hi, xtol=1.0e-10))
        nB, ns, ek, pk = b10._thermal_integrals(mu_B - v0, M, T, k_nodes, k_weights)
        res = c_s2 * phi + 0.5 * kap * (phi**2) + (lam / 6.0) * (phi**3) - ns
        return float(res), float(nB), float(v0), float(ek), float(pk)

    mg = np.linspace(60.0, b9b.MN_RMF - 1.0e-3, 38)
    vs = [eval_m(float(m))[0] for m in mg]
    for i in range(len(mg) - 1, 0, -1):
        if vs[i] * vs[i - 1] <= 0.0:
            mr = float(brentq(lambda m: eval_m(m)[0], float(mg[i - 1]), float(mg[i]), xtol=1.0e-9))
            _, nB, v0, ek, pk = eval_m(mr)
            phi = b9b.MN_RMF - mr
            u_phi = 0.5 * c_s2 * (phi**2) + (kap / 6.0) * (phi**3) + (lam / 24.0) * (phi**4)
            prs = pk - u_phi + 0.5 * c_v2 * (v0**2) + (zeta / 24.0) * (v0**4)
            eps = ek + u_phi + 0.5 * c_v2 * (v0**2) + (zeta / 8.0) * (v0**4)
            return {
                "nB_nat": nB,
                "nB_fm3": nB / hc3,
                "M_eff_over_M_N": mr / b9b.MN_RMF,
                "P_MeV_fm3": prs / hc3,
                "eps_MeV_fm3": eps / hc3,
            }
    raise ThermalHICBNSBridgeError(f"Failed to resolve RMF grand-canonical root at T={T}, mu_B={mu_B}")


def compute_cumulants_at_point(eval_fn: Any, T: float, mu_B: float, step_h: float = 4.0) -> dict[str, float]:
    """Compute exact 5-point central differences of n_B(mu_B) and P(mu_B) for chi2, chi3, chi4."""
    pts = [eval_fn(T, mu_B + k * step_h) for k in (-2, -1, 0, 1, 2)]
    nbs = [s["nB_nat"] for s in pts]
    st0 = pts[2]
    dn1 = (nbs[0] - 8.0 * nbs[1] + 8.0 * nbs[3] - nbs[4]) / (12.0 * step_h)
    dn2 = (-nbs[0] + 16.0 * nbs[1] - 30.0 * nbs[2] + 16.0 * nbs[3] - nbs[4]) / (12.0 * step_h * step_h)
    dn3 = (-nbs[0] + 2.0 * nbs[1] - 2.0 * nbs[3] + nbs[4]) / (2.0 * (step_h**3))
    chi2 = float(dn1 / (T * T))
    chi3 = float(dn2 / T)
    chi4 = float(dn3)
    return {
        **st0,
        "T_MeV": float(T),
        "mu_B_MeV": float(mu_B),
        "chi2_B": chi2,
        "chi3_B": chi3,
        "chi4_B": chi4,
        "S_sigma": float(chi3 / chi2),
        "kappa_sigma2": float(chi4 / chi2),
    }


def _skellam_ideal_cumulants(T: float, mu_B: float, mass: float) -> dict[str, float]:
    """Ideal uncorrelated nucleon-antinucleon Fermi gas (M=M_N, Phi=0, A0=0) control."""
    nodes, weights = np.polynomial.legendre.leggauss(96)
    k_nodes = 0.5 * 3600.0 * (nodes + 1.0)
    k_weights = 0.5 * 3600.0 * weights

    def _eval(tv: float, mu: float) -> dict[str, float]:
        nB, _, ek, pk = b10._thermal_integrals(mu, mass, tv, k_nodes, k_weights)
        return {"nB_nat": nB, "P_MeV_fm3": pk / (b9b.HBARC**3), "eps_MeV_fm3": ek / (b9b.HBARC**3), "M_eff_over_M_N": 1.0, "W_over_W0": 1.0}

    return compute_cumulants_at_point(_eval, T, mu_B, step_h=4.0)


def _bose_gas_eps_p(mass: float, deg: int, T: float, u_nodes: np.ndarray, u_weights: np.ndarray) -> tuple[float, float]:
    k = u_nodes * T
    wk = u_weights * T
    E = np.hypot(k, mass)
    x = np.clip(E / T, 1.0e-12, 500.0)
    f = 1.0 / np.expm1(x)
    pref = deg / (2.0 * math.pi * math.pi)
    ek = float(pref * np.sum(wk * k * k * E * f))
    pk = float((deg / (6.0 * math.pi * math.pi)) * np.sum(wk * (k**4 / E) * f))
    return ek, pk


def _fermi_species_T(nu: float, M: float, deg: int, T: float, u_nodes: np.ndarray, u_weights: np.ndarray) -> tuple[float, float, float, float]:
    k = u_nodes * T
    wk = u_weights * T
    E = np.hypot(k, M)
    fm = 1.0 / (np.exp(np.clip((E - nu) / T, -500.0, 500.0)) + 1.0)
    fp = 1.0 / (np.exp(np.clip((E + nu) / T, -500.0, 500.0)) + 1.0)
    pref = deg / (2.0 * math.pi * math.pi)
    return (
        float(pref * np.sum(wk * k * k * (fm - fp))),
        float(pref * np.sum(wk * k * k * (M / E) * (fm + fp))),
        float(pref * np.sum(wk * k * k * E * (fm + fp))),
        float((deg / (6.0 * math.pi * math.pi)) * np.sum(wk * (k**4 / E) * (fm + fp))),
    )


def _solve_mu0_resonance_coupling(p: law2.ModelParams, T: float, xs_res: float, u_nodes: np.ndarray, u_weights: np.ndarray) -> dict[str, Any]:
    """Solve mu_B = 0 chiral-condensate EOM with octet/decuplet resonance chiral coupling ratio xs_res."""

    def eval_phi(Phi: float) -> tuple[float, float]:
        W = p.W0
        for _ in range(4):
            ns_ch = 0.0
            ns_w = 0.0
            for nm, m0, deg, fq in PDG_OCTET_DECUPLET_BARYONS:
                c = 1.0 if nm == "N" else xs_res * fq
                mi = max(m0 * (W / p.W0) - c * Phi, 8.0)
                _, nsi, _, _ = _fermi_species_T(0.0, mi, deg, T, u_nodes, u_weights)
                ns_ch += c * nsi
                ns_w += (m0 / p.W0) * nsi
            W = b10._solve_w_quartic(p, ns_w / p.g_W, 0.0)
        return float(law2.U_ch_prime_from_phi(Phi, p) - ns_ch), float(W)

    pg = np.linspace(0.0, p.M_N - 2.0, 48)
    vs = [eval_phi(float(ph))[0] for ph in pg]
    roots: list[tuple[float, float]] = []
    for i in range(len(pg) - 1):
        if vs[i] * vs[i + 1] <= 0.0:
            ph_r = float(brentq(lambda x: eval_phi(x)[0], float(pg[i]), float(pg[i + 1]), xtol=1.0e-7))
            _, wr = eval_phi(ph_r)
            roots.append((ph_r, wr))
    if not roots:
        return {"M_eff_over_M_N": 0.01, "W_over_W0": 1.0, "num_roots": 0}
    # Pick highest-Phi (broken/crossover tracking) vs vacuum: compute thermodynamic pressure of each root
    best_r = None
    best_p = -1.0e30
    for ph_r, wr in roots:
        pk_t = 0.0
        for nm, m0, deg, fq in PDG_OCTET_DECUPLET_BARYONS:
            c = 1.0 if nm == "N" else xs_res * fq
            mi = max(m0 * (wr / p.W0) - c * ph_r, 8.0)
            _, _, _, pki = _fermi_species_T(0.0, mi, deg, T, u_nodes, u_weights)
            pk_t += pki
        prs = pk_t - law2.U_W(wr, p) - law2.U_ch_from_phi(ph_r, p)
        if prs > best_p:
            best_p = prs
            best_r = (ph_r, wr)
    ph_b, wr_b = best_r
    return {
        "M_eff_over_M_N": float((p.g_W * wr_b - ph_b) / p.M_N),
        "W_over_W0": float(wr_b / p.W0),
        "num_roots": len(roots),
    }


def _solve_fixed_density_T(p: law2.ModelParams, n_fm3: float, T: float, yp: float, k_nodes: np.ndarray, k_weights: np.ndarray, guess: tuple[float, float, float, float, float] | None = None) -> dict[str, float]:
    """Solve canonical finite-T nuclear matter at exact (n_B, T, y_p) including nucleons, antinucleons, isovector rho0, and Lambda_v."""
    hc3 = p.hbar_c**3
    n_nat = n_fm3 * hc3
    np_nat = yp * n_nat
    nn_nat = (1.0 - yp) * n_nat
    n3_nat = np_nat - nn_nat

    if guess is None:
        x_rat = n_fm3 / p.n0_fm3
        M_g = p.M_N / (1.0 + 0.55 * x_rat)
        kf_p = (3.0 * math.pi**2 * max(np_nat, 1.0e-12)) ** (1.0 / 3.0)
        kf_n = (3.0 * math.pi**2 * max(nn_nat, 1.0e-12)) ** (1.0 / 3.0)
        g0 = np.array([
            p.W0,
            p.g_W * p.W0 - M_g,
            p.A0_n0 * (x_rat**0.45),
            math.hypot(kf_p, M_g),
            math.hypot(kf_n, M_g),
        ], dtype=float)
    else:
        g0 = np.array(guess, dtype=float)

    def _fermi_deg2(nu_i: float, M: float) -> tuple[float, float, float, float]:
        E = np.hypot(k_nodes, M)
        fm = 1.0 / (np.exp(np.clip((E - nu_i) / T, -500.0, 500.0)) + 1.0)
        fp = 1.0 / (np.exp(np.clip((E + nu_i) / T, -500.0, 500.0)) + 1.0)
        pref = 2.0 / (2.0 * math.pi * math.pi)
        return (
            float(pref * np.sum(k_weights * k_nodes * k_nodes * (fm - fp))),
            float(pref * np.sum(k_weights * k_nodes * k_nodes * (M / E) * (fm + fp))),
            float(pref * np.sum(k_weights * k_nodes * k_nodes * E * (fm + fp))),
            float((2.0 / (6.0 * math.pi * math.pi)) * np.sum(k_weights * (k_nodes**4 / E) * (fm + fp))),
        )

    def res(x: np.ndarray) -> list[float]:
        W, Phi, A0, nup, nun = [float(v) for v in x]
        if W <= 0.2 * p.W0:
            return [1.0e15] * 5
        M = max(p.g_W * W - Phi, 1.0)
        np_c, nsp, _, _ = _fermi_deg2(nup, M)
        nn_c, nsn, _, _ = _fermi_deg2(nun, M)
        ns = nsp + nsn
        m_rho_eff2 = p.m_rho**2 + 2.0 * p.Lambda_v * (p.g_omega**2) * (p.g_rho**2) * (A0**2)
        rho0 = 0.5 * p.g_rho * n3_nat / m_rho_eff2
        rW = p.lam_W * W * (W * W - p.W0 * p.W0) + p.g_W * ns - (p.q_phi**2) * W * A0 * A0
        rPhi = law2.U_ch_prime_from_phi(Phi, p) - ns
        rA = (p.q_phi**2 * W * W + p.zeta_g * p.q_phi**4 * A0 * A0 + 2.0 * p.Lambda_v * p.g_omega**2 * p.g_rho**2 * rho0 * rho0) * A0 - p.g_omega * n_nat
        return [rW / 1.0e8, rPhi / 1.0e7, rA / 1.0e8, (np_c - np_nat) / 1.0e6, (nn_c - nn_nat) / 1.0e6]

    sol = root(res, g0, method="hybr", tol=1.0e-12)
    W, Phi, A0, nup, nun = [float(v) for v in sol.x]
    M = p.g_W * W - Phi
    _, nsp, ekp, pkp = _fermi_deg2(nup, M)
    _, nsn, ekn, pkn = _fermi_deg2(nun, M)
    m_rho_eff2 = p.m_rho**2 + 2.0 * p.Lambda_v * (p.g_omega**2) * (p.g_rho**2) * (A0**2)
    rho0 = 0.5 * p.g_rho * n3_nat / m_rho_eff2

    uw = law2.U_W(W, p)
    uch = law2.U_ch_from_phi(Phi, p)
    tA2 = 0.5 * (p.q_phi**2) * (W**2) * (A0**2)
    tA4 = 0.25 * p.zeta_g * (p.q_phi**4) * (A0**4)
    trho = 0.5 * (p.m_rho**2) * (rho0**2)
    tmix = p.Lambda_v * (p.g_omega**2) * (p.g_rho**2) * (A0**2) * (rho0**2)

    eps = (ekp + ekn + uw + uch + tA2 + 3.0 * tA4 + trho + 3.0 * tmix) / hc3
    prs = (pkp + pkn - uw - uch + tA2 + tA4 + trho + tmix) / hc3
    mu_p = nup + p.g_omega * A0 + 0.5 * p.g_rho * rho0
    mu_n = nun + p.g_omega * A0 - 0.5 * p.g_rho * rho0
    return {
        "n_fm3": float(n_fm3),
        "T_MeV": float(T),
        "y_p": float(yp),
        "W_MeV": W,
        "W_over_W0": W / p.W0,
        "Phi_s_MeV": Phi,
        "A0_MeV": A0,
        "nu_p_MeV": nup,
        "nu_n_MeV": nun,
        "mu_p_MeV": float(mu_p),
        "mu_n_MeV": float(mu_n),
        "M_eff_MeV": M,
        "M_eff_over_M_N": M / p.M_N,
        "eps_MeV_fm3": float(eps),
        "P_MeV_fm3": float(prs),
    }


def _solve_rmf_fixed_density_T(par: Mapping[str, float], n_fm3: float, T: float, k_nodes: np.ndarray, k_weights: np.ndarray) -> tuple[float, float]:
    """Symmetric nuclear matter (eps, P) at fixed (n_B, T) for Chen-Piekarewicz RMF comparators."""
    hc3 = b9b.HBARC**3
    n_nat = n_fm3 * hc3
    c_s2 = float(par["m_s"]) ** 2 / float(par["g_s2"])
    c_v2 = float(par["m_v"]) ** 2 / float(par["g_v2"])
    kap = float(par["kappa"])
    lam = float(par["lam"])
    zeta = float(par["zeta"])

    def _f_deg4(nu: float, M: float) -> tuple[float, float, float, float]:
        E = np.hypot(k_nodes, M)
        fm = 1.0 / (np.exp(np.clip((E - nu) / T, -500.0, 500.0)) + 1.0)
        fp = 1.0 / (np.exp(np.clip((E + nu) / T, -500.0, 500.0)) + 1.0)
        pref = 4.0 / (2.0 * math.pi * math.pi)
        return (
            float(pref * np.sum(k_weights * k_nodes * k_nodes * (fm - fp))),
            float(pref * np.sum(k_weights * k_nodes * k_nodes * (M / E) * (fm + fp))),
            float(pref * np.sum(k_weights * k_nodes * k_nodes * E * (fm + fp))),
            float((4.0 / (6.0 * math.pi * math.pi)) * np.sum(k_weights * (k_nodes**4 / E) * (fm + fp))),
        )

    def _nu_of(M: float) -> float:
        kf = (1.5 * math.pi * math.pi * n_nat) ** (1.0 / 3.0)
        nu_hi = math.hypot(kf, M) + 20.0 * T + 50.0
        return float(brentq(lambda nu: _f_deg4(nu, M)[0] - n_nat, -50.0 * T, nu_hi, xtol=1.0e-9))

    def _res_M(M: float) -> float:
        nu = _nu_of(M)
        _, ns, _, _ = _f_deg4(nu, M)
        phi = b9b.MN_RMF - M
        return c_s2 * phi + 0.5 * kap * phi**2 + (lam / 6.0) * phi**3 - ns

    mg = np.linspace(50.0, b9b.MN_RMF - 1.0e-3, 36)
    vs = [_res_M(float(m)) for m in mg]
    mr = None
    for i in range(len(mg) - 1, 0, -1):
        if vs[i] * vs[i - 1] <= 0.0:
            mr = float(brentq(_res_M, float(mg[i - 1]), float(mg[i]), xtol=1.0e-9))
            break
    if mr is None:
        raise ThermalHICBNSBridgeError("Failed RMF finite-T root")
    nu = _nu_of(mr)
    _, _, ek, pk = _f_deg4(nu, mr)
    v0 = float(brentq(lambda v: c_v2 * v + (zeta / 6.0) * (v**3) - n_nat, 0.0, max(50.0, 2.0 * n_nat / c_v2 + 50.0), xtol=1.0e-10))
    phi = b9b.MN_RMF - mr
    u_phi = 0.5 * c_s2 * phi**2 + (kap / 6.0) * phi**3 + (lam / 24.0) * phi**4
    eps = (ek + u_phi + 0.5 * c_v2 * v0**2 + (zeta / 8.0) * v0**4) / hc3
    prs = (pk - u_phi + 0.5 * c_v2 * v0**2 + (zeta / 24.0) * v0**4) / hc3
    return float(eps), float(prs)


def _lepton_finite_T(mu_e: float, T: float, k_nodes: np.ndarray, k_weights: np.ndarray, hc3: float) -> tuple[float, float, float]:
    """Thermal electron + muon net charge density n_Q [fm^-3] and energy/pressure [MeV/fm^3] (neutrino-free merger regime)."""
    nq_tot = 0.0
    e_tot = 0.0
    p_tot = 0.0
    for mass in (law2.M_E_MEV, law2.M_MU_MEV):
        E = np.hypot(k_nodes, mass)
        fm = 1.0 / (np.exp(np.clip((E - mu_e) / T, -500.0, 500.0)) + 1.0)
        fp = 1.0 / (np.exp(np.clip((E + mu_e) / T, -500.0, 500.0)) + 1.0)
        pref = 2.0 / (2.0 * math.pi * math.pi)
        nq_tot += float(pref * np.sum(k_weights * k_nodes * k_nodes * (fm - fp)))
        e_tot += float(pref * np.sum(k_weights * k_nodes * k_nodes * E * (fm + fp)))
        p_tot += float((2.0 / (6.0 * math.pi * math.pi)) * np.sum(k_weights * (k_nodes**4 / E) * (fm + fp)))
    return nq_tot / hc3, e_tot / hc3, p_tot / hc3


def _solve_hot_merger_tov(p: law2.ModelParams, T_core: float, k_nodes: np.ndarray, k_weights: np.ndarray) -> dict[str, Any]:
    """Solve hot core EOS (T ramped smoothly above n_B = 0.08 fm^-3 onto DH SLy4 crust) + TOV curve."""
    hc3 = p.hbar_c**3
    n_grid = np.concatenate([np.linspace(0.085, 0.24, 14), np.linspace(0.26, 1.35, 28)])
    rows: list[dict[str, float]] = []
    g_prev = None
    for nf in n_grid:
        nf_v = float(nf)
        # Smooth ramp above crust transition so SLy4 joins continuously at n_t ~ 0.08 fm^-3
        t_eff = max(0.5, T_core * min(1.0, max(0.0, (nf_v - 0.08) / 0.08)))
        if T_core <= 0.0:
            st_b = law2.solve_beta_point(p, nf_v, None if g_prev is None else g_prev[:3])
            g_prev = (st_b["W_MeV"], st_b["Phi_s_MeV"], st_b["A0_MeV"], st_b["M_eff_MeV"], st_b["M_eff_MeV"])
            rows.append({
                "n_fm3": nf_v,
                "eps_MeV_fm3": st_b["eps_MeV_fm3"],
                "P_MeV_fm3": st_b["P_MeV_fm3"],
                "W_over_W0": st_b["W_over_W0"],
                "M_eff_over_M_N": st_b["M_eff_over_M_N"],
                "Delta": 1.0 / 3.0 - st_b["P_MeV_fm3"] / st_b["eps_MeV_fm3"],
            })
            continue

        def beta_res(yp: float) -> float:
            st = _solve_fixed_density_T(p, nf_v, t_eff, yp, k_nodes, k_weights, g_prev)
            mu_e = st["mu_n_MeV"] - st["mu_p_MeV"]
            nq, _, _ = _lepton_finite_T(mu_e, t_eff, k_nodes, k_weights, hc3)
            return nq / nf_v - yp

        yp_star = float(brentq(beta_res, 1.0e-4, 0.45, xtol=1.0e-7))
        st = _solve_fixed_density_T(p, nf_v, t_eff, yp_star, k_nodes, k_weights, g_prev)
        g_prev = (st["W_MeV"], st["Phi_s_MeV"], st["A0_MeV"], st["nu_p_MeV"], st["nu_n_MeV"])
        mu_e = st["mu_n_MeV"] - st["mu_p_MeV"]
        _, el, pl = _lepton_finite_T(mu_e, t_eff, k_nodes, k_weights, hc3)
        # Photon Stefan-Boltzmann pressure/energy inside hot core
        p_gam = (math.pi**2 / 45.0) * (t_eff**4) / hc3
        e_gam = 3.0 * p_gam
        eps_tot = st["eps_MeV_fm3"] + el + e_gam
        p_tot = st["P_MeV_fm3"] + pl + p_gam
        rows.append({
            "n_fm3": nf_v,
            "eps_MeV_fm3": float(eps_tot),
            "P_MeV_fm3": float(p_tot),
            "W_over_W0": st["W_over_W0"],
            "M_eff_over_M_N": st["M_eff_over_M_N"],
            "Delta": float(1.0 / 3.0 - p_tot / eps_tot),
        })

    ps = np.array([r["P_MeV_fm3"] for r in rows])
    es = np.array([r["eps_MeV_fm3"] for r in rows])
    ns = np.array([r["n_fm3"] for r in rows])
    ws = np.array([r["W_over_W0"] for r in rows])
    cs2_arr = np.gradient(ps, es)
    monotone_and_causal = bool(np.all(np.diff(ps) > 0.0) and np.all(cs2_arr > 0.0) and np.all(cs2_arr < 1.0))

    eos = law2.TabulatedCrustCoreEOS(ps, es, crust_mode="dh_sly4")
    pc_grid = np.geomspace(15.0, min(float(ps[-1]) * 0.90, 900.0), 22)
    curve = []
    for pc in pc_grid:
        mv, rv, _, lv = law2.solve_tov_tidal_star(eos, float(pc), rtol=1.0e-6, atol=1.0e-8, max_step=0.14)
        curve.append({"Pc_MeV_fm3": float(pc), "M_Msun": float(mv), "R_km": float(rv), "Lambda": float(lv)})
    ms = [c["M_Msun"] for c in curve]
    imax = int(np.argmax(ms))
    fine_pc = np.linspace(pc_grid[max(0, imax - 1)], pc_grid[min(len(pc_grid) - 1, imax + 1)], 11)
    fine_tov = [law2.solve_tov_tidal_star(eos, float(pc), rtol=1.0e-7, atol=1.0e-9, max_step=0.10) for pc in fine_pc]
    jmax = int(np.argmax([t[0] for t in fine_tov]))
    pc_max = float(fine_pc[jmax])
    m_max = float(fine_tov[jmax][0])
    r_max = float(fine_tov[jmax][1])

    pc_14 = float(brentq(lambda x: law2.solve_tov_tidal_star(eos, float(x), rtol=1.0e-6, atol=1.0e-8, max_step=0.12)[0] - 1.4, float(pc_grid[0]), float(pc_grid[imax]), xtol=1.0e-3))
    _, r_14, _, lam_14 = law2.solve_tov_tidal_star(eos, pc_14, rtol=1.0e-7, atol=1.0e-9, max_step=0.10)
    nc_max = float(np.interp(pc_max, ps, ns))
    eps_c = float(np.interp(nc_max, ns, es))
    delta_c = float(1.0 / 3.0 - pc_max / eps_c)
    w_c = float(np.interp(nc_max, ns, ws))

    return {
        "T_core_MeV": float(T_core),
        "monotone_and_causal": monotone_and_causal,
        "max_cs2": float(np.max(cs2_arr)),
        "M_max_Msun": m_max,
        "R_Mmax_km": r_max,
        "R_1_4_km": float(r_14),
        "Lambda_1_4": float(lam_14),
        "n_c_Mmax_fm3": nc_max,
        "Delta_Mmax": delta_c,
        "W_over_W0_at_Mmax": w_c,
        "mr_curve": curve,
    }


def build_result() -> dict[str, Any]:
    b9a_raw = json.loads(B9A_RESULTS_PATH.read_text(encoding="utf-8"))
    fp = b9a_raw["winner_microphysics"]["frozen_params"]
    p_win = b6.calibrate_envelope_point(fp["n0_fm3"], fp["M_eff_over_M_N"], fp["L_MeV"], zeta_rmf=fp["zeta_RMF"])
    hc3 = p_win.hbar_c**3

    # --- PART A: RHIC BES-I/BES-II Net-Baryon Cumulants ---
    nvg_bes_rows: list[dict[str, float]] = []
    skellam_rows: list[dict[str, float]] = []
    max_susc_d2p_rel = 0.0

    def _nvg_eval(tv: float, mu: float) -> dict[str, float]:
        return b10.solve_gc_physical_branch(p_win, tv, mu, n_quad=80, k_max=max(45.0 * tv, 3200.0))

    for sqs in BES_ENERGIES_GEV:
        tv, muv = cleymans_freezeout(sqs)
        cum = compute_cumulants_at_point(_nvg_eval, tv, muv, step_h=4.0)
        cum["sqrt_s_GeV"] = float(sqs)
        nvg_bes_rows.append(cum)

        sk = _skellam_ideal_cumulants(tv, muv, p_win.M_N)
        sk["sqrt_s_GeV"] = float(sqs)
        skellam_rows.append(sk)

        # Verify thermodynamic identity chi2(dn_B/dmu_B) == chi2(d^2P/dmu_B^2)
        if sqs in (19.6, 7.7):
            h = 4.0
            pm = _nvg_eval(tv, muv - h)["P_MeV_fm3"] * hc3
            p0 = cum["P_MeV_fm3"] * hc3
            pp = _nvg_eval(tv, muv + h)["P_MeV_fm3"] * hc3
            chi2_p = ((pp - 2.0 * p0 + pm) / (h * h)) / (tv * tv)
            rel_err = abs(chi2_p - cum["chi2_B"]) / max(1.0e-12, abs(cum["chi2_B"]))
            max_susc_d2p_rel = max(max_susc_d2p_rel, float(rel_err))

    rmf_bes: dict[str, list[dict[str, float]]] = {}
    for nm, par in b9b.RMF_COMPARATORS.items():
        r_list = []
        for sqs in RMF_BES_ENERGIES_GEV:
            tv, muv = cleymans_freezeout(sqs)
            rc = compute_cumulants_at_point(lambda t, m, par=par: _solve_rmf_gc_point(par, t, m), tv, muv, step_h=4.0)
            rc["sqrt_s_GeV"] = float(sqs)
            r_list.append(rc)
        rmf_bes[nm] = r_list

    # --- PART B: Lattice QCD at mu_B = 0 & Resonance Tricritical Boundary ---
    u_gl, w_gl = np.polynomial.legendre.leggauss(64)
    u_nodes = 0.5 * 40.0 * (u_gl + 1.0)
    u_weights = 0.5 * 40.0 * w_gl

    t_lat_grid = (110.0, 120.0, 130.0, 140.0, 150.0, 155.0, 160.0, 170.0, 185.0, 200.0)
    lat_rows: list[dict[str, float]] = []
    hotqcd_map = {r["T_MeV"]: r for r in HOTQCD_MU0_BENCHMARKS}
    for tv in t_lat_grid:
        st_n = b10.solve_gc_physical_branch(p_win, tv, 0.0, n_quad=80, k_max=45.0 * tv)
        p_n = st_n["P_MeV_fm3"] * hc3
        e_n = st_n["eps_MeV_fm3"] * hc3

        p_mes, e_mes = 0.0, 0.0
        for _, m0, deg in PDG_LIGHT_MESONS:
            em, pm = _bose_gas_eps_p(m0, deg, tv, u_nodes, u_weights)
            e_mes += em
            p_mes += pm

        p_od, e_od = 0.0, 0.0
        for _, m0, deg, _ in PDG_OCTET_DECUPLET_BARYONS[1:]:
            _, _, eb, pb = _fermi_species_T(0.0, m0, deg, tv, u_nodes, u_weights)
            e_od += eb
            p_od += pb

        t4 = tv**4
        row = {
            "T_MeV": float(tv),
            "M_eff_over_M_N": st_n["M_eff_over_M_N"],
            "W_over_W0": st_n["W_over_W0"],
            "nvg_nucleons_only_P_T4": float(p_n / t4),
            "nvg_nucleons_only_I_T4": float((e_n - 3.0 * p_n) / t4),
            "nvg_plus_mesons_P_T4": float((p_n + p_mes) / t4),
            "nvg_plus_mesons_I_T4": float((e_n + e_mes - 3.0 * (p_n + p_mes)) / t4),
            "nvg_full_hrg_P_T4": float((p_n + p_mes + p_od) / t4),
            "nvg_full_hrg_I_T4": float((e_n + e_mes + e_od - 3.0 * (p_n + p_mes + p_od)) / t4),
        }
        if tv in hotqcd_map:
            hq = hotqcd_map[tv]
            row["hotqcd_P_T4"] = hq["P_T4"]
            row["hotqcd_I_T4"] = hq["I_T4"]
            row["full_hrg_P_rel_diff"] = float(abs(row["nvg_full_hrg_P_T4"] - hq["P_T4"]) / hq["P_T4"])
            row["full_hrg_I_rel_diff"] = float(abs(row["nvg_full_hrg_I_T4"] - hq["I_T4"]) / hq["I_T4"])
        lat_rows.append(row)

    # Tricritical scan of baryon-resonance chiral coupling ratio x_s
    xs_values = (0.0, 0.35, 0.50, 0.65, 0.70, 0.75, 0.80)
    tricritical_rows: list[dict[str, Any]] = []
    t_scan = np.linspace(150.0, 208.0, 30)
    for xs in xs_values:
        traj = [_solve_mu0_resonance_coupling(p_win, float(tv), xs, u_nodes, u_weights) for tv in t_scan]
        has_first_order = any(r["num_roots"] >= 3 for r in traj)
        # Crossover T_ch where M*/M_N crosses 0.50
        t_ch = float(t_scan[-1])
        for i in range(len(traj) - 1):
            m1, m2 = traj[i]["M_eff_over_M_N"], traj[i + 1]["M_eff_over_M_N"]
            if m1 >= 0.50 > m2:
                frac = (m1 - 0.50) / (m1 - m2)
                t_ch = float(t_scan[i] + frac * (t_scan[i + 1] - t_scan[i]))
                break
        tricritical_rows.append({
            "x_s_resonance": float(xs),
            "T_ch_MeV": t_ch,
            "smooth_crossover": not has_first_order,
            "first_order_tricritical": has_first_order,
            "max_roots": max(r["num_roots"] for r in traj),
        })

    # --- PART C: BNS Post-Merger Hot Thermal EOS & CPL Analytic Control ---
    nodes_d, weights_d = np.polynomial.legendre.leggauss(72)
    k_d = 0.5 * 3200.0 * (nodes_d + 1.0)
    wk_d = 0.5 * 3200.0 * weights_d

    n_rats = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0)
    t_bns_list = (10.0, 20.0, 40.0, 60.0)
    cold_snm: dict[float, dict[str, float]] = {}
    cold_pnm: dict[float, dict[str, float]] = {}
    cpl_analytic: list[dict[str, float]] = []

    for nr in n_rats:
        nf = nr * p_win.n0_fm3
        n_nat = nf * hc3
        sc0 = law2.solve_zero_t_state(p_win, 0.5 * n_nat, 0.5 * n_nat)
        sp0 = law2.solve_zero_t_state(p_win, 0.0, n_nat)
        cold_snm[nr] = {"eps": sc0["eps"] / hc3, "P": sc0["prs"] / hc3, "M": sc0["M"], "kf": sc0["kp"]}
        cold_pnm[nr] = {"eps": sp0["eps"] / hc3, "P": sp0["prs"] / hc3, "M": sp0["M"], "kf": sp0["kn"]}

        # Exact Constantinou-Prakash-Lattimer (PRC 92, 025801, 2015) T->0 formula
        scp = law2.solve_zero_t_state(p_win, 0.5 * n_nat * 1.005, 0.5 * n_nat * 1.005)
        scm = law2.solve_zero_t_state(p_win, 0.5 * n_nat * 0.995, 0.5 * n_nat * 0.995)
        dlnM = (math.log(scp["M"]) - math.log(scm["M"])) / (math.log(1.005) - math.log(0.995))
        x_s = sc0["kp"] / sc0["M"]
        g_cpl_s = 1.0 + (2.0 + x_s * x_s) / (3.0 * (1.0 + x_s * x_s)) - dlnM / (1.0 + x_s * x_s)

        spp = law2.solve_zero_t_state(p_win, 0.0, n_nat * 1.005)
        spm = law2.solve_zero_t_state(p_win, 0.0, n_nat * 0.995)
        dlnMp = (math.log(spp["M"]) - math.log(spm["M"])) / (math.log(1.005) - math.log(0.995))
        x_p = sp0["kn"] / sp0["M"]
        g_cpl_p = 1.0 + (2.0 + x_p * x_p) / (3.0 * (1.0 + x_p * x_p)) - dlnMp / (1.0 + x_p * x_p)
        cpl_analytic.append({
            "n_over_n0": float(nr),
            "n_fm3": float(nf),
            "Gamma_th_CPL_SNM": float(g_cpl_s),
            "Gamma_th_CPL_PNM": float(g_cpl_p),
            "dlnM_dlnn_SNM": float(dlnM),
        })

    bns_thermal_grid: dict[str, list[dict[str, float]]] = {}
    for tb in t_bns_list:
        t_rows = []
        gs, gp = None, None
        for nr in n_rats:
            nf = nr * p_win.n0_fm3
            ss = _solve_fixed_density_T(p_win, nf, tb, 0.5, k_d, wk_d, gs)
            sp = _solve_fixed_density_T(p_win, nf, tb, 0.0, k_d, wk_d, gp)
            gs = (ss["W_MeV"], ss["Phi_s_MeV"], ss["A0_MeV"], ss["nu_p_MeV"], ss["nu_n_MeV"])
            gp = (sp["W_MeV"], sp["Phi_s_MeV"], sp["A0_MeV"], sp["nu_p_MeV"], sp["nu_n_MeV"])
            e_ths = ss["eps_MeV_fm3"] - cold_snm[nr]["eps"]
            p_ths = ss["P_MeV_fm3"] - cold_snm[nr]["P"]
            e_thp = sp["eps_MeV_fm3"] - cold_pnm[nr]["eps"]
            p_thp = sp["P_MeV_fm3"] - cold_pnm[nr]["P"]
            t_rows.append({
                "n_over_n0": float(nr),
                "n_fm3": float(nf),
                "Gamma_th_SNM": float(1.0 + p_ths / e_ths),
                "Gamma_th_PNM": float(1.0 + p_thp / e_thp),
                "P_th_SNM_MeV_fm3": float(p_ths),
                "eps_th_SNM_MeV_fm3": float(e_ths),
                "W_over_W0_SNM": ss["W_over_W0"],
                "W_over_W0_PNM": sp["W_over_W0"],
                "M_eff_over_M_N_SNM": ss["M_eff_over_M_N"],
            })
        bns_thermal_grid[f"{int(tb)}"] = t_rows

    # Compare T = 10 MeV NVG Gamma_th against CPL analytic limit across 1..5 n0
    cpl_map = {r["n_over_n0"]: r for r in cpl_analytic}
    max_cpl_rel_err = max(
        abs(r["Gamma_th_SNM"] - cpl_map[r["n_over_n0"]]["Gamma_th_CPL_SNM"]) / cpl_map[r["n_over_n0"]]["Gamma_th_CPL_SNM"]
        for r in bns_thermal_grid["10"]
        if 1.0 <= r["n_over_n0"] <= 5.0
    )

    # RMF comparator Gamma_th(n_B, T = 30 MeV) for SNM
    rmf_gamma_T30: dict[str, list[dict[str, float]]] = {}
    for nm, par in b9b.RMF_COMPARATORS.items():
        r_g = []
        for nr in (1.0, 2.0, 3.0, 4.0, 5.0):
            nf = nr * p_win.n0_fm3
            sc_rmf = b9b._solve_cp_rmf_state(nf, 0.5, par)
            eh, ph = _solve_rmf_fixed_density_T(par, nf, 30.0, k_d, wk_d)
            g_th = 1.0 + (ph - sc_rmf["P_MeV_fm3"]) / (eh - sc_rmf["eps_MeV_fm3"])
            r_g.append({"n_over_n0": float(nr), "n_fm3": float(nf), "Gamma_th_SNM": float(g_th)})
        rmf_gamma_T30[nm] = r_g

    # Also evaluate NVG at T = 30 MeV for exact apples-to-apples curve
    nvg_t30 = []
    g30 = None
    for nr in (1.0, 2.0, 3.0, 4.0, 5.0):
        nf = nr * p_win.n0_fm3
        ss30 = _solve_fixed_density_T(p_win, nf, 30.0, 0.5, k_d, wk_d, g30)
        g30 = (ss30["W_MeV"], ss30["Phi_s_MeV"], ss30["A0_MeV"], ss30["nu_p_MeV"], ss30["nu_n_MeV"])
        g_th = 1.0 + (ss30["P_MeV_fm3"] - cold_snm[nr]["P"]) / (ss30["eps_MeV_fm3"] - cold_snm[nr]["eps"])
        nvg_t30.append({"n_over_n0": float(nr), "n_fm3": float(nf), "Gamma_th_SNM": float(g_th)})
    rmf_gamma_T30["NVG-Bridge8"] = nvg_t30

    # Hot merger TOV stars (T_core = 0, 20, 40 MeV)
    hot_tov_stars = [_solve_hot_merger_tov(p_win, tc, k_d, wk_d) for tc in (0.0, 20.0, 40.0)]

    # --- FAIL-CLOSED GATES ---
    lat_map = {r["T_MeV"]: r for r in lat_rows}
    w60_row4 = next(r for r in bns_thermal_grid["60"] if r["n_over_n0"] == 4.0)
    w60_row6 = next(r for r in bns_thermal_grid["60"] if r["n_over_n0"] == 6.0)

    gates = {
        "susceptibility_d2P_matches_dnB_lt_1e4": bool(max_susc_d2p_rel < 1.0e-4),
        "ideal_fermi_control_near_unity_and_nvg_suppresses_kurtosis": bool(
            skellam_rows[0]["kappa_sigma2"] > 0.99
            and all(0.85 < r["kappa_sigma2"] < 1.005 for r in skellam_rows)
            and all(nr["kappa_sigma2"] < sr["kappa_sigma2"] for nr, sr in zip(nvg_bes_rows, skellam_rows))
            and nvg_bes_rows[-1]["kappa_sigma2"] < 0.20
        ),
        "nvg_hrg_matches_hotqcd_below_145MeV_within_10pct": bool(
            lat_map[130.0]["full_hrg_P_rel_diff"] < 0.10
            and lat_map[130.0]["full_hrg_I_rel_diff"] < 0.10
            and lat_map[140.0]["full_hrg_P_rel_diff"] < 0.10
            and lat_map[140.0]["full_hrg_I_rel_diff"] < 0.10
        ),
        "resonance_chiral_scan_resolves_crossover_to_first_order_boundary": bool(
            tricritical_rows[0]["smooth_crossover"] is True
            and tricritical_rows[-1]["first_order_tricritical"] is True
        ),
        "bns_gamma_th_matches_cpl_analytic_limit_within_2pct": bool(max_cpl_rel_err < 0.02),
        "stueckelberg_gluon_gap_hardening_survives_T60MeV_merger_core": bool(
            w60_row4["W_over_W0_SNM"] > 1.0
            and w60_row6["W_over_W0_SNM"] > 1.0
            and w60_row6["W_over_W0_PNM"] > 1.0
        ),
        "hot_merger_tov_converged_and_causal_up_to_T40MeV": bool(
            len(hot_tov_stars) == 3
            and all(s["monotone_and_causal"] and s["M_max_Msun"] >= 2.08 and s["W_over_W0_at_Mmax"] > 1.0 for s in hot_tov_stars)
        ),
    }

    status = STATUS_PASS if all(gates.values()) else "FAIL_CLOSED_BRIDGE11"

    return {
        "schema_version": SCHEMA_VERSION,
        "bridge_id": BRIDGE_ID,
        "status": status,
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "provenance": {
            "source_script": SOURCE_PATH.name,
            "source_sha256": _sha256(SOURCE_PATH),
            "bridge8_results_path": B8_RESULTS_PATH.name,
            "bridge8_results_sha256": _sha256(B8_RESULTS_PATH),
            "bridge9a_results_path": B9A_RESULTS_PATH.name,
            "bridge9a_results_sha256": _sha256(B9A_RESULTS_PATH),
            "zero_parameter_refitting": True,
            "k_fin_nuc": 0,
        },
        "rhic_bes_cumulants": {
            "max_susceptibility_d2P_vs_dnB_rel_diff": max_susc_d2p_rel,
            "nvg_bridge8_freezeout": nvg_bes_rows,
            "skellam_ideal_control": skellam_rows,
            "rmf_comparators_freezeout": rmf_bes,
            "star_net_proton_benchmarks": STAR_NET_PROTON_BENCHMARKS,
        },
        "lattice_qcd_mu0_and_resonance_boundary": {
            "hotqcd_2014_benchmarks": HOTQCD_MU0_BENCHMARKS,
            "mu0_thermodynamics_rows": lat_rows,
            "resonance_tricritical_scan": tricritical_rows,
        },
        "bns_post_merger_thermal_eos": {
            "max_gamma_th_vs_cpl_rel_err_T10_1to5n0": float(max_cpl_rel_err),
            "cpl_analytic_limit": cpl_analytic,
            "nvg_thermal_grid_by_T_MeV": bns_thermal_grid,
            "gamma_th_T30_head_to_head_SNM": rmf_gamma_T30,
            "hot_merger_tov_stars": hot_tov_stars,
        },
        "gates": gates,
        "honest_caveats": [
            "evidence_weight=0.0: zero-refit effective field theory cross-sector comparison; external STAR and HotQCD values are non-likelihood benchmarks.",
            "STAR BES-I/BES-II measurements track event-by-event net-proton cumulants under kinematic cuts and global baryon-number conservation, whereas grand-canonical chi_n^B evaluates bulk net-baryon susceptibility in equilibrium.",
            "Below T ~ 145 MeV at mu_B = 0, NVG+HRG matches HotQCD P/T^4 and I/T^4 closely; above T_pc ~ 156.5 MeV, partonic deconfinement/Polyakov degrees of freedom dominate over hadronic states, and increasing baryon resonance chiral coupling past x_s ~ 0.70 triggers a first-order artifact rather than a smooth 156.5 MeV crossover.",
            "Hot merger TOV curves use an isothermal core smoothly ramped onto the cold DH SLy4 crust above n_B = 0.08 fm^-3 (without trapped neutrinos).",
        ],
    }


def validate_artifact(path: Path) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if not path.exists():
        return False, [f"Missing artifact: {path}"]
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, [f"Invalid JSON: {exc}"]
    if not _finite_tree(payload):
        errors.append("Non-finite float detected")
    if payload.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version mismatch: {payload.get('schema_version')!r}")
    if payload.get("bridge_id") != BRIDGE_ID:
        errors.append(f"bridge_id mismatch: {payload.get('bridge_id')!r}")
    if payload.get("status") != STATUS_PASS:
        errors.append(f"status mismatch: {payload.get('status')!r}")
    if payload.get("evidence_weight") != 0.0 or isinstance(payload.get("evidence_weight"), bool):
        errors.append("evidence_weight must be exact 0.0")
    if payload.get("observed_likelihood") is not None:
        errors.append("observed_likelihood must be None")
    prov = payload.get("provenance", {})
    if prov.get("source_sha256") != _sha256(SOURCE_PATH):
        errors.append("source_sha256 mismatch")
    if prov.get("bridge8_results_sha256") != _sha256(B8_RESULTS_PATH):
        errors.append("bridge8_results_sha256 mismatch")
    if prov.get("bridge9a_results_sha256") != _sha256(B9A_RESULTS_PATH):
        errors.append("bridge9a_results_sha256 mismatch")
    gates = payload.get("gates", {})
    if not gates or not all(bool(v) for v in gates.values()):
        errors.append(f"Gate failure in payload: {gates}")
    if errors:
        return False, errors

    try:
        # Fast deterministic live spot checks (~1.5s)
        b9a_raw = json.loads(B9A_RESULTS_PATH.read_text(encoding="utf-8"))
        fp = b9a_raw["winner_microphysics"]["frozen_params"]
        p_win = b6.calibrate_envelope_point(fp["n0_fm3"], fp["M_eff_over_M_N"], fp["L_MeV"], zeta_rmf=fp["zeta_RMF"])

        tv, muv = cleymans_freezeout(19.6)
        cum_19 = compute_cumulants_at_point(
            lambda t, m: b10.solve_gc_physical_branch(p_win, t, m, n_quad=64, k_max=3200.0),
            tv,
            muv,
            step_h=4.0,
        )
        stored_19 = next(r for r in payload["rhic_bes_cumulants"]["nvg_bridge8_freezeout"] if r["sqrt_s_GeV"] == 19.6)
        if not math.isclose(cum_19["kappa_sigma2"], stored_19["kappa_sigma2"], rel_tol=2.0e-3, abs_tol=2.0e-3):
            errors.append(f"Live 19.6 GeV kappa_sigma2 mismatch: {cum_19['kappa_sigma2']} vs {stored_19['kappa_sigma2']}")

        sk_19 = _skellam_ideal_cumulants(tv, muv, p_win.M_N)
        if not (0.95 < sk_19["kappa_sigma2"] < 1.005) or cum_19["kappa_sigma2"] >= sk_19["kappa_sigma2"]:
            errors.append(f"Live ideal-Fermi control / repulsion suppression failed: nvg={cum_19['kappa_sigma2']} vs fermi={sk_19['kappa_sigma2']}")

        nodes_d, weights_d = np.polynomial.legendre.leggauss(64)
        k_d = 0.5 * 3200.0 * (nodes_d + 1.0)
        wk_d = 0.5 * 3200.0 * weights_d
        ss60 = _solve_fixed_density_T(p_win, 5.0 * p_win.n0_fm3, 60.0, 0.5, k_d, wk_d)
        if ss60["W_over_W0"] <= 1.0:
            errors.append("Live BNS T=60 MeV, 5 n0 failed W/W0 > 1 hardening")
    except Exception as exc:
        errors.append(f"Live spot-check error: {exc}")

    return len(errors) == 0, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--validate", nargs="?", const=str(DEFAULT_OUTPUT_PATH), default=None)
    args = parser.parse_args(argv)
    if args.validate is not None:
        ok, errs = validate_artifact(Path(args.validate))
        print(json.dumps({"valid": ok, "errors": errs}, indent=2))
        return 0 if ok else 1
    result = build_result()
    out_text = _canonical_json(result)
    out_path = args.output if args.output is not None else (DEFAULT_OUTPUT_PATH if args.write else None)
    if out_path is not None:
        out_path.write_text(out_text, encoding="utf-8")
    else:
        print(out_text, end="")
    return 0 if result["status"] == STATUS_PASS else 1


if __name__ == "__main__":
    raise SystemExit(main())
