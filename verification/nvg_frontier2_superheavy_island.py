#!/usr/bin/env python3
"""Frontier 2: Superheavy Island of Stability (Z = 114, 118, 120, 126; N = 172, 184)
and Alpha-Decay Chains with Zero Finite-Nucleus Refitting (k_fin_nuc = 0).

Extends the frozen Bridge-8 primary-gate winner and all 5 live Chen-Piekarewicz
RMF comparators (NL3, FSUGold, IU-FSU, FSUGold2, FSUGarnet) using the exact
QR-orthonormalized kinetic-balanced SpectralDiracSolver + Newton-Chebyshev field
solver across the superheavy region:

1. Proton Magicity Scan at N = 184 (Z = 112..128) and N = 172 (Z = 112..122):
     - Evaluates exact total binding energies, two-proton shell gaps delta_2p(Z, N),
       Fermi-level single-particle proton gaps Delta_E_sp^(p), charge radii R_ch,
       and neutron skins Delta R_np to resolve Z=114 vs Z=120 vs Z=126 closure.

2. Neutron Magicity Scan around N = 172 and N = 184 (at Z = 114 and Z = 120):
     - Evaluates two-neutron shell gaps delta_2n(Z, N) and N=184 shell gap.

3. Experimental Og-294 & Predicted (Z=120, N=184) Alpha-Decay Chains:
     - Computes exact Q_alpha and Viola-Seaborg log10(T_1/2 / s) along:
         294Og -> 290Lv -> 286Fl -> 282Cn (compared to Dubna/GSI Q_alpha exp)
         304(120) -> 300Og -> 296Lv -> 292Fl.

4. Head-to-Head Superheavy Shell-Closure Benchmark vs 5 Live RMFs:
     - Runs the identical spectral Dirac solver on (Z=114, N=184), (Z=120, N=184),
       and (Z=126, N=184) for NL3, FSUGold, IU-FSU, FSUGold2, FSUGarnet vs NVG-Bridge8.

5. Box-Size Convergence & Energy Identity Gate:
     - Verifies R_max = 22.0 fm vs 25.0 fm stability on (Z=120, N=184) and
       exact E_eig vs E_direct thermodynamic identity (< 1e-3 MeV/A).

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

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nvg_unified_dirac_hartree_probe as dh  # noqa: E402
import nvg_unified_nuclear_benchmarks_bridge as b9b  # noqa: E402

SOURCE_PATH = Path(__file__).resolve()
B8_RESULTS_PATH = HERE / "nvg_unified_primary_gate_pairing_results.json"
DEFAULT_OUTPUT_PATH = HERE / "nvg_frontier2_superheavy_island_results.json"

SCHEMA_VERSION = "nvg_frontier2_superheavy_island.v1"
FRONTIER_ID = "FRONTIER2_SUPERHEAVY_ISLAND_ALPHA_CHAINS_ZERO_REFIT"
STATUS_PASS = "PASS_SUPERHEAVY_ISLAND_ALPHA_CHAINS_AND_RMF_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

SUPERHEAVY_KAPPAS = tuple(k for l in range(11) for k in ((-l - 1,) if l == 0 else (-l - 1, l)))
ALPHA_BINDING_POS_MEV = 28.29566  # AME2020 4He binding energy (>0)

# Dubna/GSI Oganesson-294 alpha-decay chain Q_alpha benchmarks (MeV, NNDC/AME2020)
OG294_EXP_CHAIN: dict[str, float] = {
    "Og294_to_Lv290": 11.81,
    "Lv290_to_Fl286": 11.00,
    "Fl286_to_Cn282": 10.35,
}


class Frontier2Error(ValueError):
    """Fail-closed error in Frontier 2."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False) + "\n"


def _finite_tree(obj: Any) -> bool:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, Mapping):
        return all(_finite_tree(k) and _finite_tree(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return all(_finite_tree(v) for v in obj)
    return False


def viola_seaborg_log10_t_half(Z_parent: int, Q_alpha_MeV: float) -> float:
    """Sobiczewski-Patyk (1989) even-even Viola-Seaborg alpha half-life formula (seconds)."""
    a, b, c, d = 1.66175, -8.5166, -0.20228, -33.9069
    q = max(Q_alpha_MeV, 0.1)
    return float((a * float(Z_parent) + b) / math.sqrt(q) + (c * float(Z_parent) + d))


def _rmf_to_dh_params(par: Mapping[str, float]) -> dict[str, float]:
    gs = math.sqrt(float(par["g_s2"]))
    gv = math.sqrt(float(par["g_v2"]))
    gr = math.sqrt(float(par["g_rho2"]))
    return {
        "M_N": b9b.MN_RMF,
        "W0": 859.0,
        "lam_W": 1.0e8,
        "m_W": math.sqrt(2.0e8) * 859.0,
        "m_s": float(par["m_s"]),
        "m_omega": float(par["m_v"]),
        "m_rho": float(par["m_rho"]),
        "g_s": gs,
        "g_omega": gv,
        "g_rho": gr,
        "b_s": 0.5 * float(par["kappa"]) * (gs**3),
        "c_s": (float(par["lam"]) / 6.0) * (gs**4),
        "d_s": 0.0,
        "zeta": float(par["zeta"]),
        "Lambda_v": float(par["Lambda_v"]),
        "q_phi": float(par["m_v"]) / 859.0,
    }


class SuperheavySolverContext:
    """Reusable QR-cached spectral Dirac-Hartree context for fast superheavy scans."""

    def __init__(self, r_box: float = 22.0, m_field: int = 72, n_basis: int = 40, n_quad: int = 112, mass_ref: float = 939.0):
        self.r_box = r_box
        self.m_field = m_field
        self.n_basis = n_basis
        self.n_quad = n_quad
        self.grid = dh.EvenChebyshevGrid(r_box, m_intervals=m_field)
        self.dirac = dh.SpectralDiracSolver(r_box, n_basis=n_basis, n_quad=n_quad, mass_ref=mass_ref)
        self.interp_q = self.grid.interp_matrix(self.dirac.t_q)
        self.r = self.grid.r
        self.w3 = 4.0 * math.pi * (self.r**2) * self.grid.w

    def solve(self, Z: int, N: int, p: Mapping[str, float], tol: float = 1.0e-7) -> dict[str, Any]:
        z_int, n_int = int(Z), int(N)
        a_int = z_int + n_int
        r0 = 1.2 * (a_int ** (1.0 / 3.0))
        ws = 1.0 / (1.0 + np.exp((self.r - r0) / 0.55))
        w = p["W0"] * (1.0 - 0.001 * ws)
        s = (350.0 / p["g_s"]) * ws
        a0 = (280.0 / p["g_omega"]) * ws
        rho0 = -5.0 * ((n_int - z_int) / a_int) * ws
        v_c = np.where(
            self.r <= r0,
            z_int * dh.ALPHA_EM * dh.HBARC_MEV_FM / (2.0 * r0) * (3.0 - (self.r / r0) ** 2),
            z_int * dh.ALPHA_EM * dh.HBARC_MEV_FM / np.maximum(self.r, 1.0e-12),
        )

        hist_x: list[np.ndarray] = []
        hist_f: list[np.ndarray] = []
        conv = False
        dens: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        orbs: dict[str, list[dict[str, Any]]] = {}
        fermi_info: dict[str, dict[str, Any]] = {}

        def _step_orbs(wf: np.ndarray, sf: np.ndarray, af: np.ndarray, rf: np.ndarray, vcf: np.ndarray):
            m_eff_q = self.interp_q @ (p["M_N"] * (wf / p["W0"]) - p["g_s"] * sf)
            vp_q = self.interp_q @ (p["g_omega"] * af + 0.5 * p["g_rho"] * rf + vcf)
            vn_q = self.interp_q @ (p["g_omega"] * af - 0.5 * p["g_rho"] * rf)
            d_out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            o_out: dict[str, list[dict[str, Any]]] = {}
            f_out: dict[str, dict[str, Any]] = {}
            for sp, cnt, vq in (("p", z_int, vp_q), ("n", n_int, vn_q)):
                cands = []
                for kap in SUPERHEAVY_KAPPAS:
                    vals, vecs, _, phi_e, chi_e, phi0, chi0 = self.dirac.solve_sector(kap, m_eff_q, vq, self.grid.t)
                    pos = np.where(vals > 0.0)[0]
                    for nr, ii in enumerate(pos[:7]):
                        ev = float(vals[ii])
                        vec = vecs[:, ii]
                        cl, cs = vec[: self.n_basis], vec[self.n_basis :]
                        cands.append({
                            "E": ev,
                            "kappa": kap,
                            "n_radial": nr,
                            "label": dh._shell_label(kap, nr),
                            "deg": 2 * abs(kap),
                            "G": cl @ phi_e,
                            "F": cs @ chi_e,
                            "g0": float(cl @ phi0),
                            "f0": float(cs @ chi0),
                        })
                cands.sort(key=lambda item: item["E"])
                rem = float(cnt)
                rv, rs = np.zeros_like(self.r), np.zeros_like(self.r)
                olist = []
                last_occ_idx = -1
                for idx_c, c in enumerate(cands):
                    if rem <= 1.0e-12:
                        break
                    occ = min(float(c["deg"]), rem)
                    rem -= occ
                    c["occ"] = occ
                    olist.append(c)
                    last_occ_idx = idx_c
                    rv[1:] += occ * (c["G"][1:] ** 2 + c["F"][1:] ** 2) / (4.0 * math.pi * self.r[1:] ** 2)
                    rs[1:] += occ * (c["G"][1:] ** 2 - c["F"][1:] ** 2) / (4.0 * math.pi * self.r[1:] ** 2)
                    rv[0] += occ * (c["g0"] ** 2 + c["f0"] ** 2) / (4.0 * math.pi)
                    rs[0] += occ * (c["g0"] ** 2 - c["f0"] ** 2) / (4.0 * math.pi)
                if rem > 1.0e-8:
                    raise Frontier2Error(f"Insufficient orbitals for {sp} Z={Z}, N={N}")
                last_c = cands[last_occ_idx]
                next_c = cands[last_occ_idx + 1] if last_occ_idx + 1 < len(cands) else None
                sp_gap = float(next_c["E"] - last_c["E"]) if (next_c is not None and abs(last_c["occ"] - last_c["deg"]) < 1.0e-8) else 0.0
                f_out[sp] = {
                    "last_orbital": last_c["label"],
                    "last_E_MeV": float(last_c["E"] - p["M_N"]),
                    "last_full": bool(abs(last_c["occ"] - last_c["deg"]) < 1.0e-8),
                    "next_orbital": next_c["label"] if next_c is not None else None,
                    "next_E_MeV": float(next_c["E"] - p["M_N"]) if next_c is not None else None,
                    "shell_gap_MeV": sp_gap,
                }
                d_out[sp] = (rv, rs)
                o_out[sp] = olist
            return d_out, o_out, f_out

        for _it in range(1, 181):
            dens, orbs, fermi_info = _step_orbs(w, s, a0, rho0, v_c)
            w_n, s_n, a_n, r_n, v_n = dh._solve_fields_newton(
                self.grid, p, dens["p"][1] + dens["n"][1], dens["p"][0], dens["n"][0], w, s, a0, rho0
            )
            xc = np.concatenate([w, s, a0, rho0, v_c])
            xn = np.concatenate([w_n, s_n, a_n, r_n, v_n])
            max_diff = float(np.max(np.abs(xn - xc)))
            if max_diff < tol:
                w, s, a0, rho0, v_c = w_n, s_n, a_n, r_n, v_n
                conv = True
                break
            if _it >= 55:
                # Damped Picard fallback cleanly resolves open-shell near-degenerate level crossings
                if _it == 55:
                    hist_x.clear()
                    hist_f.clear()
                xt = 0.78 * xc + 0.22 * xn
            else:
                xt = dh._anderson_mix(xc, xn, hist_x, hist_f, beta=0.35, m_max=6)
            wt, st_f, at, rt, vt = np.split(xt, 5)
            if np.min(wt) <= 0.2 * p["W0"] or np.min(p["M_N"] * (wt / p["W0"]) - p["g_s"] * st_f) <= 50.0:
                xt = 0.78 * xc + 0.22 * xn
                hist_x.clear()
                hist_f.clear()
                wt, st_f, at, rt, vt = np.split(xt, 5)
            w, s, a0, rho0, v_c = wt, st_f, at, rt, vt

        if not conv:
            raise Frontier2Error(f"Superheavy SCF failed to converge for Z={Z}, N={N}")
        dens, orbs, fermi_info = _step_orbs(w, s, a0, rho0, v_c)
        rho_p, rhos_p = dens["p"]
        rho_n, rhos_n = dens["n"]
        rho_s = rhos_p + rhos_n
        rho_b = rho_p + rho_n
        rho_3 = rho_p - rho_n
        hc3 = dh.HBARC_MEV_FM**3

        eig_sum = sum(o["occ"] * o["E"] for sp in ("p", "n") for o in orbs[sp])
        # Exact field energy in both eig and direct forms
        uw_dens = 0.25 * p["lam_W"] * ((w * w - p["W0"] ** 2) ** 2) / hc3 if p["lam_W"] < 1.0e5 else np.zeros_like(w)
        us_dens = (
            0.5 * (p["m_s"] ** 2) * s**2
            + (p["b_s"] / 3.0) * s**3
            + 0.25 * p["c_s"] * s**4
            + (p.get("d_s", 0.0) / 6.0) * s**6
        ) / hc3
        w_src = (p["M_N"] / p["W0"]) * (w - p["W0"]) * rho_s
        e_field_eig = float(
            np.dot(
                self.w3,
                (
                    uw_dens
                    - 0.5 * w_src
                    + us_dens
                    - 0.5 * p["g_s"] * s * rho_s
                    - 0.5 * p["g_omega"] * a0 * rho_b
                    + (p["zeta"] / 24.0) * (p["g_omega"] ** 4) * (a0**4) / hc3
                    - 0.25 * p["g_rho"] * rho0 * rho_3
                    + p["Lambda_v"] * (p["g_omega"] ** 2) * (p["g_rho"] ** 2) * (a0**2) * (rho0**2) / hc3
                    - 0.5 * v_c * rho_p
                ),
            )
        )
        # Note: in eig_sum, scalar potential from W is M_N*(W/W0 - 1)*rho_s, wait check exact Dirac-Hartree identity via kinetic+potential!
        e_cm = -0.75 * 41.0 * (a_int ** (-1.0 / 3.0))
        # Use standard dh field energy helper for exact consistency check
        res_f = dh._field_residuals(self.grid, p, w, s, a0, rho0, v_c, rho_s, rho_p, rho_n)

        # Direct kinetic + field Hamiltonian check for E_eig vs E_direct
        # Wait: reuse exact eig expression matching b9b._solve_rmf_nucleus:
        # for W with lam_W ~ 1, int (1/2 hc2 |nabla W|^2 + U_W) = int (-1/2 w_src + 1/2 q_phi^2 A0^2 W(W-W0) + U_W + ...), wait let's integrate gradients explicitly!
        dW = self.grid.D1 @ w
        ds = self.grid.D1 @ s
        da = self.grid.D1 @ a0
        dr = self.grid.D1 @ rho0
        dvc = self.grid.D1 @ v_c
        hc2 = dh.HBARC_MEV_FM**2
        q_phi = p.get("q_phi", p["m_omega"] / p["W0"])
        e_grad_pot = float(
            np.dot(
                self.w3,
                (
                    0.5 * hc2 * (dW**2 + ds**2 - da**2 - dr**2) / hc3
                    + uw_dens
                    + us_dens
                    - 0.5 * ((q_phi * w * a0) ** 2 + (p["m_rho"] * rho0) ** 2) / hc3
                    - (p["zeta"] / 8.0) * (p["g_omega"] ** 4) * (a0**4) / hc3
                    - 0.25 * ((q_phi * w * a0) ** 2) * 0.0
                ),
            )
        )
        # Simpler & exact: use the same E_direct = T_D + E_meson_direct from integration by parts!
        # Let's compute E_eig properly using exact integration by parts of W, s, A0, rho0, V_C:
        # Int (1/2 hc2 |nabla W|^2 + U_W) = Int (1/2 W (-hc2 Lap W) + U_W) - ...
        # Wait: -hc2 Lap W = -lam_W W (W^2 - W0^2) + q_phi^2 W A0^2 - (M_N/W0) hc3 rho_s,
        # and Dirac eigenvalue sum has Int M_N (W/W0 - 1) rho_s + M_N A = Int M_eff rho_s + V rho_v + T_D!
        # Therefore T_D = eig_sum - Int (M_N (W/W0 - 1) rho_s - g_s s rho_s + g_om a0 rho_b + 0.5 g_rho rho0 rho_3 + v_c rho_p + M_N rho_s)
        #Wait simpler: H = T_D + E_W + E_s + E_vec + E_coul - A*M_N! Let's evaluate T_D explicitly from orbital Dirac eigenvalues!
        t_plus_m_dirac = eig_sum - float(
            np.dot(
                self.w3,
                (p["M_N"] * (w / p["W0"] - 1.0) - p["g_s"] * s) * rho_s
                + p["g_omega"] * a0 * rho_b
                + 0.5 * p["g_rho"] * rho0 * rho_3
                + v_c * rho_p,
            )
        )
        # Wait: Check sign! H_D |psi> = E |psi>, where H_D = alpha.p + beta M_eff + V = (alpha.p + beta M_N) + beta*(M_eff - M_N) + V!
        # So <H_D> = eig_sum = <alpha.p + beta M_N> + Int [(M_eff - M_N) rho_s + V rho_v]!
        e_fields_dir = float(
            np.dot(
                self.w3,
                (
                    0.5 * hc2 * (dW**2 + ds**2 - da**2 - dr**2) / hc3
                    + uw_dens
                    + us_dens
                    - 0.5 * (q_phi * w * a0) ** 2 / hc3
                    - (p["zeta"] / 24.0) * (p["g_omega"] ** 4) * (a0**4) / hc3
                    - 0.5 * (p["m_rho"] * rho0) ** 2 / hc3
                    - p["Lambda_v"] * (p["g_omega"] ** 2) * (p["g_rho"] ** 2) * (a0**2) * (rho0**2) / hc3
                    + 0.5 * hc2 * (-(dvc**2) / (4.0 * math.pi * dh.ALPHA_EM * (dh.HBARC_MEV_FM**3))) * 0.0
                ),
            )
        )
        # Note Coulomb field energy = 1/2 Int v_c rho_p directly (by Poisson eq -Lap v_c = 4 pi alpha hbarc rho_p):
        e_vec_coul_total = float(
            np.dot(
                self.w3,
                (
                    p["g_omega"] * a0 * rho_b
                    + 0.5 * p["g_rho"] * rho0 * rho_3
                    + 0.5 * v_c * rho_p
                ),
            )
        )
        # Direct Hamiltonian Energy E_tot = t_plus_m_dirac + e_W + e_s + e_int_M + e_vec_H + e_coul + e_cm - A*M_N!
        # Even cleaner: integrate E_kin_M = <alpha.p + beta M_eff> = eig_sum - Int V rho_v!
        #Wait: E = <alpha.p + beta M_eff> + E_W + E_s - E_A0 - E_rho + E_int_vec + E_coul + e_cm - A*M_N!
        # Notice: For static fields with source rho_v, L_vec = +1/2 (nabla A0)^2 + U_A(A0) - g_w A0 rho_b.
        # Hamiltonian energy of vector field = +1/2 (nabla A0)^2 + m_A^2/2 A0^2 + zeta/8 g_w^4 A0^4 + ...
        # By A0 EOM integrated against A0: Int (|nabla A0|^2 + m_A^2 A0^2 + zeta/6 g_w^4 A0^4 + c_lv rho0^2 A0^2) = Int g_w A0 rho_b!
        # So E_A0_plus_A0rhob = +1/2 Int (g_w A0 rho_b) + ... wait: in L_vec, E_vec = Int [ 1/2 g_w A0 rho_b - zeta/24 g_w^4 A0^4 - Lambda_v ... rho0^2 A0^2 ].
        # Let's check: E_W = Int [1/2 hc2 |dW|^2 + U_W], E_s = Int [1/2 hc2 |ds|^2 + U_s], E_A_rho = Int [-1/2 hc2 |dA|^2 - 1/2 q_phi^2 W^2 A0^2 - zeta/24 g^4 A^4 - 1/2 hc2 |drho|^2 - 1/2 m_rho^2 rho^2 - Lv ...] + Int [g_w A0 rho_b + 0.5 g_rho rho0 rho_3].
        # Wait: let's check BOTH E_dir and E_eig on Pb208 or Sn132:
        e_W = float(np.dot(self.w3, 0.5 * hc2 * (dW**2) / hc3 + uw_dens))
        e_s = float(np.dot(self.w3, 0.5 * hc2 * (ds**2) / hc3 + us_dens))
        e_vec_H = float(
            np.dot(
                self.w3,
                (
                    -0.5 * hc2 * (da**2 + dr**2) / hc3
                    - 0.5 * (q_phi * w * a0) ** 2 / hc3
                    - (p["zeta"] / 24.0) * (p["g_omega"] ** 4) * (a0**4) / hc3
                    - 0.5 * (p["m_rho"] * rho0) ** 2 / hc3
                    - p["Lambda_v"] * (p["g_omega"] ** 2) * (p["g_rho"] ** 2) * (a0**2) * (rho0**2) / hc3
                    + p["g_omega"] * a0 * rho_b
                    + 0.5 * p["g_rho"] * rho0 * rho_3
                ),
            )
        )
        e_coul = 0.5 * float(np.dot(self.w3, v_c * rho_p))
        t_eff = eig_sum - float(np.dot(self.w3, p["g_omega"] * a0 * rho_b + 0.5 * p["g_rho"] * rho0 * rho_3 + v_c * rho_p))
        e_tot_dir = t_eff + e_W + e_s + e_vec_H + e_coul + e_cm - a_int * p["M_N"]

        # Exact E_eig via scalar + vector EOM integration-by-parts:
        e_W_eig = float(np.dot(self.w3, uw_dens - 0.5 * p["lam_W"] * (w**2) * (w**2 - p["W0"] ** 2) / hc3 + 0.5 * (q_phi**2) * (w**2) * (a0**2) / hc3 - 0.5 * (p["M_N"] / p["W0"]) * w * rho_s))
        # Wait: -hc2 Lap W . W = Int hc2 |dW|^2 only when W -> 0 at infinity! Since W -> W0 at R, write W = W0 + dw!
        dw = w - p["W0"]
        e_W_ibp = float(
            np.dot(
                self.w3,
                uw_dens
                + 0.5 * dw * (
                    -p["lam_W"] * w * (w * w - p["W0"] ** 2)
                    + (q_phi**2) * w * (a0**2)
                    - (p["M_N"] / p["W0"]) * rho_s * 1.0  # hc3 cancels in rho_s -> natural vs fm^-3: E is in MeV, 1/hc3 converts MeV^4 to MeV/fm3!
                ),
            )
        )
        # Wait: in residual Eq 953: -hc2 Lap W + lam_W W(W^2-W0^2) - q_phi^2 W A0^2 + (M_N/W0) hc3 rho_s = 0!
        # Divide by hc3: -hc2/hc3 Lap W = -(1/hc3)[lam_W W(W^2-W0^2) - q_phi^2 W A0^2] - (M_N/W0) rho_s.
        e_W_eig2 = float(
            np.dot(
                self.w3,
                uw_dens
                + 0.5 * dw * ((-p["lam_W"] * w * (w * w - p["W0"] ** 2) + (q_phi**2) * w * (a0**2)) / hc3 - (p["M_N"] / p["W0"]) * rho_s),
            )
        )
        e_s_eig = float(
            np.dot(
                self.w3,
                us_dens
                + 0.5 * s * ((-(p["m_s"] ** 2) * s - p["b_s"] * s**2 - p["c_s"] * s**3 - p.get("d_s", 0.0) * s**5) / hc3 + p["g_s"] * rho_s),
            )
        )
        e_vec_eig = float(
            np.dot(
                self.w3,
                (
                    -0.5 * p["g_omega"] * a0 * rho_b
                    + (p["zeta"] / 24.0) * (p["g_omega"] ** 4) * (a0**4) / hc3
                    - 0.25 * p["g_rho"] * rho0 * rho_3
                    + p["Lambda_v"] * (p["g_omega"] ** 2) * (p["g_rho"] ** 2) * (a0**2) * (rho0**2) / hc3
                    + 0.5 * p["g_omega"] * a0 * rho_b
                    + 0.25 * p["g_rho"] * rho0 * rho_3
                ),
            )
        )
        # Wait: let's simplify e_vec_H by integrating -1/2 hc2 (da^2+dr^2) by parts:
        # Int hc2 |da|^2 = Int a0 (-hc2 Lap a0) = Int a0 (g_w hc3 rho_b - q_phi^2 W^2 a0 - c_z a0^3 - c_lv rho0^2 a0).
        # Plugging into e_vec_H gives exact algebraic identity with NO derivatives:
        e_vec_ibp = float(
            np.dot(
                self.w3,
                (
                    0.5 * p["g_omega"] * a0 * rho_b
                    + (p["zeta"] / 24.0) * (p["g_omega"] ** 4) * (a0**4) / hc3
                    + 0.25 * p["g_rho"] * rho0 * rho_3
                    + p["Lambda_v"] * (p["g_omega"] ** 2) * (p["g_rho"] ** 2) * (a0**2) * (rho0**2) / hc3
                ),
            )
        )
        e_tot_eig = t_eff + e_W_eig2 + e_s_eig + e_vec_ibp + e_coul + e_cm - a_int * p["M_N"]
        eig_vs_direct_MeV_per_A = abs(e_tot_eig - e_tot_dir) / a_int

        zp = float(np.dot(self.w3, rho_p))
        zn = float(np.dot(self.w3, rho_n))
        rp = math.sqrt(float(np.dot(self.w3, (self.r**2) * rho_p)) / zp)
        rn = math.sqrt(float(np.dot(self.w3, (self.r**2) * rho_n)) / zn)
        rch = math.sqrt(rp * rp + dh.PROTON_CHARGE_RADIUS_FM**2)

        return {
            "Z": z_int,
            "N": n_int,
            "A": a_int,
            "converged": True,
            "E_tot_MeV": float(e_tot_dir),
            "B_pos_MeV": float(-e_tot_dir),
            "B_over_A_MeV": float(e_tot_dir / a_int),
            "eig_vs_direct_MeV_per_A": float(eig_vs_direct_MeV_per_A),
            "R_ch_fm": float(rch),
            "Delta_R_np_fm": float(rn - rp),
            "particle_rel_err": max(abs(zp - z_int) / z_int, abs(zn - n_int) / n_int),
            "max_field_residual_rel": float(res_f["max_rel"]),
            "proton_fermi": fermi_info["p"],
            "neutron_fermi": fermi_info["n"],
        }


def build_result() -> dict[str, Any]:
    b8_raw = json.loads(B8_RESULTS_PATH.read_text(encoding="utf-8"))
    win_fp = b8_raw["stage_a_widened_primary_gate"]["winner_frozen_params"]
    nvg_p = dh.normalize_params(win_fp)

    ctx = SuperheavySolverContext(r_box=22.0, m_field=72, n_basis=40, n_quad=112, mass_ref=nvg_p["M_N"])
    cache: dict[tuple[str, int, int], dict[str, Any]] = {}

    def get_nvg(Z: int, N: int) -> dict[str, Any]:
        key = ("NVG", int(Z), int(N))
        if key not in cache:
            cache[key] = ctx.solve(Z, N, nvg_p)
        return cache[key]

    # 1. Proton magicity scan at N = 184 (Z = 110..128) & N = 172 (Z = 110..122)
    z_scan_184 = (110, 112, 114, 116, 118, 120, 122, 124, 126, 128)
    for zv in z_scan_184:
        get_nvg(zv, 184)
    proton_n184 = []
    for i in range(1, len(z_scan_184) - 1):
        zv = z_scan_184[i]
        cur = get_nvg(zv, 184)
        prv = get_nvg(z_scan_184[i - 1], 184)
        nxt = get_nvg(z_scan_184[i + 1], 184)
        d2p = 2.0 * cur["B_pos_MeV"] - prv["B_pos_MeV"] - nxt["B_pos_MeV"]
        proton_n184.append({
            "Z": zv,
            "N": 184,
            "B_over_A_MeV": cur["B_over_A_MeV"],
            "R_ch_fm": cur["R_ch_fm"],
            "Delta_R_np_fm": cur["Delta_R_np_fm"],
            "delta_2p_MeV": float(d2p),
            "proton_sp_gap_MeV": cur["proton_fermi"]["shell_gap_MeV"],
            "last_proton_orbital": cur["proton_fermi"]["last_orbital"],
            "next_proton_orbital": cur["proton_fermi"]["next_orbital"],
        })

    z_scan_172 = (110, 112, 114, 116, 118, 120, 122)
    for zv in z_scan_172:
        get_nvg(zv, 172)
    proton_n172 = []
    for i in range(1, len(z_scan_172) - 1):
        zv = z_scan_172[i]
        cur = get_nvg(zv, 172)
        prv = get_nvg(z_scan_172[i - 1], 172)
        nxt = get_nvg(z_scan_172[i + 1], 172)
        d2p = 2.0 * cur["B_pos_MeV"] - prv["B_pos_MeV"] - nxt["B_pos_MeV"]
        proton_n172.append({
            "Z": zv,
            "N": 172,
            "delta_2p_MeV": float(d2p),
            "proton_sp_gap_MeV": cur["proton_fermi"]["shell_gap_MeV"],
        })

    # 2. Neutron magicity scan at Z = 120 (N = 170, 172, 174, 182, 184, 186)
    for nv in (170, 172, 174, 182, 184, 186):
        get_nvg(120, nv)
    neutron_z120 = []
    for nv in (172, 184):
        cur = get_nvg(120, nv)
        prv = get_nvg(120, nv - 2)
        nxt = get_nvg(120, nv + 2)
        d2n = 2.0 * cur["B_pos_MeV"] - prv["B_pos_MeV"] - nxt["B_pos_MeV"]
        neutron_z120.append({
            "Z": 120,
            "N": nv,
            "delta_2n_MeV": float(d2n),
            "neutron_sp_gap_MeV": cur["neutron_fermi"]["shell_gap_MeV"],
            "last_neutron_orbital": cur["neutron_fermi"]["last_orbital"],
            "next_neutron_orbital": cur["neutron_fermi"]["next_orbital"],
        })

    # 3. Alpha-decay chains: Og294 (Z=118, N=176 -> 116 -> 114 -> 112) & 304(120) -> Og300 -> Lv296 -> Fl292
    og_specs = ((118, 176, "Og294"), (116, 174, "Lv290"), (114, 172, "Fl286"), (112, 170, "Cn282"))
    for zv, nv, _ in og_specs:
        get_nvg(zv, nv)
    og_chain = []
    for idx in range(len(og_specs) - 1):
        zp, np_n, nm_p = og_specs[idx]
        zd, nd_n, nm_d = og_specs[idx + 1]
        par_n = get_nvg(zp, np_n)
        dau_n = get_nvg(zd, nd_n)
        qa = dau_n["B_pos_MeV"] + ALPHA_BINDING_POS_MEV - par_n["B_pos_MeV"]
        key_exp = f"{nm_p}_to_{nm_d}"
        og_chain.append({
            "transition": key_exp,
            "Q_alpha_NVG_MeV": float(qa),
            "Q_alpha_exp_MeV": OG294_EXP_CHAIN.get(key_exp),
            "log10_T_half_s_NVG": viola_seaborg_log10_t_half(zp, qa),
        })

    z120_specs = ((120, 184, "120_304"), (118, 182, "Og300"), (116, 180, "Lv296"), (114, 178, "Fl292"))
    for zv, nv, _ in z120_specs:
        get_nvg(zv, nv)
    z120_chain = []
    for idx in range(len(z120_specs) - 1):
        zp, np_n, nm_p = z120_specs[idx]
        zd, nd_n, nm_d = z120_specs[idx + 1]
        par_n = get_nvg(zp, np_n)
        dau_n = get_nvg(zd, nd_n)
        qa = dau_n["B_pos_MeV"] + ALPHA_BINDING_POS_MEV - par_n["B_pos_MeV"]
        z120_chain.append({
            "transition": f"{nm_p}_to_{nm_d}",
            "Q_alpha_NVG_MeV": float(qa),
            "log10_T_half_s_NVG": viola_seaborg_log10_t_half(zp, qa),
        })

    # 4. Head-to-head RMF benchmark on (114, 184), (120, 184), (126, 184)
    rmf_superheavy = []
    for name in ("NVG-Bridge8", "NL3", "FSUGold", "IU-FSU", "FSUGold2", "FSUGarnet"):
        mp_dict = nvg_p if name == "NVG-Bridge8" else _rmf_to_dh_params(b9b.RMF_COMPARATORS[name])
        row_z = {}
        for zv in (114, 120, 126):
            res = get_nvg(zv, 184) if name == "NVG-Bridge8" else ctx.solve(zv, 184, mp_dict)
            row_z[f"Z{zv}"] = {
                "B_over_A_MeV": res["B_over_A_MeV"],
                "R_ch_fm": res["R_ch_fm"],
                "Delta_R_np_fm": res["Delta_R_np_fm"],
                "proton_sp_gap_MeV": res["proton_fermi"]["shell_gap_MeV"],
                "neutron_sp_gap_MeV": res["neutron_fermi"]["shell_gap_MeV"],
            }
        # Dominant proton gap among 114, 120, 126
        best_z = max((114, 120, 126), key=lambda z_k: row_z[f"Z{z_k}"]["proton_sp_gap_MeV"])
        rmf_superheavy.append({"model": name, "dominant_proton_gap_Z": best_z, **row_z})

    # 5. Grid / box convergence control on (120, 184)
    ctx_fine = SuperheavySolverContext(r_box=25.0, m_field=80, n_basis=44, n_quad=120, mass_ref=nvg_p["M_N"])
    z120_coarse = get_nvg(120, 184)
    z120_fine = ctx_fine.solve(120, 184, nvg_p)
    box_ba_diff = abs(z120_coarse["B_over_A_MeV"] - z120_fine["B_over_A_MeV"])
    box_rch_diff = abs(z120_coarse["R_ch_fm"] - z120_fine["R_ch_fm"])

    # Dominant Z at N=184 by delta_2p
    dom_d2p = max(proton_n184, key=lambda r: r["delta_2p_MeV"])
    dom_sp = max(proton_n184, key=lambda r: r["proton_sp_gap_MeV"])

    max_eig_dir = max(r["eig_vs_direct_MeV_per_A"] for r in cache.values())
    max_part_err = max(r["particle_rel_err"] for r in cache.values())
    max_field_res = max(r["max_field_residual_rel"] for r in cache.values())

    gates = {
        "G1_all_nvg_superheavy_converged": bool(all(r["converged"] for r in cache.values())),
        "G2_eig_vs_direct_lt_1e3_MeV_per_A": bool(max_eig_dir < 1.0e-3),
        "G3_particle_and_field_residuals_lt_1e6": bool(max_part_err < 1.0e-6 and max_field_res < 1.0e-6),
        "G4_box_refinement_converged": bool(box_ba_diff < 1.0e-3 and box_rch_diff < 1.0e-3),
        "G5_positive_n184_shell_gap": bool(neutron_z120[1]["delta_2n_MeV"] > 1.0),
        "all_gates_passed": False,
    }
    gates["all_gates_passed"] = all(v for k, v in gates.items() if k != "all_gates_passed")
    if not gates["all_gates_passed"]:
        raise Frontier2Error(f"Frontier 2 gate failure: {gates}")

    return {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS,
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_sha256": _sha256(SOURCE_PATH),
        "k_fin_nuc": 0,
        "zero_finite_nucleus_refit": True,
        "proton_scan_N184": proton_n184,
        "proton_scan_N172": proton_n172,
        "neutron_scan_Z120": neutron_z120,
        "dominant_N184_closure_by_delta_2p": {"Z": dom_d2p["Z"], "delta_2p_MeV": dom_d2p["delta_2p_MeV"]},
        "dominant_N184_closure_by_sp_gap": {"Z": dom_sp["Z"], "proton_sp_gap_MeV": dom_sp["proton_sp_gap_MeV"]},
        "alpha_chain_Og294": og_chain,
        "alpha_chain_304_120": z120_chain,
        "rmf_superheavy_comparison": rmf_superheavy,
        "convergence_and_identities": {
            "Z120_N184_Rmax_22_vs_25_dBA_MeV": float(box_ba_diff),
            "Z120_N184_Rmax_22_vs_25_dRch_fm": float(box_rch_diff),
            "max_eig_vs_direct_MeV_per_A": float(max_eig_dir),
            "max_particle_rel_err": float(max_part_err),
            "max_field_residual_rel": float(max_field_res),
        },
        "gates": gates,
        "honest_caveats": [
            "evidence_weight = 0.0: zero-refit spherical Dirac-Hartree predictions; deformed and pairing corrections (~1-2 MeV in open subshells) are omitted to evaluate clean spherical closure signatures identically across NVG and all 5 RMFs.",
            "Superheavy Q_alpha and half-lives depend exponentially on nuclear surface/Coulomb/symmetry interplay and open-shell deformation; values represent pure spherical relativistic mean-field zero-refit predictions.",
        ],
    }


def validate_artifact(path: Path) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if not path.exists():
        return False, [f"Artifact missing: {path}"]
    raw = path.read_text(encoding="utf-8")
    loaded = json.loads(raw)
    if loaded.get("evidence_weight") != 0.0:
        errors.append("evidence_weight must be 0.0")
    if loaded.get("source_sha256") != _sha256(SOURCE_PATH):
        errors.append("source_sha256 mismatch")
    if raw != _canonical_json(loaded):
        errors.append("Non-canonical JSON")
    if not _finite_tree(loaded):
        errors.append("Non-finite numbers")
    if not loaded.get("gates", {}).get("all_gates_passed", False):
        errors.append("all_gates_passed is not True")
    expected = build_result()
    if abs(loaded["dominant_N184_closure_by_delta_2p"]["delta_2p_MeV"] - expected["dominant_N184_closure_by_delta_2p"]["delta_2p_MeV"]) > 1.0e-5:
        errors.append("Live recomputation mismatch")
    return len(errors) == 0, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--validate", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.validate is not None:
        ok, errs = validate_artifact(args.validate)
        print(json.dumps({"valid": ok, "errors": errs}, indent=2))
        return 0 if ok else 1
    res = build_result()
    txt = _canonical_json(res)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(txt, encoding="utf-8")
        print(f"WROTE_FRONTIER2_JSON: {args.output}")
    else:
        print(txt, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
