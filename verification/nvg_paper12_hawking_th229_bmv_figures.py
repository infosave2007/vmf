#!/usr/bin/env python3
"""Generate 4 publication-grade vector PDF + 300-DPI PNG figures for Paper 12.

Reads verified Cycle-10 artifacts (evidence_weight = 0.0):
  - verification/nvg_frontier22_hayward_hawking_page_remnants_results.json
  - verification/nvg_frontier23_th229_nuclear_clock_vacuum_drift_results.json
  - verification/nvg_frontier24_bmv_entanglement_penrose_diosi_results.json
and emits outputs into preprints/figures_paper12_hawking_th229_bmv/.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

for _blas_var in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_DIR = ROOT / "preprints" / "figures_paper12_hawking_th229_bmv"
F22_PATH = HERE / "nvg_frontier22_hayward_hawking_page_remnants_results.json"
F23_PATH = HERE / "nvg_frontier23_th229_nuclear_clock_vacuum_drift_results.json"
F24_PATH = HERE / "nvg_frontier24_bmv_entanglement_penrose_diosi_results.json"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import nvg_frontier22_hayward_hawking_page_remnants as f22_mod  # noqa: E402
import nvg_frontier4_hayward_qnm_shadow_lisa as f4_mod  # noqa: E402


def _configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.85,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
    })


def _save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.pdf")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)


def make_fig1(f22: dict[str, Any]) -> None:
    sc = f22["nvg_hayward_scales"]
    ell_km = float(sc["ell_NVG_km"])
    m_crit = float(sc["M_crit_Msun"])
    m_dav = float(sc["M_Davies_analytic_Msun"])
    t_dav = float(sc["T_H_Davies_max_K"])

    m_grid = np.linspace(m_crit * 1.0002, 8.0, 260)
    th_hay = [f22_mod._hayward_thermo(float(m), ell_km)["T_H_K"] * 1.0e8 for m in m_grid]
    th_sw = [f22_mod._hayward_thermo(float(m), 0.0)["T_H_K"] * 1.0e8 for m in m_grid]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)

    ax = axes[0]
    ax.plot(m_grid, th_sw, ls="--", lw=1.7, color="#888888", label=r"Schwarzschild ($\ell = 0$, $C_V < 0$)")
    ax.plot(m_grid, th_hay, lw=2.3, color="#0072B2", label=rf"NVG Hayward ($\ell_{{\rm NVG}} = {ell_km:.3f}$ km)")
    ax.axvline(m_crit, color="#D55E00", ls=":", lw=1.4, label=rf"$M_{{\rm crit}} = {m_crit:.3f}\,M_\odot$ ($T_H \to 0$)")
    ax.scatter([m_dav], [t_dav * 1.0e8], color="#009E73", s=55, zorder=5,
               label=rf"Davies peak $M_{{\rm D}} = {m_dav:.3f}\,M_\odot$")
    ax.annotate(r"$C_V > 0$ (cooling)", xy=(2.18, 1.1e8 * t_dav * 0.45), xytext=(1.15, 2.3),
                arrowprops=dict(arrowstyle="->", color="#009E73", lw=1.1), fontsize=8.0, color="#007255")
    ax.annotate(r"$C_V < 0$", xy=(4.5, 1.25), fontsize=8.5, color="#005588")
    ax.set_xlim(1.0, 8.0)
    ax.set_ylim(0.0, 4.5)
    ax.set_xlabel(r"Black-hole / core mass $M\ [M_\odot]$")
    ax.set_ylabel(r"Hawking temperature $T_H\ [10^{-8}\ \mathrm{K}]$")
    ax.set_title(r"(a) Hayward $T_H(M)$ & Davies Heat-Capacity Flip")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.0, framealpha=0.94)

    ax = axes[1]
    pbh_m = np.logspace(-12, math.log10(m_crit * 0.999), 220)
    f_mins = []
    for m_val in pbh_m:
        lt = ell_km / (float(m_val) * f4_mod.M_SUN_KM)
        r_min_m = float(np.cbrt(2.0 * lt * lt))
        f_mins.append(f4_mod.hayward_m_f(r_min_m, lt, 1.0)[2])
    ax.semilogx(pbh_m, f_mins, lw=2.3, color="#D55E00", label=r"Horizonless regular core $f_{\min}(M) > 0$ ($T_H \equiv 0$)")
    pbh_pts = f22["pbh_horizonless_zero_hawking_window"]
    ax.scatter([p["M_Msun"] for p in pbh_pts], [p["f_min"] for p in pbh_pts], color="#0072B2", s=40, zorder=5,
               label="Audited PBH benchmarks ($T_H = 0$)")
    ax.axvline(m_crit, color="#222222", ls="--", lw=1.3, label=rf"Horizon onset $M_{{\rm crit}} = {m_crit:.3f}\,M_\odot$")
    ax.fill_between([1e-12, m_crit], 0.0, 1.05, color="#009E73", alpha=0.07)
    ax.text(2.0e-10, 0.25, "Zero horizon & zero Hawking radiation\n(evades gamma-ray PBH limits)",
            fontsize=8.0, color="#006644", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#009E73", alpha=0.9))
    ax.set_xlim(1.0e-12, 3.0)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel(r"Compact PBH mass $M\ [M_\odot]$")
    ax.set_ylabel(r"Minimum metric lapse $f_{\min}(r)$")
    ax.set_title(r"(b) Horizonless PBH Window ($M < M_{\rm crit}$, $T_H \equiv 0$)")
    ax.grid(True, which="both")
    ax.legend(loc="lower left", fontsize=7.0, framealpha=0.94)

    _save_fig(fig, "fig1_hayward_hawking_davies")


def make_fig2(f22: dict[str, Any]) -> None:
    ev = f22["evaporation_and_page_curve"]
    hay = ev["NVG_Hayward"]
    sw = ev["Schwarzschild_negative_control"]
    m_crit = float(f22["nvg_hayward_scales"]["M_crit_Msun"])

    t_h = [r["tau_over_t_Schw0"] for r in hay["trajectory_samples"]]
    m_h = [r["M_Msun"] for r in hay["trajectory_samples"]]
    sp_h = [r["S_Page_over_S_BH0"] for r in hay["trajectory_samples"]]
    sbh_h = [r["S_BH_over_S_BH0"] for r in hay["trajectory_samples"]]
    sem_h = [min(1.4, r["S_emit_over_S_BH0"]) for r in hay["trajectory_samples"]]

    t_s = [r["tau_over_t_Schw0"] for r in sw["trajectory_samples"]]
    m_s = [r["M_Msun"] for r in sw["trajectory_samples"]]
    sp_s = [r["S_Page_over_S_BH0"] for r in sw["trajectory_samples"]]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)

    ax = axes[0]
    ax.plot(t_h, m_h, lw=2.3, color="#0072B2", label=rf"NVG Hayward: freezes at ${hay['final_M_Msun']:.3f}\,M_\odot$")
    ax.plot(t_s, m_s, lw=1.9, ls="--", color="#D55E00", label=r"Schwarzschild control ($\ell=0$): vanishes at $\tau = 1$")
    ax.axhline(m_crit, color="#009E73", ls=":", lw=1.4, label=rf"$M_{{\rm crit}} = {m_crit:.4f}\,M_\odot$")
    ax.set_xlim(0.0, 8.0)
    ax.set_ylim(0.0, 5.2)
    ax.set_xlabel(r"Normalized time $\tau / t_{\rm Schw}(5\,M_\odot)$")
    ax.set_ylabel(r"Instantaneous mass $M(\tau)\ [M_\odot]$")
    ax.set_title(r"(a) Third-Law Evaporation Freezing vs. Control")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.2, framealpha=0.94)

    ax = axes[1]
    ax.plot(t_h, sem_h, ls=":", lw=1.5, color="#56B4E9", label=r"NVG emitted thermal entropy $S_{\rm emit}/S_{\rm BH,0}$")
    ax.plot(t_h, sbh_h, ls="-.", lw=1.5, color="#009E73", label=r"NVG horizon bound $S_{\rm BH}(M)/S_{\rm BH,0}$")
    ax.plot(t_h, sp_h, lw=2.4, color="#0072B2", label=rf"NVG Page curve (plateau ${100*hay['final_S_Page_over_S_BH0']:.2f}\%$)")
    ax.plot(t_s, sp_s, lw=2.0, ls="--", color="#D55E00", label=r"Schwarzschild Page curve ($\to 0$)")
    ax.set_xlim(0.0, 5.0)
    ax.set_ylim(0.0, 1.45)
    ax.set_xlabel(r"Normalized time $\tau / t_{\rm Schw}(5\,M_\odot)$")
    ax.set_ylabel(r"Entropy / $S_{\rm BH}(5\,M_\odot)$")
    ax.set_title(r"(b) Page-Curve Remnant Entropy Plateau")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.0, framealpha=0.94)

    _save_fig(fig, "fig2_evaporation_and_page_curve")


def make_fig3(f23: dict[str, Any]) -> None:
    de = f23["desi_w0wa_vacuum_drift_audit"]
    th = f23["theta_dm_oscillation_audit"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)

    ax = axes[0]
    labels = ["Oklo\n($z=0.14$)", "Optical Atomic\n($10^{-18}\\,\\mathrm{yr}^{-1}$)", r"$^{229}\mathrm{Th}$ Clock" + "\n($10^{-19}\\,\\mathrm{yr}^{-1}$)"]
    z_vals = [de["zeta_W_DE_max_Oklo"], de["zeta_W_DE_max_atomic_1e_18"], de["zeta_W_DE_max_Th229_1e_19"]]
    cols = ["#999999", "#E69F00", "#0072B2"]
    bars = ax.bar(np.arange(len(labels)), z_vals, color=cols, alpha=0.88, edgecolor="#222222", lw=0.8)
    ax.set_yscale("log")
    ax.set_ylim(1.0e-16, 1.0e-4)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    for b, zv in zip(bars, z_vals):
        ax.text(b.get_x() + b.get_width() / 2.0, zv * 2.0, f"{zv:.2e}", ha="center", fontsize=7.6)
    ax.set_ylabel(r"Upper bound on mixing $|\zeta_{W,\rm DE}|$")
    ax.set_title(r"(a) Secular DESI Vacuum-Drift Reach ($3\times 10^5\times$ Gain)")
    ax.grid(True, axis="y", which="both")

    ax = axes[1]
    sig_labels = [
        r"Target $^{229}\mathrm{Th}$ ($10^{-19}$)",
        r"Ultimate $^{229}\mathrm{Th}$ ($10^{-21}$)",
        r"NVG $\theta$-DM ($2f_\theta = 25.6\,\mathrm{GHz}$)",
        r"Canonical NVG Drift ($\mathrm{yr}^{-1}$)",
    ]
    sig_vals = [1.0e-19, 1.0e-21, th["fractional_clock_signal_theta2"], de["canonical_NVG_Th229_drift_yr_inv"]]
    scols = ["#009E73", "#56B4E9", "#D55E00", "#777777"]
    y_pos = np.arange(len(sig_labels))
    ax.barh(y_pos, sig_vals, color=scols, alpha=0.88, edgecolor="#222222", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(1.0e-55, 1.0e-15)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sig_labels, fontsize=7.8)
    for yp, sv in zip(y_pos, sig_vals):
        ax.text(sv * 5.0, yp, f"{sv:.2e}", va="center", fontsize=7.4)
    ax.set_xlabel(r"Fractional nuclear clock shift / drift rate")
    ax.set_title(r"(b) Honest Nulls: Haloscope Wins for $52.95\,\mu\mathrm{eV}$ Axion")
    ax.grid(True, axis="x", which="both")

    _save_fig(fig, "fig3_th229_nuclear_clock_drift")


def make_fig4(f24: dict[str, Any]) -> None:
    d_scan = f24["bmv_distance_scan"]
    d_vals = [r["d_um"] for r in d_scan]
    s_chsh = [r["NVG_quantum_constraint"]["S_CHSH_max"] for r in d_scan]
    s_locc = [max(1.999, r["classical_LOCC_negative_control"]["S_CHSH_max"]) for r in d_scan]
    cp_ratio = [r["backgrounds_and_NVG_Yukawa"]["V_CasimirPolder_to_V_Grav"] for r in d_scan]

    dp_rows = f24["penrose_diosi_collapse_hierarchy"]
    masses = [r["m_kg"] for r in dp_rows]
    taus = [r["tau_DP_uniform_sphere_s"] for r in dp_rows]
    names = ["p", r"$C_{60}$", "Virus", "BMV", r"$1\mu$g", "1 mg", "LIGO"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)

    ax = axes[0]
    ax.plot(d_vals, s_chsh, "o-", lw=2.3, ms=6, color="#0072B2", label=r"NVG Quantum Constraint ($S_{\rm CHSH} > 2$)")
    ax.axhline(2.0, color="#D55E00", ls="--", lw=1.5, label=r"Classical / LOCC Negative Control ($S_{\rm CHSH} \leq 2$)")
    ax.axhline(2.0 * math.sqrt(2.0), color="#009E73", ls=":", lw=1.3, label=r"Tsirelson bound $2\sqrt{2}$ ($\tau_\pi = 25.02\,\mathrm{s}$)")
    ax2 = ax.twinx()
    ax2.semilogy(d_vals, cp_ratio, "s--", lw=1.4, ms=4.5, color="#888888", label=r"$|V_{\rm CP} / V_G|$ floor")
    ax2.set_ylabel(r"Casimir--Polder / Gravity $|V_{\rm CP}/V_G|$", color="#555555")
    ax2.set_ylim(1.0e-4, 5.0)
    ax.set_xlabel(r"Closest approach distance $d\ [\mu\mathrm{m}]$ ($m=10^{-14}\,\mathrm{kg}, \tau=2\,\mathrm{s}$)")
    ax.set_ylabel(r"Optimal Bell witness $S_{\rm CHSH}$")
    ax.set_ylim(1.98, 2.90)
    ax.set_title(r"(a) BMV Entanglement Witness: NVG vs. Classical LOCC")
    ax.grid(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=6.7, framealpha=0.94)

    ax = axes[1]
    ax.loglog(masses[:-1], taus[:-1], "o-", lw=2.2, ms=6, color="#D55E00", label=r"Penrose--Di\'osi $\tau_{\rm DP}$ (uniform sphere)")
    ax.loglog(masses[:-1], [r["tau_DP_lattice_R0_0p54A_s"] for r in dp_rows[:-1]], "s--", lw=1.8, ms=5, color="#0072B2",
              label=r"Lattice DP at LNGS bound ($R_0 = 0.54\,\mathrm{\AA}$)")
    for mv, tv, nm in zip(masses[:-1], taus[:-1], names[:-1]):
        ax.annotate(nm, xy=(mv, tv), xytext=(mv * 1.15, tv * 2.2), fontsize=7.3)
    ax.axhline(2.0, color="#009E73", ls=":", lw=1.3, label=r"BMV coherence window $\tau = 2\,\mathrm{s}$")
    ax.set_xlabel(r"Object mass $m\ [\mathrm{kg}]$")
    ax.set_ylabel(r"Gravitational collapse time $\tau_{\rm DP}\ [\mathrm{s}]$")
    ax.set_title(r"(b) Penrose--Di\'osi Hierarchy vs. LNGS Bound")
    ax.grid(True, which="both")
    ax.legend(loc="lower left", fontsize=6.9, framealpha=0.94)

    _save_fig(fig, "fig4_bmv_entanglement_and_penrose_diosi")


def main() -> int:
    _configure_style()
    f22 = json.loads(F22_PATH.read_text(encoding="utf-8"))
    f23 = json.loads(F23_PATH.read_text(encoding="utf-8"))
    f24 = json.loads(F24_PATH.read_text(encoding="utf-8"))
    make_fig1(f22)
    make_fig2(f22)
    make_fig3(f23)
    make_fig4(f24)
    print("Generated Paper 12 figures in", OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
