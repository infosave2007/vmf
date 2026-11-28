#!/usr/bin/env python3
"""Generate 4 publication-grade vector PDF + 300-DPI PNG figures for Paper 5 (Frontiers 3 + 5).

Reads verified ``verification/nvg_frontier3_hyperons_fullgr_fmodes_results.json`` and
``verification/nvg_frontier5_hades_spectral_dileptons_results.json`` and writes
outputs to ``preprints/figures_paper5_realtime_fmodes_hades/``.
"""

from __future__ import annotations

import json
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
OUT_DIR = ROOT / "preprints" / "figures_paper5_realtime_fmodes_hades"
F3_PATH = HERE / "nvg_frontier3_hyperons_fullgr_fmodes_results.json"
F5_PATH = HERE / "nvg_frontier5_hades_spectral_dileptons_results.json"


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


def make_fig1(f3: dict[str, Any]) -> None:
    pb = f3["part_b_full_gr_fmodes"]
    rows = pb["nvg_bridge8_gr_fmodes"]
    ms = [r["target_M_Msun"] for r in rows]
    nu_gr = [r["nu_f_GR_kHz"] for r in rows]
    nu_cw = [r["nu_f_Cowling_Hz"] / 1000.0 for r in rows]
    tau = [r["tau_f_GR_s"] for r in rows]
    lam = [r["Lambda"] for r in rows]
    mw = [r["M_omega_R"] for r in rows]
    mw_cs = [r["chan_sham_fLove_M_omega_R"] for r in rows]
    ak = pb["ak98_polytrope_benchmark"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), constrained_layout=True)

    # (a) Full-GR vs Cowling and damping time
    ax = axes[0]
    l1, = ax.plot(ms, nu_gr, "o-", color="#0072B2", lw=2.3, ms=5.2,
                  label=r"Full-GR $\nu_f^{\mathrm{GR}}$ (Detweiler--Lindblom)")
    l2, = ax.plot(ms, nu_cw, "s--", color="#D55E00", lw=1.9, ms=4.8,
                  label=r"Cowling $\nu_f^{\mathrm{Cowl}}$ ($+18.6\%$ to $+29.1\%$)")
    ax.set_xlabel(r"Neutron-star gravitational mass $M\,(M_\odot)$")
    ax.set_ylabel(r"Quadrupole $f$-mode frequency $\nu_f$ (kHz)")
    ax.set_ylim(1.45, 2.55)
    ax.grid(True)

    ax2 = ax.twinx()
    l3, = ax2.plot(ms, tau, "^:", color="#009E73", lw=2.0, ms=5.0, label=r"GW damping time $\tau_f^{\mathrm{GR}}$ (s)")
    ax2.set_ylabel(r"Gravitational damping time $\tau_f^{\mathrm{GR}}$ (s)", color="#009E73")
    ax2.tick_params(axis="y", labelcolor="#009E73")
    ax2.set_ylim(0.10, 0.40)

    ax.set_title(r"(a) Full-GR Complex $f$-Modes vs. Cowling Approximation")
    ax.legend([l1, l2, l3], [l1.get_label(), l2.get_label(), l3.get_label()],
              loc="upper left", fontsize=7.2, framealpha=0.93)

    # (b) f-Love universality + AK98 benchmark
    ax = axes[1]
    lnlam = np.log(lam)
    ax.plot(lnlam, mw_cs, "-", color="0.35", lw=2.0, label=r"Chan--Sham--Leung--Lin universal $f$-Love fit")
    ax.plot(lnlam, mw, "o", color="#0072B2", ms=6.2, zorder=6, label=r"Frozen NVG-Bridge8 Full-GR solutions")
    ax.plot([np.log(350.0)], [ak["M_omega_R"]], "*", color="#D55E00", ms=9.5, alpha=0.0)  # placeholder scale check
    ax.set_xlabel(r"$\ln \Lambda$ (dimensionless tidal deformability)")
    ax.set_ylabel(r"Dimensionless frequency $M\,\omega_R = 2\pi M\nu_f$")
    ax.set_title(r"(b) $f$-Love Universality ($0.01\%\text{--}0.10\%$ Deviation)")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.3, framealpha=0.93)
    ax.text(
        0.04, 0.08,
        f"AK98 polytrope ($n=1$, $1.40\\,M_\\odot$):\n"
        f"  $\nu_f = {ak['nu_f_GR_kHz']:.3f}$ kHz (ref $1.577$)\n"
        f"  $\\tau_f = {ak['tau_f_GR_s']:.3f}$ s (ref $0.299$)\n"
        f"  Breit--Wigner $R^2 = {ak['breit_wigner_fit_R2']:.5f}$\n"
        f"Bauswein post-merger $f_{{\\mathrm{{peak}}}} = {pb['bauswein_post_merger_f_peak_kHz']:.3f}$ kHz",
        transform=ax.transAxes,
        fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.7", lw=0.7),
    )

    _save_fig(fig, "fig1_fullgr_fmodes_and_flove_universality")


def make_fig2(f3: dict[str, Any]) -> None:
    pa = f3["part_a_hyperon_puzzle"]
    br = pa["branches"]
    gjump = pa["g1_mode_jump_at_1_6_Msun_Hz"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), constrained_layout=True)

    # (a) M_max across SU(3) branches
    ax = axes[0]
    labels = ["Nucleonic\n(Bridge8)", "Minimal\nSU(6)", "SU(6) +\n$\\phi(1020)$", "SU(6) +\n$1.8\\times\\phi$"]
    mmax = [b["M_max_Msun"] for b in br]
    colors = ["#0072B2", "#D55E00", "#E69F00", "#009E73"]
    bars = ax.bar(np.arange(len(br)), mmax, color=colors, edgecolor="black", lw=0.8, width=0.56)
    ax.axhspan(2.01, 2.15, color="#0072B2", alpha=0.12, label=r"PSR J0740+6620 ($2.08 \pm 0.07\,M_\odot$)")
    ax.axhline(2.08, color="#0072B2", ls="--", lw=1.3)
    for bar, val in zip(bars, mmax):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 0.025, f"{val:.3f}",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(np.arange(len(br)))
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(1.2, 2.28)
    ax.set_ylabel(r"Maximum gravitational mass $M_{\max}\,(M_\odot)$")
    ax.set_title(r"(a) Honest Zero-Refit Hyperon Puzzle Stress Test")
    ax.grid(True, axis="y")
    ax.legend(loc="lower right", fontsize=7.3, framealpha=0.93)

    # (b) Compositional g_1 mode profile across M and sharp jump
    ax = axes[1]
    nuc_prof = br[0].get("g_mode_profile", [])
    hyp_prof = br[2].get("g_mode_profile", [])
    if nuc_prof:
        ax.plot([p["M_Msun"] for p in nuc_prof], [p["g1_mode_Hz"] for p in nuc_prof],
                "o-", color="#0072B2", lw=2.2, ms=4.8, label=r"Pure $npe\mu$ nucleonic branch")
    if hyp_prof:
        ax.plot([p["M_Msun"] for p in hyp_prof], [p["g1_mode_Hz"] for p in hyp_prof],
                "s-", color="#D55E00", lw=2.2, ms=4.8, label=r"Hyperonic $SU(6)+\phi(1020)$ branch")
    ax.annotate(
        rf"$\Delta\nu_{{g_1}} = +{gjump['jump_Hz']:.1f}\,\mathrm{{Hz}}$" + "\n" + rf"at $1.6\,M_\odot$",
        xy=(1.6, gjump["hyperonic_SU6_phi"]),
        xytext=(1.12, 345),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.1),
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF6EE", edgecolor="#D55E00", lw=0.8),
    )
    ax.set_xlabel(r"Neutron-star mass $M\,(M_\odot)$")
    ax.set_ylabel(r"Compositional $g_1$-mode frequency $\nu_{g_1}$ (Hz)")
    ax.set_title(r"(b) Sharp $g_1$-Mode Jump Above $\Lambda$-Hyperon Onset")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.93)

    _save_fig(fig, "fig2_hyperon_puzzle_and_g1_mode_jump")


def make_fig3(f5: dict[str, Any]) -> None:
    rpa = f5["real_time_5x5_rpa_sweep"]
    rows_rpa = rpa["rows"]
    poles = f5["hades_and_fair_in_medium_poles"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), constrained_layout=True)

    # (a) Ward & Schur accuracy across omega
    ax = axes[0]
    om = [r["omega_MeV"] for r in rows_rpa]
    ax.semilogy(om, [max(r["ward_max_rel_err"], 1e-16) for r in rows_rpa], "o-", color="#0072B2", lw=2.2, ms=4.8,
                label=r"5$\times$5 NVG Ward residual ($<6\times 10^{-14}$)")
    ax.semilogy(om, [max(r["direct_vs_schur_rel_err"], 1e-16) for r in rows_rpa], "s--", color="#009E73", lw=2.0, ms=4.5,
                label=r"Direct vs. 5$\times$5 Schur residual ($<5\times 10^{-16}$)")
    ax.semilogy(om, [r["ph_only_control_ward_err"] for r in rows_rpa], "^-", color="#D55E00", lw=2.1, ms=5.0,
                label=r"Broken particle--hole control (fails $>0.70$)")
    ax.set_ylim(1e-17, 5.0)
    ax.set_xlabel(r"Real frequency $\omega$ (MeV) at $q = 150\,\mathrm{MeV}, \eta = 15\,\mathrm{MeV}$")
    ax.set_ylabel(r"Relative identity violation")
    ax.set_title(r"(a) Exact Real-Time Ward & 5$\times$5 Schur Closure")
    ax.grid(True, which="both")
    ax.legend(loc="center right", fontsize=7.2, framealpha=0.93)

    # (b) In-medium vector meson poles vs Brown-Rho
    ax = axes[1]
    dens = [r["n_over_n0"] for r in poles]
    ax.plot(dens, [r["m_rho_eff_MeV"] for r in poles], "o-", color="#0072B2", lw=2.2, ms=5.0,
            label=r"NVG Stueckelberg-protected $m_\rho^{\mathrm{eff}}$")
    ax.plot(dens, [r["m_omega_L_MeV"] for r in poles], "s--", color="#56B4E9", lw=1.9, ms=4.5,
            label=r"Longitudinal $\omega$ pole $m_\omega^L$")
    ax.plot(dens, [r["m_omega_T_MeV"] for r in poles], "^-", color="#009E73", lw=2.1, ms=5.0,
            label=r"Transverse $\omega$ pole $m_\omega^T$")
    ax.plot(dens, [r["m_rho_brown_rho_control_MeV"] for r in poles], "v:", color="#D55E00", lw=2.1, ms=5.0,
            label=r"Naive Brown--Rho control $m_\rho^{\mathrm{BR}}$")
    ax.axhline(755.0, color="0.3", ls="-.", lw=1.2, label=r"Pre-registered Arch. A threshold ($755\,\mathrm{MeV}$)")
    ax.set_xlabel(r"Baryon density $n_B / n_0$ (HADES $T=70$ MeV $\to$ CBM $3\,n_0, 90$ MeV)")
    ax.set_ylabel(r"In-medium vector pole mass (MeV)")
    ax.set_title(r"(b) Architecture A Selection Across HADES & FAIR")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.1, framealpha=0.93)

    _save_fig(fig, "fig3_realtime_ward_and_inmedium_poles")


def make_fig4(f5: dict[str, Any]) -> None:
    dil = f5["dilepton_emission_HADES_1_5n0"]
    rows_d = dil["rows"]
    visc = f5["near_Tc_bulk_viscosity_proxy"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), constrained_layout=True)

    # (a) HADES dilepton emission rates
    ax = axes[0]
    mee = [r["M_ee_MeV"] for r in rows_d]
    ax.semilogy(mee, [r["rate_NVG_ArchA"] for r in rows_d], "o-", color="#0072B2", lw=2.3, ms=4.6,
                label=r"NVG Architecture A ($m_\omega^T = 823.8\,\mathrm{MeV}$)")
    ax.semilogy(mee, [r["rate_BrownRho_negative_control"] for r in rows_d], "s--", color="#D55E00", lw=2.0, ms=4.2,
                label=r"Brown--Rho dropping control ($410.1\,\mathrm{MeV}$)")
    ax.semilogy(mee, [r["rate_vacuum_VMD"] for r in rows_d], "k:", lw=1.5,
                label=r"Vacuum VMD reference")
    # Highlight 820 MeV ratio
    row_820 = min(rows_d, key=lambda r: abs(r["M_ee_MeV"] - 820.0))
    ax.annotate(
        rf"${dil['rate_ratio_at_820MeV']:.1f}\times$ contrast" + "\nat 820 MeV",
        xy=(820.0, row_820["rate_NVG_ArchA"]),
        xytext=(540.0, row_820["rate_NVG_ArchA"] * 0.25),
        arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.1),
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F4F8FB", edgecolor="#0072B2", lw=0.8),
    )
    ax.set_xlabel(r"Dilepton invariant mass $M_{ee}$ (MeV) at $1.5\,n_0, T=70\,\mathrm{MeV}$")
    ax.set_ylabel(r"Relative thermal dilepton yield (arb. units)")
    ax.set_title(r"(a) HADES Dilepton Spectroscopy: Architecture A vs. Brown--Rho")
    ax.grid(True, which="both")
    ax.legend(loc="lower left", fontsize=7.2, framealpha=0.93)

    # (b) Bulk-to-shear viscosity proxy near T_c
    ax = axes[1]
    ts = [r["T_MeV"] for r in visc]
    z_eta = [r["zeta_over_eta_proxy"] for r in visc]
    cs2 = [r["cs2_adiabatic"] for r in visc]
    l1, = ax.plot(ts, z_eta, "o-", color="#D55E00", lw=2.3, ms=5.2,
                  label=r"Bulk/shear proxy $\zeta/\eta \propto (1/3 - c_s^2)^2$")
    ax.set_xlabel(r"Temperature $T$ (MeV) at critical density $n_B = 0.05\,\mathrm{fm}^{-3}$")
    ax.set_ylabel(r"Viscosity ratio proxy $\zeta / \eta$", color="#D55E00")
    ax.tick_params(axis="y", labelcolor="#D55E00")
    ax.grid(True)

    ax2 = ax.twinx()
    l2, = ax2.plot(ts, cs2, "s--", color="#0072B2", lw=2.0, ms=4.6, label=r"Adiabatic sound speed squared $c_s^2$")
    ax2.set_ylabel(r"Adiabatic $c_s^2$", color="#0072B2")
    ax2.tick_params(axis="y", labelcolor="#0072B2")

    ax.set_title(r"(b) Near-$T_c$ Softening & Bulk-Viscosity Peak ($\zeta/\eta = 1.522$)")
    ax.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="center right", fontsize=7.2, framealpha=0.93)

    _save_fig(fig, "fig4_hades_dilepton_spectrum_and_viscosity")


def main() -> None:
    _configure_style()
    f3 = json.loads(F3_PATH.read_text(encoding="utf-8"))
    f5 = json.loads(F5_PATH.read_text(encoding="utf-8"))
    make_fig1(f3)
    make_fig2(f3)
    make_fig3(f5)
    make_fig4(f5)
    print(f"Generated 4 Paper-5 figure pairs in {OUT_DIR}")


if __name__ == "__main__":
    main()
