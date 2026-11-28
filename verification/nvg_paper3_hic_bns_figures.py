#!/usr/bin/env python3
"""Generate 4 publication-grade vector PDF + 300-DPI PNG figures for Paper 3 (Bridge 11).

Reads verified ``verification/nvg_unified_hic_bns_thermal_results.json`` and
``verification/nvg_unified_trace_anomaly_dilaton_results.json`` and writes
outputs to ``preprints/figures_paper3_hic_bns/``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

for _blas_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_DIR = ROOT / "preprints" / "figures_paper3_hic_bns"
B10_PATH = HERE / "nvg_unified_trace_anomaly_dilaton_results.json"
B11_PATH = HERE / "nvg_unified_hic_bns_thermal_results.json"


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


RMF_STYLE = {
    "NL3": ("#D55E00", "--"),
    "FSUGold": ("#E69F00", "-."),
    "IU-FSU": ("#009E73", ":"),
    "FSUGold2": ("#CC79A7", (0, (4, 1.5, 1, 1.5))),
    "FSUGarnet": ("#56B4E9", (0, (3, 1, 1, 1, 1, 1))),
}


def make_fig1(d11: dict[str, Any]) -> None:
    bes = d11["rhic_bes_cumulants"]
    nvg = bes["nvg_bridge8_freezeout"]
    sk = bes["skellam_ideal_control"]
    rmf = bes["rmf_comparators_freezeout"]
    star = bes["star_net_proton_benchmarks"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), constrained_layout=True)

    # (a) kappa * sigma^2 = chi_4^B / chi_2^B
    ax = axes[0]
    ax.axhline(1.0, color="0.65", lw=1.0, ls=":", label=r"Boltzmann Skellam ($\equiv 1$)")
    ax.plot([r["sqrt_s_GeV"] for r in sk], [r["kappa_sigma2"] for r in sk], color="0.25", lw=1.6, ls="--", label=r"Ideal Fermi gas ($A_0=\Phi_s=0$)")
    ax.plot([r["sqrt_s_GeV"] for r in nvg], [r["kappa_sigma2"] for r in nvg], "o-", color="#0072B2", ms=5.0, lw=2.4, zorder=6, label="NVG-Bridge8 (zero refit)")
    for nm, (col, ls) in RMF_STYLE.items():
        rows = rmf[nm]
        ax.plot([r["sqrt_s_GeV"] for r in rows], [r["kappa_sigma2"] for r in rows], color=col, lw=1.4, ls=ls, label=nm)
    ax.errorbar(
        [r["sqrt_s_GeV"] for r in star],
        [r["kappa_sigma2"] for r in star],
        yerr=[r["kappa_sigma2_err"] for r in star],
        fmt="s", color="0.15", ecolor="0.35", ms=4.5, elinewidth=1.0, capsize=2.8, zorder=7,
        label=r"STAR BES-I/II net-$p$ (benchmark)",
    )
    ax.axhline(0.0, color="0.5", lw=0.7)
    ax.set_xscale("log")
    ax.set_xlim(2.5, 250.0)
    ax.set_ylim(-1.7, 2.15)
    ax.set_xlabel(r"Collision energy $\sqrt{s_{NN}}$ (GeV)")
    ax.set_ylabel(r"Kurtosis ratio $\kappa\sigma^2 = \chi_4^B / \chi_2^B$")
    ax.set_title(r"(a) Net-Baryon Kurtosis Along Chemical Freeze-Out")
    ax.grid(True, which="both")
    ax.legend(loc="lower left", fontsize=6.9, ncol=2, framealpha=0.93)

    # (b) S * sigma = chi_3^B / chi_2^B
    ax = axes[1]
    ax.plot([r["sqrt_s_GeV"] for r in sk], [r["S_sigma"] for r in sk], color="0.25", lw=1.6, ls="--", label="Ideal Fermi gas")
    ax.plot([r["sqrt_s_GeV"] for r in nvg], [r["S_sigma"] for r in nvg], "o-", color="#0072B2", ms=5.0, lw=2.4, zorder=6, label="NVG-Bridge8 (zero refit)")
    for nm, (col, ls) in RMF_STYLE.items():
        rows = rmf[nm]
        ax.plot([r["sqrt_s_GeV"] for r in rows], [r["S_sigma"] for r in rows], color=col, lw=1.4, ls=ls, label=nm)
    ax.errorbar(
        [r["sqrt_s_GeV"] for r in star],
        [r["S_sigma"] for r in star],
        yerr=[r["S_sigma_err"] for r in star],
        fmt="s", color="0.15", ecolor="0.35", ms=4.5, elinewidth=1.0, capsize=2.8, zorder=7,
        label=r"STAR BES-I/II net-$p$ (benchmark)",
    )
    ax.set_xscale("log")
    ax.set_xlim(2.5, 250.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel(r"Collision energy $\sqrt{s_{NN}}$ (GeV)")
    ax.set_ylabel(r"Skewness ratio $S\sigma = \chi_3^B / \chi_2^B$")
    ax.set_title(r"(b) Net-Baryon Skewness Turnover ($S\sigma$)")
    ax.grid(True, which="both")
    ax.legend(loc="lower left", fontsize=6.9, ncol=2, framealpha=0.93)

    _save_fig(fig, "fig1_rhic_bes_cumulants_zero_refit")


def make_fig2(d11: dict[str, Any]) -> None:
    lat = d11["lattice_qcd_mu0_and_resonance_boundary"]
    hq = lat["hotqcd_2014_benchmarks"]
    rows = lat["mu0_thermodynamics_rows"]
    tri = lat["resonance_tricritical_scan"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), constrained_layout=True)

    # (a) mu_B = 0 vs HotQCD (2014)
    ax = axes[0]
    ts = np.array([r["T_MeV"] for r in rows])
    ax.axvline(156.5, color="0.3", lw=1.1, ls="--", label=r"Lattice $T_{\rm pc} = 156.5$ MeV")
    ax.errorbar([r["T_MeV"] for r in hq], [r["I_T4"] for r in hq], yerr=[r["I_T4_err"] for r in hq],
                fmt="o", color="#D55E00", ecolor="#D55E00", ms=5.5, capsize=3.0, zorder=6, label=r"HotQCD (2014) $I/T^4$")
    ax.errorbar([r["T_MeV"] for r in hq], [r["P_T4"] for r in hq], yerr=[r["P_T4_err"] for r in hq],
                fmt="s", color="#009E73", ecolor="#009E73", ms=5.0, capsize=3.0, zorder=6, label=r"HotQCD (2014) $P/T^4$")

    ax.plot(ts, [r["nvg_full_hrg_I_T4"] for r in rows], color="#0072B2", lw=2.3, label=r"NVG + Mesons + Oct/Dec $I/T^4$")
    ax.plot(ts, [r["nvg_plus_mesons_I_T4"] for r in rows], color="#56B4E9", lw=1.7, ls="--", label=r"NVG + PDG Mesons $I/T^4$")
    ax.plot(ts, [r["nvg_full_hrg_P_T4"] for r in rows], color="#0072B2", lw=2.0, ls="-.", label=r"NVG + Mesons + Oct/Dec $P/T^4$")
    ax.plot(ts, [r["nvg_nucleons_only_I_T4"] for r in rows], color="0.55", lw=1.4, ls=":", label=r"NVG Nucleons only $I/T^4$")
    ax.text(132.0, 2.75, "Hadronic match\n($T < 145$ MeV)", fontsize=7.6, color="#0072B2", fontweight="bold")
    ax.text(177.0, 4.25, "Partonic regime\n($T > T_{\\rm pc}$)", fontsize=7.4, color="#D55E00", fontweight="bold", ha="center")
    ax.set_xlim(110.0, 200.0)
    ax.set_ylim(0.0, 4.9)
    ax.set_xlabel(r"Temperature $T$ (MeV) at $\mu_B = 0$")
    ax.set_ylabel(r"Dimensionless thermodynamics $P/T^4,\ I/T^4$")
    ax.set_title(r"(a) Zero-Refit $\mu_B=0$ Equation of State vs. HotQCD")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=6.9, framealpha=0.93)

    # (b) Tricritical boundary in resonance chiral coupling x_s
    ax = axes[1]
    sm = [r for r in tri if r["smooth_crossover"]]
    fo = [r for r in tri if r["first_order_tricritical"]]
    ax.plot([r["x_s_resonance"] for r in tri], [r["T_ch_MeV"] for r in tri], color="0.45", lw=1.5, ls="--", zorder=3)
    ax.scatter([r["x_s_resonance"] for r in sm], [r["T_ch_MeV"] for r in sm], s=65, marker="o", color="#0072B2", edgecolor="k", zorder=5, label=r"Smooth crossover ($N_{\rm roots}=1$)")
    ax.scatter([r["x_s_resonance"] for r in fo], [r["T_ch_MeV"] for r in fo], s=72, marker="X", color="#D55E00", edgecolor="k", zorder=6, label=r"1st-order tricritical jump ($N_{\rm roots}\geq 3$)")
    ax.axhline(156.5, color="#009E73", lw=1.5, ls="-.", label=r"Lattice QCD $T_{\rm pc} = 156.5$ MeV")
    if sm and fo:
        x_mid = 0.5 * (sm[-1]["x_s_resonance"] + fo[0]["x_s_resonance"])
        ax.axvline(x_mid, color="#D55E00", lw=1.1, ls=":")
        ax.text(x_mid - 0.02, 165.0, f"Tricritical\n$x_s^{{\\rm crit}}\\approx {x_mid:.2f}$", ha="right", fontsize=7.6, color="#D55E00", fontweight="bold")
    ax.set_xlim(-0.04, 0.85)
    ax.set_ylim(148.0, 208.0)
    ax.set_xlabel(r"Resonance chiral coupling ratio $x_s$ ($M_i^* = M_i W/W_0 - x_s f_q \Phi_s$)")
    ax.set_ylabel(r"Chiral crossover / transition temperature $T_{\rm ch}$ (MeV)")
    ax.set_title(r"(b) Hadronic Resonance Tricritical Boundary at $\mu_B = 0$")
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=7.3, framealpha=0.93)

    _save_fig(fig, "fig2_lattice_qcd_hrg_and_tricritical_boundary")


def make_fig3(d11: dict[str, Any]) -> None:
    bns = d11["bns_post_merger_thermal_eos"]
    cpl = bns["cpl_analytic_limit"]
    grid = bns["nvg_thermal_grid_by_T_MeV"]
    rmf30 = bns["gamma_th_T30_head_to_head_SNM"]
    tovs = bns["hot_merger_tov_stars"]

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.2), constrained_layout=True)

    # (a) NVG Gamma_th(n_B, T) vs CPL analytic control
    ax = axes[0, 0]
    t_cols = [("10", "#0072B2", "-"), ("20", "#009E73", "--"), ("40", "#E69F00", "-."), ("60", "#D55E00", ":")]
    for tk, col, ls in t_cols:
        rows = grid[tk]
        ax.plot([r["n_over_n0"] for r in rows], [r["Gamma_th_SNM"] for r in rows], color=col, lw=2.0, ls=ls, label=f"NVG $T={tk}$ MeV")
    ax.plot([r["n_over_n0"] for r in cpl if r["n_over_n0"] >= 1.0], [r["Gamma_th_CPL_SNM"] for r in cpl if r["n_over_n0"] >= 1.0],
            "k*", ms=6.5, lw=0.0, zorder=7, label=r"CPL analytic $T\to 0$ limit")
    ax.axhline(1.75, color="0.4", lw=1.0, ls="--", label=r"Constant NR proxy $\Gamma_{\rm th}=1.75$")
    ax.axhline(4.0 / 3.0, color="0.55", lw=0.9, ls=":", label=r"Ultrarelativistic limit $4/3$")
    ax.set_xlim(0.4, 6.2)
    ax.set_ylim(1.25, 2.22)
    ax.set_xlabel(r"Normalized baryon density $n_B / n_0$")
    ax.set_ylabel(r"Thermal adiabatic index $\Gamma_{\rm th} = 1 + P_{\rm th}/\varepsilon_{\rm th}$")
    ax.set_title(r"(a) Post-Merger Thermal Index $\Gamma_{\rm th}(n_B, T)$ & CPL Control")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.0, ncol=2, framealpha=0.93)

    # (b) Head-to-head Gamma_th at T=30 MeV vs 5 RMFs
    ax = axes[0, 1]
    n_r = [r["n_over_n0"] for r in rmf30["NVG-Bridge8"]]
    ax.plot(n_r, [r["Gamma_th_SNM"] for r in rmf30["NVG-Bridge8"]], "o-", color="#0072B2", lw=2.4, ms=5.0, label="NVG-Bridge8")
    for nm, (col, ls) in RMF_STYLE.items():
        rows = rmf30[nm]
        ax.plot([r["n_over_n0"] for r in rows], [r["Gamma_th_SNM"] for r in rows], color=col, lw=1.6, ls=ls, label=nm)
    ax.axhline(4.0 / 3.0, color="0.5", lw=0.9, ls=":")
    ax.set_xlim(0.9, 5.1)
    ax.set_ylim(1.25, 2.20)
    ax.set_xlabel(r"Normalized baryon density $n_B / n_0$")
    ax.set_ylabel(r"Thermal adiabatic index $\Gamma_{\rm th}$ at $T=30$ MeV")
    ax.set_title(r"(b) Head-to-Head $\Gamma_{\rm th}$ Against Five RMF Functionals")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.3, ncol=2, framealpha=0.93)

    # (c) Stueckelberg Gluon-Gap Survival at T=10..60 MeV
    ax = axes[1, 0]
    for tk, col, ls in t_cols:
        rows = grid[tk]
        ax.plot([r["n_over_n0"] for r in rows], [100.0 * (r["W_over_W0_SNM"] - 1.0) for r in rows], color=col, lw=2.0, ls=ls, label=f"SNM $T={tk}$ MeV")
    rows60 = grid["60"]
    ax.plot([r["n_over_n0"] for r in rows60], [100.0 * (r["W_over_W0_PNM"] - 1.0) for r in rows60], color="#CC79A7", lw=1.9, ls="-.", label=r"PNM $T=60$ MeV")
    ax.axhline(0.0, color="0.3", lw=1.0, ls="--")
    ax.text(4.85, -0.048, r"Stueckelberg protected" + "\n" + r"($W > W_0$ for $n_B > 3.6\,n_0$)", fontsize=7.5, color="#0072B2", ha="center", fontweight="bold")
    ax.set_xlim(0.4, 6.2)
    ax.set_ylim(-0.095, 0.165)
    ax.set_xlabel(r"Normalized baryon density $n_B / n_0$")
    ax.set_ylabel(r"Gluon condensate shift $\delta W / W_0$ (%)")
    ax.set_title(r"(c) Survival of Gluon-Gap Locking up to Merger Core $T=60$ MeV")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.2, framealpha=0.93)

    # (d) Hot Merger Isothermal-Core M(R) curves
    ax = axes[1, 1]
    tov_cols = {0.0: ("#0072B2", "-"), 20.0: ("#009E73", "--"), 40.0: ("#D55E00", "-.")}
    for s in tovs:
        tc = s["T_core_MeV"]
        col, ls = tov_cols[tc]
        pts = s["mr_curve"]
        lbl = f"$T_{{\\rm core}}={tc:.0f}$ MeV ($M_{{\\max}}={s['M_max_Msun']:.3f}\\,M_\\odot$, $\\Delta={s['Delta_Mmax']:+.3f}$)"
        ax.plot([c["R_km"] for c in pts], [c["M_Msun"] for c in pts], color=col, lw=2.2, ls=ls, label=lbl)
    ax.axhspan(2.01, 2.15, color="0.82", alpha=0.5, label=r"PSR J0740+6620 ($2.08\pm 0.07\,M_\odot$)")
    ax.set_xlim(10.8, 14.8)
    ax.set_ylim(0.55, 2.24)
    ax.set_xlabel(r"Gravitational radius $R$ (km)")
    ax.set_ylabel(r"Gravitational mass $M\ (M_\odot)$")
    ax.set_title(r"(d) Hot Post-Merger Neutron-Star $M(R)$ Sequence")
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=7.1, framealpha=0.93)

    _save_fig(fig, "fig3_bns_post_merger_gamma_th_and_gluon_lock")


def make_fig4(d10: dict[str, Any], d11: dict[str, Any]) -> None:
    ft = d10["finite_t_phase_diagram_and_asymmetry"]
    pg = ft["phase_diagram_grid"]
    ct = ft["contours"]
    lg = ft["liquid_gas_critical_point"]
    bes = d11["rhic_bes_cumulants"]["nvg_bridge8_freezeout"]

    fig, ax = plt.subplots(figsize=(7.6, 5.2), constrained_layout=True)
    T_g = np.array(pg["T_MeV"])
    mu_g = np.array(pg["mu_B_MeV"])
    W_pct = 100.0 * (np.array(pg["W_over_W0"]) - 1.0)
    MU, TT = np.meshgrid(mu_g, T_g)
    vmax = max(abs(float(np.min(W_pct))), abs(float(np.max(W_pct))))
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    pcm = ax.pcolormesh(MU, TT, W_pct, cmap="RdBu_r", norm=norm, shading="gouraud", alpha=0.72)
    cbar = fig.colorbar(pcm, ax=ax, pad=0.02, aspect=24)
    cbar.set_label(r"Gluon condensate shift $\delta W/W_0 = 100(W/W_0 - 1)$ (%)", fontsize=8.8)

    w_sep_pts = []
    for i, tv in enumerate(T_g):
        row = W_pct[i]
        for j in range(len(mu_g) - 1):
            if row[j] < -1.0e-4 and row[j + 1] >= 0.0:
                frac = -row[j] / (row[j + 1] - row[j])
                w_sep_pts.append((float(mu_g[j] + frac * (mu_g[j + 1] - mu_g[j])), float(tv)))
                break
    ax.plot([p[0] for p in w_sep_pts], [p[1] for p in w_sep_pts], color="k", lw=2.5, label=r"Stueckelberg separatrix $W = W_0$")
    ax.plot([p["mu_B_MeV"] for p in ct["chiral_crossover_M_half"]], [p["T_MeV"] for p in ct["chiral_crossover_M_half"]],
            color="#0072B2", lw=2.0, ls="--", label=r"Chiral crossover $M_{\rm eff}/M_N = 0.5$")
    ax.plot([p["mu_B_MeV"] for p in ct["conformal_Delta_zero"]], [p["T_MeV"] for p in ct["conformal_Delta_zero"]],
            color="#009E73", lw=2.0, ls="-.", label=r"Conformal contour $\Delta = 0$")

    # 1. HotQCD lattice axis
    ax.plot([0.0, 0.0], [110.0, 175.0], color="#CC79A7", lw=5.0, solid_capstyle="round", zorder=6, label=r"HotQCD lattice ($\mu_B=0$, Paper 3)")
    # 2. STAR BES-I/II freeze-out line
    ax.plot([r["mu_B_MeV"] for r in bes], [r["T_MeV"] for r in bes], "D-", color="#E69F00", ms=5.0, lw=2.0, markeredgecolor="k", zorder=7,
            label=r"RHIC BES-I/II freeze-out ($200 \to 3.0$ GeV)")
    # 3. BNS post-merger core band (T = 15..60 MeV, mu_B = 1050..1600 MeV)
    bns_box = Rectangle((1050.0, 15.0), 540.0, 45.0, facecolor="#D55E00", alpha=0.22, edgecolor="#8B0000", lw=1.8, zorder=5,
                        label=r"BNS post-merger core ($T=15\text{–}60$ MeV)")
    ax.add_patch(bns_box)
    ax.text(1320.0, 38.0, "BNS Merger\nCores", fontsize=7.8, color="#7F0000", ha="center", va="center", fontweight="bold", zorder=6)
    # 4. Liquid-gas critical point & cold NS line
    ax.scatter([lg["mu_B_c_MeV"]], [lg["T_c_MeV"]], s=75, marker="o", color="#E69F00", edgecolor="k", zorder=8, label=f"Liquid–gas CP ($T_c={lg['T_c_MeV']:.1f}$ MeV)")
    ax.annotate("", xy=(1620.0, 12.0), xytext=(930.0, 12.0), arrowprops=dict(arrowstyle="->", lw=2.3, color="k"))
    ax.text(1180.0, 5.0, r"Cold NS interiors ($T=0$, Papers 1 & 2)", fontsize=7.6, color="k", fontweight="bold", ha="center")

    ax.set_xlim(-25.0, 1650.0)
    ax.set_ylim(0.0, 230.0)
    ax.set_xlabel(r"Baryon chemical potential $\mu_B$ (MeV)")
    ax.set_ylabel(r"Temperature $T$ (MeV)")
    ax.set_title(r"Unified NVG QCD Phase Landscape: Colliders $\leftrightarrow$ BNS Mergers $\leftrightarrow$ Cold Stars")
    ax.legend(loc="lower left", bbox_to_anchor=(0.04, 0.08), fontsize=7.0, framealpha=0.94)

    _save_fig(fig, "fig4_unified_hic_to_bns_trajectory_map")


def main() -> int:
    _configure_style()
    d10 = json.loads(B10_PATH.read_text(encoding="utf-8"))
    d11 = json.loads(B11_PATH.read_text(encoding="utf-8"))
    make_fig1(d11)
    make_fig2(d11)
    make_fig3(d11)
    make_fig4(d10, d11)
    print(f"Wrote 4 PDF+PNG figure pairs to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
