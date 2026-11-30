#!/usr/bin/env python3
"""Generate 4 publication-grade vector PDF + 300-DPI PNG figures for Paper 10.

Reads verified Cycle-9 artifacts:
  - verification/nvg_frontier15_baby_universe_israel_larged_results.json
  - verification/nvg_frontier16_kerr_hayward_ergoregion_stability_results.json
  - verification/nvg_frontier19_desi_w0wa_s8_cuscuton_results.json
and emits outputs into preprints/figures_paper10_baby_universe_ergoregion_desi/.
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
OUT_DIR = ROOT / "preprints" / "figures_paper10_baby_universe_ergoregion_desi"
F15_PATH = HERE / "nvg_frontier15_baby_universe_israel_larged_results.json"
F16_PATH = HERE / "nvg_frontier16_kerr_hayward_ergoregion_stability_results.json"
F19_PATH = HERE / "nvg_frontier19_desi_w0wa_s8_cuscuton_results.json"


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


def make_fig1(f15: dict[str, Any]) -> None:
    scales = f15["nvg_vacuum_scales"]
    m_crit = float(scales["M_crit_Hayward_Msun"])
    scan = f15["part_a_israel_baby_universe"]["gamma_tension_scan"]
    part_b = f15["part_b_entropy_cycle_vs_branching_tree"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)

    # (a) BGG / FMM Israel junction baby-universe threshold M_baby(gamma)
    ax = axes[0]
    gammas = [r["gamma"] for r in scan]
    mbaby = [r["M_baby_Msun"] for r in scan]
    ax.plot(gammas, mbaby, "o-", color="#0072B2", lw=2.0, ms=5.5, label=r"$M_{\rm baby}(\gamma)$ (BGG/FMM Israel junction)")
    ax.axhline(m_crit, color="#D55E00", lw=1.6, ls="--", label=rf"Static Hayward horizon $M_{{\rm crit}}={m_crit:.4f}\,M_\odot$")
    ax.scatter([gammas[0]], [mbaby[0]], s=85, color="#009E73", zorder=5, edgecolor="#111111", lw=0.8,
               label=rf"QCD dilaton wall ($\gamma_{{\rm QCD}}=1.44\times 10^{{-19}}$, $M_{{\rm baby}}={mbaby[0]:.4f}\,M_\odot$)")
    ax.set_xscale("log")
    ax.set_xlim(3.0e-20, 3.0)
    ax.set_ylim(0.0, 2.15)
    ax.set_xlabel(r"Dimensionless wall tension $\gamma = 2\pi G_N \sigma_{\rm wall} \ell_{\rm NVG}$")
    ax.set_ylabel(r"Critical mass [$M_\odot$]")
    ax.set_title(r"(a) Thin-Wall Baby-Universe Nucleation Threshold ($\rho_c = U_W(0)$)")
    ax.grid(True, which="both")
    ax.legend(loc="center left", fontsize=7.0, framealpha=0.93)
    ax.text(0.05, 0.72,
            r"Every NVG BH ($M > 1.937\,M_\odot$)" + "\n" +
            r"exceeds $M_{\rm baby} = 0.7455\,M_\odot$" + "\n" +
            r"(normal flips beyond $x_{\rm pinch}=1$)",
            transform=ax.transAxes, fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.32", fc="#FFFDF6", ec="#CCCCCC"))

    # (b) Linear Tolman entropy growth vs branching core entropy reset
    ax = axes[1]
    cyc = part_b["tolman_linear_cycles"]
    ns_cyc = [r["cycle_N"] for r in cyc]
    s_tol = [r["S_over_S0"] for r in cyc]
    ax.plot(ns_cyc, s_tol, "s-", color="#CC79A7", lw=2.0, ms=5.5,
            label=r"Linear Tolman chain $S_N/S_0$ ($\alpha=0.666$, $r_S=1.467$/cycle)")
    ax.axhline(1.0, color="#333333", lw=1.0, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel(r"Linear bounce cycle index $N$")
    ax.set_ylabel(r"Cumulative entropy ratio $S_N / S_0$")
    ax.set_title(r"(b) Linear Tolman Runaway vs. Branching Entropy Reset")
    ax.grid(True, which="both")

    # Twin inset bar-like readout of S_dS,core / S_BH(M_parent)
    br = part_b["branching_baby_universe_masses"]
    txt_lines = [r"\textbf{Branching Tree Core Reset}" if False else r"Branching Core Entropy $S_{\rm dS,core}/S_{\rm BH}$:"]
    for r in br[:4]:
        txt_lines.append(rf"  $M={r['M_parent_Msun']:.0f}\,M_\odot \rightarrow {r['S_dS_core_over_S_BH']:.4f}$")
    txt_lines.append(rf"  $M=10^6\,M_\odot \rightarrow {br[-1]['S_dS_core_over_S_BH']:.2e}$")
    ax.text(0.36, 0.10, "\n".join(txt_lines), transform=ax.transAxes, fontsize=7.4,
            bbox=dict(boxstyle="round,pad=0.35", fc="#F4FAFF", ec="#99BBDD"))
    ax.annotate(rf"$S_{{20}}/S_0 = {s_tol[-1]:.1f}$", xy=(20, s_tol[-1]), xytext=(12.2, s_tol[-1] * 0.45),
                arrowprops=dict(arrowstyle="->", color="#CC79A7", lw=1.0), fontsize=7.8, color="#882255")
    ax.legend(loc="upper left", fontsize=7.2, framealpha=0.93)

    _save_fig(fig, "fig1_israel_junction_entropy_tree")


def make_fig2(f15: dict[str, Any]) -> None:
    part_c = f15["part_c_large_d_and_spectral_flow"]
    tang = part_c["tangherlini_hayward_large_D"]
    spec = part_c["spectral_dimension_flow"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)

    # (a) Large-D Tangherlini-Hayward horizon thinning & D-ball collapse
    ax = axes[0]
    ds_th = np.array([r["D"] for r in tang], dtype=float)
    th_x_d = np.array([r["thinning_times_D"] for r in tang], dtype=float)
    r_ext = np.array([r["r_ext_over_ell"] for r in tang], dtype=float)
    ax.plot(ds_th, r_ext, "o-", color="#0072B2", lw=2.0, ms=5.5, label=r"$r_{\rm ext}(D)/\ell = \sqrt{(D-1)/(D-3)}$")
    ax.axhline(1.0, color="#0072B2", lw=0.9, ls=":")
    ax.plot(ds_th, th_x_d, "s--", color="#D55E00", lw=1.7, ms=5.0, label=r"Membrane scaling $(r_{\rm ext}/\ell - 1)\cdot D \to 1$")
    ax.set_xscale("log")
    ax.set_xlabel(r"Spacetime dimension $D$")
    ax.set_ylabel(r"Horizon radius / membrane scaling")
    ax.set_title(r"(a) Large-$D$ Tangherlini--Hayward Horizon Thinning")
    ax.set_ylim(0.85, 3.15)
    ax.grid(True, which="both")
    ax.legend(loc="upper right", fontsize=7.2, framealpha=0.93)
    ax.text(0.05, 0.10,
            rf"Unit ball $V_D(1)$ peaks at $D={part_c['unit_ball_peak_D']}$ ($V_5={part_c['unit_ball_V5']:.3f}$)" + "\n" +
            rf"Collapses to $V_{{50}}(1) = {part_c['unit_ball_V50']:.2e}$",
            transform=ax.transAxes, fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.3", fc="#FFFDF6", ec="#CCCCCC"))

    # (b) Spectral dimension flow 4 -> 2
    ax = axes[1]
    sig = np.array([r["sigma_over_ell2"] for r in spec], dtype=float)
    ds_cus = np.array([r["d_s_cuscuton_z3"] for r in spec], dtype=float)
    ds_lor = np.array([r["d_s_lorentz_control_z1"] for r in spec], dtype=float)
    ax.plot(sig, ds_cus, "o-", color="#009E73", lw=2.1, ms=5.5, label=r"NVG Cuscuton UV ($z=3$: $\omega^2 = k^2 + \ell^4 k^6$)")
    ax.plot(sig, ds_lor, "x--", color="#444444", lw=1.5, ms=6.0, label=r"Lorentzian negative control ($z=1$: $d_s \equiv 4$)")
    ax.set_xscale("log")
    ax.set_ylim(1.75, 4.25)
    ax.set_xlabel(r"Euclidean diffusion scale $\sigma / \ell_{\rm UV}^2$")
    ax.set_ylabel(r"Spectral dimension $d_s(\sigma) = -2\,d\ln P/d\ln\sigma$")
    ax.set_title(r"(b) Smooth Dimensional Reduction $d_s: 4 \to 2$ Near Bounce Throat")
    ax.grid(True, which="both")
    ax.legend(loc="center right", fontsize=7.3, framealpha=0.93)
    ax.annotate(r"UV filament limit $d_s \to 2.000$", xy=(1e-6, ds_cus[0]), xytext=(1.5e-5, 2.25),
                arrowprops=dict(arrowstyle="->", color="#009E73", lw=1.0), fontsize=7.6)

    _save_fig(fig, "fig2_large_d_membrane_and_spectral_flow")


def make_fig3(f16: dict[str, Any]) -> None:
    m_onset = float(f16["M_ergoregion_onset_Msun"])
    audits = f16["mass_gap_instability_audits"]
    # Recreate Kerr-Hayward critical horizon curve from verified F7 exact values
    spins_c = np.array([0.0, 0.3, 0.5, 0.7, 0.9])
    m_crit_c = np.array([1.9369, 2.0941, 2.4386, 3.2308, 6.0947])

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)

    # (a) Mass-spin phase diagram
    ax = axes[0]
    sp_fine = np.linspace(0.0, 0.9, 100)
    mc_fine = np.interp(sp_fine, spins_c, m_crit_c)
    ax.fill_between(sp_fine, 0.8, m_onset, color="#E8F6EC", alpha=0.85, label=r"No horizon & NO ergoregion ($M < 1.937\,M_\odot$)")
    ax.fill_between(sp_fine, m_onset, mc_fine, color="#FFF2DF", alpha=0.85, label=r"Horizonless + Ergoregion shell ($1.937 < M < M_{\rm crit}(a)$)")
    ax.fill_between(sp_fine, mc_fine, 7.2, color="#EAEAEA", alpha=0.85, label=r"Horizonful Kerr--Hayward BH ($R_{\rm core}=0$, stable)")
    ax.plot(sp_fine, mc_fine, "-", color="#222222", lw=2.0, label=r"Horizon boundary $M_{\rm crit}(a/M)$")
    ax.axhline(m_onset, color="#009E73", lw=1.6, ls="--", label=r"Ergoregion onset $M = 1.9369\,M_\odot$")

    # Plot audited points
    ax.scatter([0.90], [1.50], marker="o", s=65, color="#009E73", edgecolor="#111111", zorder=5)
    ax.text(0.64, 1.44, r"$1.50\,M_\odot$ (ctrl: safe)", fontsize=7.2, color="#006644")
    for r in audits:
        m_v, a_v = r["M_Msun"], r["a_over_M"]
        unst = r["unquenched_regular_core_mode"]["is_unstable_omega_I_gt_0"]
        col = "#D55E00" if unst else "#0072B2"
        mk = "^" if unst else "s"
        ax.scatter([a_v], [m_v], marker=mk, s=70, color=col, edgecolor="#111111", zorder=6)
        tag = f"{m_v:.1f} Msun\n" + ("unst." if unst else "stable")
        dx = -0.15 if a_v >= 0.85 else 0.02
        ax.text(a_v + dx, m_v + 0.14, rf"${m_v:.1f}\,M_\odot$ ({'unstable' if unst else 'stable'})", fontsize=7.0, color=col)

    ax.set_xlim(0.0, 0.95)
    ax.set_ylim(1.0, 7.0)
    ax.set_xlabel(r"Dimensionless spin $a / M$")
    ax.set_ylabel(r"Compact object mass $M\ [M_\odot]$")
    ax.set_title(r"(a) Kerr--Hayward Ergoregion & Stability Phase Diagram")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=6.8, framealpha=0.94)

    # (b) Unquenched growth timescale tau_ergo & critical core absorption
    ax = axes[1]
    unst_rows = [r for r in audits if r["unquenched_regular_core_mode"]["is_unstable_omega_I_gt_0"]]
    labels = [rf"${r['M_Msun']:.1f}\,M_\odot$" + "\n" + rf"$a={r['a_over_M']:.2f}$" for r in unst_rows]
    taus = [r["unquenched_regular_core_mode"]["tau_ergo_s"] for r in unst_rows]
    acrit_s0 = [r["superradiance_scalar_s0"]["A_crit_min_core_absorption"] for r in unst_rows]
    xpos = np.arange(len(unst_rows))

    b1 = ax.bar(xpos - 0.17, taus, width=0.32, color="#D55E00", alpha=0.85, label=r"Unquenched $\tau_{\rm ergo} = 1/\omega_I\ [\mathrm{s}]$ ($R_{\rm core}=1$)")
    ax.set_yscale("log")
    ax.set_ylim(1.0, 1.0e6)
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels)
    ax.set_ylabel(r"Instability e-folding time $\tau_{\rm ergo}\ [\mathrm{s}]$", color="#B24700")
    ax.grid(True, axis="y")
    for idx, tv in enumerate(taus):
        ax.text(xpos[idx] - 0.17, tv * 1.3, f"{tv:.1f} s" if tv < 1e3 else f"{tv:.2e} s", ha="center", fontsize=7.0, color="#883300")

    ax2 = ax.twinx()
    b2 = ax2.bar(xpos + 0.17, acrit_s0, width=0.32, color="#0072B2", alpha=0.85, label=r"Scalar $A_{\rm crit}^{(s=0)}$ lower bound")
    ax2.axhline(unst_rows[0]["A_crit_s2_teukolsky_upper_bound"], color="#555555", ls="--", lw=1.2,
                label=r"Spin-2 Teukolsky envelope $A_{\rm crit}^{(s=2)} \simeq 0.58$")
    ax2.set_yscale("log")
    ax2.set_ylim(1.0e-8, 2.0)
    ax2.set_ylabel(r"Required core absorption $A_{\rm crit}$", color="#005588")
    ax.set_title(r"(b) Friedman Growth Timescales vs. Quenching Threshold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=6.7, framealpha=0.94)

    _save_fig(fig, "fig3_kerr_hayward_ergoregion_mass_gap")


def make_fig4(f19: dict[str, Any]) -> None:
    bg = f19["background_models_bao_cmb"]
    cus = bg["NVG_GhostFree_Cuscuton_w0waCDM"]
    th = bg["NVG_Thawing_theta_ODE"]
    nt = f19["neutrino_tension_audit"]
    cases = f19["exact_gr_growth_and_s8_cases"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)

    # (a) Dynamic dark energy w(z): Thawing theta vs Ghost-free Cuscuton
    ax = axes[0]
    zs = np.linspace(0.0, 2.5, 200)
    a_arr = 1.0 / (1.0 + zs)
    w_cus = cus["w0"] + cus["wa"] * (1.0 - a_arr)
    w_th = th["w0_CPL_fit"] + th["wa_CPL_fit"] * (1.0 - a_arr)
    ax.plot(zs, w_cus, "-", color="#D55E00", lw=2.2, label=rf"NVG Ghost-Free Cuscuton ($w_0={cus['w0']:.3f}$, $w_a={cus['wa']:.3f}$)")
    ax.plot(zs, w_th, "--", color="#0072B2", lw=2.0, label=rf"Thawing $\theta$-ODE ($w \geq -1$ strictly, non-phantom)")
    ax.axhline(-1.0, color="#222222", lw=1.1, ls=":")
    ax.fill_between(zs, -1.6, -1.0, color="#FFF0EB", alpha=0.45)
    ax.text(1.55, -1.04, r"Phantom divide $w=-1$", fontsize=7.5, color="#444444")
    ax.set_xlim(0.0, 2.4)
    ax.set_ylim(-1.55, -0.68)
    ax.set_xlabel(r"Redshift $z$")
    ax.set_ylabel(r"Dark-energy equation of state $w(z)$")
    ax.set_title(r"(a) Cuscuton Phantom Crossing vs. Thawing $\theta$-Field")
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=7.0, framealpha=0.94)

    # Neutrino tension relief callout box
    ax.text(0.45, 0.68,
            r"DESI DR2 $\Sigma m_\nu = 58.68\ \mathrm{meV}$ pull:" + "\n" +
            rf"  Flat $\Lambda$CDM: ${nt['DESI_DR2_LCDM_pull_sigma']:.2f}\sigma$" + "\n" +
            rf"  Cuscuton $w_0 w_a$: ${nt['DESI_DR2_w0waCDM_pull_sigma']:.2f}\sigma$ ($<1\sigma$!)",
            transform=ax.transAxes, fontsize=7.4,
            bbox=dict(boxstyle="round,pad=0.33", fc="#FFFDF6", ec="#CC8866"))

    # (b) Exact GR linear growth f*sigma_8(z) and S8 separation
    ax = axes[1]
    styles = {
        "Case1_LambdaCDM_Control_A0": ("--", "#444444", "o", rf"$\Lambda$CDM ($A=0$, $S_8={cases[0]['S8']:.3f}$)"),
        "Case2_Cuscuton_w0wa_A0": (":", "#CC79A7", "^", rf"Cuscuton $w_0 w_a$ only ($A=0$, $S_8={cases[1]['S8']:.3f}$)"),
        "Case3_LambdaCDM_plus_PBH_Drag": ("-.", "#0072B2", "s", rf"$\Lambda$CDM + PBH drag ($S_8={cases[2]['S8']:.3f}$)"),
        "Case4_Joint_Cuscuton_w0wa_plus_PBH_Drag": ("-", "#009E73", "D", rf"Joint Cuscuton + drag $A={f19['calibrated_pbh_drag_A_on_cuscuton']:.3f}$ ($S_8={cases[3]['S8']:.4f}$)"),
    }
    for c in cases:
        ls, col, mk, lbl = styles[c["case"]]
        zp = [r["z"] for r in c["fsigma8_profile"]]
        fp = [r["f_sigma8"] for r in c["fsigma8_profile"]]
        ax.plot(zp, fp, ls=ls, color=col, marker=mk, ms=4.5, lw=1.9, label=lbl)

    ax.set_xlabel(r"Redshift $z$")
    ax.set_ylabel(r"Linear growth rate $f\sigma_8(z)$")
    ax.set_title(r"(b) Exact GR Linear Growth ODE ($3/a + E'/E$) & $S_8$ Resolution")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=6.9, framealpha=0.94)

    _save_fig(fig, "fig4_desi_cuscuton_w0wa_and_s8_growth")


def main() -> int:
    _configure_style()
    f15 = json.loads(F15_PATH.read_text(encoding="utf-8"))
    f16 = json.loads(F16_PATH.read_text(encoding="utf-8"))
    f19 = json.loads(F19_PATH.read_text(encoding="utf-8"))
    make_fig1(f15)
    make_fig2(f15)
    make_fig3(f16)
    make_fig4(f19)
    print(f"Generated 4 figure pairs in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
