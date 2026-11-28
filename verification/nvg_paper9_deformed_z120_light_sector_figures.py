#!/usr/bin/env python3
"""Generate 4 publication-grade vector PDF + 300-DPI PNG figures for Paper 9.

Reads verified:
  - verification/nvg_frontier10_deformed_superheavy_fission_results.json
  - verification/nvg_frontier14_neutrino_axion_light_sector_results.json
and emits outputs into preprints/figures_paper9_deformed_z120_light_sector/.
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
OUT_DIR = ROOT / "preprints" / "figures_paper9_deformed_z120_light_sector"


def _configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.4,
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


def make_fig1(f10: dict[str, Any]) -> None:
    chain = f10["Og294_deformed_chain"]
    labels = [c["transition"].replace("_to_", r" $\to$ ") for c in chain]
    x = np.arange(len(chain))
    q_exp = np.array([c["Q_alpha_exp_MeV"] for c in chain])
    q_sph = np.array([c["Q_alpha_sph_MeV"] for c in chain])
    q_def = np.array([c["Q_alpha_def_MeV"] for c in chain])
    bf = np.array([c["B_f_parent_MeV"] for c in chain])
    ta = np.array([c["log10_T_alpha_s"] for c in chain])
    tsf = np.array([c["log10_T_SF_s"] for c in chain])

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.25), constrained_layout=True)

    # (a) Og294 alpha chain Q_alpha
    ax = axes[0]
    w = 0.25
    ax.bar(x - w, q_exp, width=w, color="#009E73", label=r"Experiment ($^{294}\mathrm{Og}$ chain)")
    ax.bar(x, q_sph, width=w, color="#56B4E9", label=rf"Spherical ($k_{{\rm fin}}=0$, RMS={f10['Og294_rms_Q_alpha_spherical_MeV']:.3f} MeV)")
    ax.bar(x + w, q_def, width=w, color="#0072B2", label=rf"Deformed $\beta_2$ ($k_{{\rm fin}}=0$, RMS={f10['Og294_rms_Q_alpha_deformed_MeV']:.3f} MeV)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(0.0, 15.5)
    ax.set_ylabel(r"Alpha-decay energy $Q_\alpha\ [\mathrm{MeV}]$")
    ax.set_title(r"(a) Quadrupole Deformation Improves $^{294}\mathrm{Og}$ Chain")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=7.0, framealpha=0.94)

    # (b) Fission barrier & log10(T_alpha) vs log10(T_SF) along Og294 chain
    ax = axes[1]
    ax2 = ax.twinx()
    l1 = ax.plot(x, ta, "o-", color="#0072B2", lw=2.1, ms=5.5, label=r"$\log_{10}(T_\alpha / \mathrm{s})$")
    l2 = ax.plot(x, tsf, "s-", color="#D55E00", lw=2.1, ms=5.5, label=r"$\log_{10}(T_{\rm SF} / \mathrm{s})$")
    l3 = ax2.plot(x, bf, "^--", color="#CC79A7", lw=1.8, ms=5.5, label=r"Fission barrier $B_f\ [\mathrm{MeV}]$")
    ax.set_xticks(x)
    ax.set_xticklabels([c["transition"].split("_to_")[0] for c in chain], fontsize=8.5)
    ax.set_ylim(-10, 48)
    ax2.set_ylim(0.0, 9.5)
    ax.set_xlabel(r"Parent nucleus along $^{294}\mathrm{Og}$ decay chain")
    ax.set_ylabel(r"Half-life exponent $\log_{10}(T_{1/2}/\mathrm{s})$")
    ax2.set_ylabel(r"Fission barrier $B_f\ [\mathrm{MeV}]$", color="#CC79A7")
    ax.set_title(r"(b) Alpha-Decay Survival Over Spontaneous Fission")
    ax.grid(True)
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=7.1, framealpha=0.94)
    _save_fig(fig, "fig1_og294_deformed_chain_and_rms")


def make_fig2(f10: dict[str, Any]) -> None:
    zmap = f10["Z120_fission_survival_map"]
    ns = np.array([r["N"] for r in zmap])
    bfs = np.array([r["B_f_MeV"] for r in zmap])
    betas = np.array([r["beta2_gs"] for r in zmap])
    tas = np.array([r["log10_T_alpha_s"] for r in zmap])
    tsfs = np.array([r["log10_T_SF_s"] for r in zmap])

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.25), constrained_layout=True)

    # (a) Fission barriers and beta2_gs across Z=120
    ax = axes[0]
    ax2 = ax.twinx()
    l1 = ax.plot(ns, bfs, "o-", color="#0072B2", lw=2.2, ms=6.0, label=r"Fission barrier $B_f\ [\mathrm{MeV}]$")
    l2 = ax2.plot(ns, betas, "s--", color="#009E73", lw=1.9, ms=5.0, label=r"Ground-state $\beta_{2,\rm gs}$")
    ax.scatter([184], [8.3647], color="#D55E00", marker="*", s=160, zorder=6, label=r"Optimal $^{304}120$ ($B_f=8.365\ \mathrm{MeV}$)")
    ax.set_xlim(170, 186)
    ax.set_ylim(4.0, 9.4)
    ax2.set_ylim(-0.025, 0.025)
    ax.set_xlabel(r"Neutron number $N$ ($Z = 120$)")
    ax.set_ylabel(r"Fission barrier height $B_f\ [\mathrm{MeV}]$", color="#0072B2")
    ax2.set_ylabel(r"Ground-state quadrupole $\beta_{2,\rm gs}$", color="#009E73")
    ax.set_title(r"(a) $Z=120$ Fission Barriers & Near-Sphericity at $N=184$")
    ax.grid(True)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=7.2, framealpha=0.94)

    # (b) Half-life competition log10(T_alpha) vs log10(T_SF)
    ax = axes[1]
    ax.plot(ns, tsfs, "s-", color="#D55E00", lw=2.2, ms=5.5, label=r"$\log_{10}(T_{\rm SF} / \mathrm{s})$")
    ax.plot(ns, tas, "o-", color="#0072B2", lw=2.2, ms=5.5, label=r"$\log_{10}(T_\alpha / \mathrm{s})$")
    ax.fill_between(ns, tas, tsfs, color="#009E73", alpha=0.14, label=r"Fission survival margin ($+18.3$ to $+40.3$ dec.)")
    ax.annotate(r"$^{304}120$ margin: $+40.3\ \mathrm{decades}$", (184, 37.04),
                textcoords="offset points", xytext=(-115, -18), fontsize=7.4,
                arrowprops=dict(arrowstyle="->", color="#444444"))
    ax.set_xlim(170, 186)
    ax.set_ylim(-12.0, 44.0)
    ax.set_xlabel(r"Neutron number $N$ ($Z = 120$)")
    ax.set_ylabel(r"Half-life exponent $\log_{10}(T_{1/2}/\mathrm{s})$")
    ax.set_title(r"(b) $\alpha$-Decay vs.\ Spontaneous Fission Survival Map")
    ax.grid(True)
    ax.legend(loc="center left", fontsize=7.0, framealpha=0.94)
    _save_fig(fig, "fig2_z120_fission_barriers_and_survival")


def make_fig3(f14: dict[str, Any]) -> None:
    nu = f14["neutrino_theta_seesaw_NO"]
    cb = nu["cosmological_bounds"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.25), constrained_layout=True)

    # (a) Neutrino mass spectrum and kinematic observables
    ax = axes[0]
    cats = [r"$m_1$", r"$m_2$", r"$m_3$", r"$m_\beta$", r"$m_{\beta\beta,\max}$", r"$\Sigma m_\nu$"]
    vals = [nu["m1_meV"], nu["m2_meV"], nu["m3_meV"], nu["m_beta_meV"], nu["m_bb_max_meV"], nu["Sigma_m_nu_meV"]]
    cols = ["#999999", "#56B4E9", "#0072B2", "#009E73", "#CC79A7", "#D55E00"]
    bars = ax.bar(range(len(cats)), vals, color=cols, edgecolor="#222222", lw=0.7)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 1.1, f"{v:.2f}", ha="center", va="bottom", fontsize=7.3)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0.0, 68.0)
    ax.set_ylabel(r"Neutrino mass observable $[\mathrm{meV}]$")
    ax.set_title(r"(a) Cornered $\theta$-Seesaw Normal Ordering ($m_1 = 0$)")
    ax.grid(True, axis="y")
    ax.text(
        0.04, 0.72,
        r"$m_{\beta\beta} \in [1.44,\ 3.66]\ \mathrm{meV}$" + "\n"
        r"$\Sigma m_\nu = 58.68\ \mathrm{meV}$ exact floor",
        transform=ax.transAxes,
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F4F8FB", edgecolor="#0072B2", lw=0.8),
    )

    # (b) Cosmological bounds & DESI DR2 tension
    ax = axes[1]
    y_pos = np.arange(4)
    labels = ["Planck 2018 (UL)", "DESI DR1 (UL)", r"NVG $\theta$-seesaw", "CMB-S4 sensitivity"]
    sig_val = nu["Sigma_m_nu_meV"]
    ax.barh([0], [cb["Planck_UL_meV"]], color="#999999", alpha=0.55, height=0.48)
    ax.barh([1], [cb["DESI_DR1_UL_meV"]], color="#56B4E9", alpha=0.75, height=0.48)
    ax.errorbar([sig_val], [2], xerr=[[0.5], [0.5]], fmt="o", color="#D55E00", ms=8.0, lw=2.0, capsize=4)
    ax.barh([3], [cb["CMBS4_sigma_meV"]], color="#009E73", alpha=0.75, height=0.48)
    ax.axvline(sig_val, color="#D55E00", ls="--", lw=1.4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.set_xlim(0.0, 132.0)
    ax.set_xlabel(r"Sum of neutrino masses $\Sigma m_\nu\ [\mathrm{meV}]$")
    ax.set_title(r"(b) Near-Term Cosmological Falsifiability & DESI DR2 Tension")
    ax.grid(True, axis="x")
    ax.text(
        0.48, 0.14,
        rf"NVG prediction: $\Sigma m_\nu = {sig_val:.2f}\ \mathrm{{meV}}$" + "\n"
        rf"DESI DR2 pull: ${cb['DESI_DR2_contested_pull_sigma']:.2f}\sigma$ below floor" + "\n"
        rf"CMB-S4 ($1\sigma={cb['CMBS4_sigma_meV']:.0f}\ \mathrm{{meV}}$): $\sim 3.9\sigma$ test",
        transform=ax.transAxes,
        fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFF7F2", edgecolor="#D55E00", lw=0.8),
    )
    _save_fig(fig, "fig3_neutrino_seesaw_and_desi_cmbs4")


def make_fig4(f14: dict[str, Any]) -> None:
    hs = f14["theta_haloscope_protocol"]
    sr = f14["superradiance_pbh_window"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), constrained_layout=True)

    # (a) Haloscope target frequency & coupling
    ax = axes[0]
    m_grid = np.geomspace(1.0, 200.0, 200)
    g_ksvz = hs["g_theta_gamma_KSVZ_GeV_inv"] * (m_grid / hs["m_theta_ueV"])
    g_dfsz = hs["g_theta_gamma_DFSZ_GeV_inv"] * (m_grid / hs["m_theta_ueV"])
    ax.plot(m_grid, g_ksvz, "-", color="#0072B2", lw=2.0, label=r"KSVZ QCD-axion / $\theta$ band")
    ax.plot(m_grid, g_dfsz, "--", color="#56B4E9", lw=1.8, label=r"DFSZ QCD-axion / $\theta$ band")
    ax.scatter([hs["m_theta_ueV"]], [hs["g_theta_gamma_KSVZ_GeV_inv"]], color="#D55E00", marker="*", s=160, zorder=6,
               label=rf"NVG KSVZ: $m_\theta={hs['m_theta_ueV']:.2f}\ \mu\mathrm{{eV}}$ ($12.80\ \mathrm{{GHz}}$)")
    ax.scatter([hs["m_theta_ueV"]], [hs["g_theta_gamma_DFSZ_GeV_inv"]], color="#009E73", marker="D", s=65, zorder=6,
               label=rf"NVG DFSZ ($g={hs['g_theta_gamma_DFSZ_GeV_inv']:.2e}\ \mathrm{{GeV}}^{{-1}}$)")
    ax.axvline(hs["m_theta_ueV"], color="#CC79A7", ls=":", lw=1.4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(2.0, 150.0)
    ax.set_ylim(2.0e-16, 1.5e-13)
    ax.set_xlabel(r"Scalar-pseudoscalar mass $m_\theta\ [\mu\mathrm{eV}]$")
    ax.set_ylabel(r"Photon coupling $|g_{\theta\gamma}|\ [\mathrm{GeV}^{-1}]$")
    ax.set_title(r"(a) Cornered $\theta$-Dark-Matter Haloscope Target ($12.80\ \mathrm{GHz}$)")
    ax.grid(True, which="both")
    ax.legend(loc="lower right", fontsize=6.9, framealpha=0.94)
    ax.text(
        0.04, 0.72,
        rf"$c_\nu=1.0$, $f_{{\rm DM}}={hs['f_DM_fraction']:.2f}$, $f_a={hs['f_a_GeV']:.2e}\ \mathrm{{GeV}}$" + "\n"
        rf"$f_\theta={hs['f_theta_GHz']:.3f}\ \mathrm{{GHz}}$, $\Delta\nu={hs['linewidth_Hz']/1e3:.2f}\ \mathrm{{kHz}}$ ({hs['benchmark_scan_time_hours']:.0f} h)",
        transform=ax.transAxes,
        fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F4F8FB", edgecolor="#0072B2", lw=0.8),
    )

    # (b) PBH superradiance window vs stellar/SMBH null
    ax = axes[1]
    m_bhs = np.geomspace(1.0e-8, 10.0, 250)
    alpha_sr = 0.41 * (m_bhs / sr["M_PBH_mid_Msun_alpha041"])
    ax.plot(m_bhs, alpha_sr, "-", color="#0072B2", lw=2.1, label=r"Gravitational fine-structure $\alpha_{\rm SR} = G M m_\theta$")
    ax.axhspan(0.2, 0.5, color="#009E73", alpha=0.18, label=r"Superradiant spin-down band ($\alpha_{\rm SR}\in [0.2, 0.5]$)")
    ax.axvspan(sr["M_PBH_lo_Msun_alpha02"], sr["M_PBH_hi_Msun_alpha05"], color="#E69F00", alpha=0.20,
               label=r"Planetary PBH window ($5.05\times 10^{-7}\text{–}1.26\times 10^{-6}\,M_\odot$)")
    ax.scatter([sr["M_PBH_mid_Msun_alpha041"]], [0.41], color="#D55E00", s=70, zorder=6)
    ax.scatter([3.0], [sr["stellar_3Msun_alpha_suppression"]], color="#CC79A7", marker="X", s=85, zorder=6,
               label=rf"Stellar $3\,M_\odot$ BH ($\alpha_{{\rm SR}}={sr['stellar_3Msun_alpha_suppression']:.2e}$: unaffected)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.0e-8, 10.0)
    ax.set_ylim(1.0e-3, 1.0e7)
    ax.set_xlabel(r"Black-hole / PBH mass $M_{\rm BH}\ [M_\odot]$")
    ax.set_ylabel(r"Superradiance coupling $\alpha_{\rm SR}$")
    ax.set_title(r"(b) Planetary PBH Superradiance vs.\ Stellar Null")
    ax.grid(True, which="both")
    ax.legend(loc="lower right", fontsize=6.8, framealpha=0.94)
    _save_fig(fig, "fig4_theta_haloscope_12p8ghz_and_pbh_sr")


def main() -> None:
    _configure_style()
    f10 = json.loads((HERE / "nvg_frontier10_deformed_superheavy_fission_results.json").read_text(encoding="utf-8"))
    f14 = json.loads((HERE / "nvg_frontier14_neutrino_axion_light_sector_results.json").read_text(encoding="utf-8"))
    make_fig1(f10)
    make_fig2(f10)
    make_fig3(f14)
    make_fig4(f14)
    print(f"Generated 4 Paper 9 figure pairs in {OUT_DIR}")


if __name__ == "__main__":
    main()
