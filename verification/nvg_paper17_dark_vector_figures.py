#!/usr/bin/env python3
"""Publication vector figure generator for Paper 17 (Earth overburden, MW satellites, and dark-vector W_D).

Emits 3 vector PDF + 300-DPI PNG figures directly from verified JSON outputs
(`nvg_frontier34_*_results.json` and `nvg_frontier34b_*_results.json`).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

for _blas_var in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent.parent
VER = ROOT / "verification"
if str(VER) not in sys.path:
    sys.path.insert(0, str(VER))

from nvg_frontier34b_dark_vector_wd_resolution_audit import (  # noqa: E402
    AR40_Z_OVER_A,
    CRESST3_BOUND_CM2,
    DARKSIDE50_BOUND_CM2,
    max_epsilon_for_bound,
    sigma_chi_p_kinetic_mixing_cm2,
)

FIG_DIR = ROOT / "preprints" / "figures_paper17_dark_vector_wd"


def _load_json(name: str) -> dict[str, Any]:
    return json.loads((VER / name).read_text(encoding="utf-8"))


def _save_pair(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig1(f34: dict[str, Any]) -> None:
    """Figure 1: SM nucleon-coupled sigma_{chi N}, overburden blindness, and MW satellite ceiling."""
    plt.rcParams.update({"font.size": 10.0, "axes.labelsize": 10.5, "axes.titlesize": 10.8})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    scan = f34["g_NW_scan"]
    g_vals = np.array([r["g_NW"] for r in scan], dtype=float)
    sig_ex = np.array([r["sigma_chiN_exact_cm2"] for r in scan], dtype=float)
    sig_bn = np.array([r["sigma_chiN_born_cm2"] for r in scan], dtype=float)

    bounds = f34["zero_overburden_bounds_cm2"]
    b_cmb = float(bounds["Planck_2018_CMB"])
    b_xqc = float(bounds["XQC_rocket"])
    b_mw = float(bounds["MW_satellites"])

    # Panel (a): exact vs Born sigma_{chi N} vs bounds
    ax1.plot(g_vals, sig_bn, ls="--", lw=1.6, color="#7f7f7f", marker="s", ms=4.5, label="Naive Born approximation")
    ax1.plot(g_vals, sig_ex, ls="-", lw=2.4, color="#1f77b4", marker="o", ms=5.8, label=r"Exact radial Schrödinger ($l=0$)")

    ax1.axhline(b_cmb, color="#2ca02c", ls=":", lw=1.6, label=r"Planck 2018 CMB ($1.7\times 10^{-25}$)")
    ax1.axhline(b_xqc, color="#ff7f0e", ls="-.", lw=1.6, label=r"XQC rocket ($2.0\times 10^{-27}$)")
    ax1.axhline(b_mw, color="#d62728", ls="-", lw=1.6, label=r"Milky Way satellites ($6.0\times 10^{-28}$)")

    ax1.set_yscale("log")
    ax1.set_xlim(4.4, 13.5)
    ax1.set_ylim(2.0e-28, 1.2e-23)
    ax1.set_xlabel(r"Standard Model nucleon vector coupling $g_{NW}$ ($\eta_\chi = 1.20$)")
    ax1.set_ylabel(r"Elastic $\chi$–nucleon cross section $\sigma_{\chi N}\ [\mathrm{cm}^2]$")
    ax1.set_title(r"(a) Direct $\chi$–Nucleon Cross Section ($W_0 = 859\ \mathrm{MeV}$)")
    ax1.grid(True, which="both", alpha=0.22)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.92)
    n_lo = int(round(scan[0]["n_scatters_1p4km_rock"]))
    n_hi = int(round(scan[-1]["n_scatters_1p4km_rock"]))
    ax1.text(
        0.97, 0.05,
        f"Overburden blindness ($1.4$ km rock):\n$N_{{\\rm scatt}} = {n_lo}$–${n_hi}$\n(DarkSide-50 & CRESST-III blind)",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff8e8", edgecolor="#d9822b", alpha=0.95),
    )

    # Panel (b): max allowed dark-baryon fraction f_chi vs g_NW
    f_meso = float(f34["mesogenesis_fraction"]["f_chi_Omega_chi_over_Omega_c"])
    f_mw = np.minimum(1.0, b_mw / sig_ex)
    f_xqc = np.minimum(1.0, b_xqc / sig_ex)

    ax2.plot(g_vals, 100.0 * f_xqc, ls="-.", lw=1.8, color="#ff7f0e", marker="^", ms=5.0, label=r"XQC upper limit ($f_\chi \sigma_{\chi N} < 2\times 10^{-27}$)")
    ax2.plot(g_vals, 100.0 * f_mw, ls="-", lw=2.4, color="#d62728", marker="o", ms=5.8, label=r"Milky Way satellite limit ($f_\chi \sigma_{\chi N} < 6\times 10^{-28}$)")
    ax2.axhline(100.0 * f_meso, color="#1f77b4", ls="--", lw=1.8, label=rf"Mesogenesis relic fraction ($f_\chi = {100.0*f_meso:.1f}\%$)")
    ax2.fill_between(g_vals, 0.0, 100.0 * f_mw, color="#d62728", alpha=0.10)

    ax2.set_xlim(4.4, 13.5)
    ax2.set_ylim(0.0, 34.0)
    ax2.set_xlabel(r"Standard Model nucleon vector coupling $g_{NW}$ ($\eta_\chi = 1.20$)")
    ax2.set_ylabel(r"Allowed dark-baryon DM fraction $f_\chi = \Omega_\chi/\Omega_c\ [\%]$")
    ax2.set_title(r"(b) Tension with Natural Mesogenesis Fraction ($17.0\%$)")
    ax2.grid(True, alpha=0.22)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)
    ax2.annotate(
        f"EOS benchmark ceiling: {100.0*f_mw[0]:.2f}% < {100.0*f_meso:.1f}%",
        xy=(g_vals[0], 100.0 * f_mw[0]),
        xytext=(7.2, 12.6),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.3),
        fontsize=8.3, color="#a81c1c", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#d62728", alpha=0.94),
    )

    fig.tight_layout(w_pad=2.4)
    _save_pair(fig, "fig1_overburden_and_mw_satellite_tension")


def make_fig2(f34b: dict[str, Any]) -> None:
    """Figure 2: Pure dark-vector W_D TOV mass recovery and SIDM mediator mass windows."""
    plt.rcParams.update({"font.size": 10.0, "axes.labelsize": 10.5, "axes.titlesize": 10.8})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    pa = f34b["part_a_tov_dark_vector"]
    gd_scan = pa["GD_scan"]
    gd = np.array([r["G_D_GeV_inv2"] for r in gd_scan], dtype=float)
    mmax = np.array([r["M_max_Msun"] for r in gd_scan], dtype=float)
    m_had = float(pa["frozen_eos_no_chi"]["M_max_Msun"])
    gd_min = float(pa["G_D_min_for_2Msun_GeV_inv2"])

    # Panel (a): M_max(G_D) at g_N_WD = 0
    ax1.axhspan(2.00, 2.15, color="#2ca02c", alpha=0.12, label=r"PSR J0740+6620 threshold ($\geq 2.00\,M_\odot$)")
    ax1.axhline(m_had, color="#4d4d4d", ls=":", lw=1.5, label=rf"Pure hadronic limit ($M_{{\max}}={m_had:.3f}\,M_\odot$)")
    ax1.plot(gd, mmax, ls="-", lw=2.4, color="#1f77b4", marker="o", ms=5.5, label=r"Pure dark vector $W_D$ ($g_{N W_D} = 0$)")
    ax1.axvline(gd_min, color="#d9822b", ls="--", lw=1.3)

    ax1.annotate(
        f"Free-$\\chi$ collapse\n$M_{{\\max}} = {mmax[0]:.3f}\\,M_\\odot$",
        xy=(0.0, mmax[0]), xytext=(520.0, 0.88),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.3),
        fontsize=8.3, color="#a81c1c",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#d62728", alpha=0.92),
    )
    b3000 = pa["benchmark_GD_3000"]
    ax1.annotate(
        f"$G_D = 3000\\ \\mathrm{{GeV}}^{{-2}}$:\n$M_{{\\max}} = {b3000['M_max_Msun']:.3f}\\,M_\\odot$",
        xy=(3000.0, b3000["M_max_Msun"]), xytext=(2750.0, 1.56),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.3),
        fontsize=8.3, color="#124e78",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#1f77b4", alpha=0.92),
    )

    ax1.set_xlim(-180.0, 5180.0)
    ax1.set_ylim(0.62, 2.14)
    ax1.set_xlabel(r"Dark-vector repulsion strength $G_D = (g_D/m_{W_D})^2\ [\mathrm{GeV}^{-2}]$")
    ax1.set_ylabel(r"Maximum neutron-star mass $M_{\max}\ [M_\odot]$")
    ax1.set_title(r"(a) TOV Stability Restored Without Nucleon Coupling")
    ax1.grid(True, alpha=0.22)
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.94)

    # Panel (b): SIDM vs m_WD at G_D = 3000 GeV^-2
    pb = f34b["part_b_sidm_mediator_scan"]["m_WD_scan"]
    m_wd = np.array([r["m_WD_MeV"] for r in pb], dtype=float)
    sig_dw = np.array([r["sigma_T_dwarf_30kms_exact_cm2_g"] for r in pb], dtype=float)
    sig_bl = np.array([r["sigma_T_bullet_authoritative_cm2_g"] for r in pb], dtype=float)
    sig_bl_17 = np.array([r["subdominant_effective_bullet_17pct_cm2_g"] for r in pb], dtype=float)

    ax2.axvspan(1.0, 10.0, color="#d62728", alpha=0.10, label=r"Ultra-light excluded (BBN / $>50\ \mathrm{cm}^2/\mathrm{g}$)")
    ax2.axvspan(100.0, 200.0, color="#ff7f0e", alpha=0.14, label=r"Perturbative $17\%$ meso ($g_D < 4\pi$)")
    ax2.axvspan(300.0, 450.0, color="#2ca02c", alpha=0.14, label=r"Heavy dark-QCD $100\%$ DM ($\sigma_{\rm Bul}<0.5$)")

    ax2.plot(m_wd, sig_dw, ls="--", lw=1.8, color="#7b3294", marker="^", ms=4.5, label=r"Dwarf ($30\ \mathrm{km/s}$, exact $l=0$)")
    ax2.plot(m_wd, sig_bl, ls="-", lw=2.3, color="#1f77b4", marker="o", ms=5.0, label=r"Bullet Cluster ($4000\ \mathrm{km/s}$, $100\%$ DM)")
    ax2.plot(m_wd, sig_bl_17, ls="-.", lw=1.9, color="#e66101", marker="s", ms=4.2, label=r"Subdominant drag ($f_\chi = 17.0\%$)")
    ax2.axhline(0.50, color="#2ca02c", ls=":", lw=1.6, label=r"Bullet Cluster limit ($0.50\ \mathrm{cm}^2/\mathrm{g}$)")

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(0.85, 1000.0)
    ax2.set_ylim(5.0e-3, 4.5e2)
    ax2.set_xlabel(r"Dark-vector mediator mass $m_{W_D}\ [\mathrm{MeV}]$")
    ax2.set_ylabel(r"Self-scattering $\sigma_T/m_\chi\ [\mathrm{cm}^2/\mathrm{g}]$")
    ax2.set_title(r"(b) Self-Interaction Windows at $G_D = 3000\ \mathrm{GeV}^{-2}$")
    ax2.grid(True, which="both", alpha=0.22)
    ax2.legend(loc="upper right", fontsize=7.4, frameon=True, framealpha=0.94)

    fig.tight_layout(w_pad=2.4)
    _save_pair(fig, "fig2_tov_mass_and_sidm_mediator_windows")


def make_fig3(f34: dict[str, Any], f34b: dict[str, Any]) -> None:
    """Figure 3: Kinetic-mixing portal epsilon vs direct/astrophysical bounds and DarkSide-20k target."""
    plt.rcParams.update({"font.size": 10.0, "axes.labelsize": 10.5, "axes.titlesize": 10.8})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    f_meso = float(f34b["mesogenesis_fraction_f_chi"])
    eps_grid = np.geomspace(1.0e-11, 1.0e-4, 220)

    sig_p_350 = np.array([sigma_chi_p_kinetic_mixing_cm2(float(e), 350.0) for e in eps_grid])
    sig_ar_350 = (AR40_Z_OVER_A ** 2) * sig_p_350
    sig_ar_150_meso = f_meso * (AR40_Z_OVER_A ** 2) * np.array(
        [sigma_chi_p_kinetic_mixing_cm2(float(e), 150.0) for e in eps_grid]
    )

    bounds = f34b["part_c_kinetic_mixing_portal"]["bounds_cm2"]

    # Panel (a): sigma(epsilon) vs experiments
    ax1.axhspan(1.0e-43, 1.0e-42, color="#2ca02c", alpha=0.14, label="DarkSide-20k discovery target")
    ax1.axhline(float(bounds["DarkSide50_GeV"]), color="#d62728", ls="-", lw=1.6, label=r"DarkSide-50 ($10^{-41}\ \mathrm{cm}^2$)")
    ax1.axhline(float(bounds["CRESST3_GeV"]), color="#9467bd", ls="--", lw=1.5, label=r"CRESST-III ($10^{-38}\ \mathrm{cm}^2$)")
    ax1.axhline(float(bounds["MW_satellites"]), color="#ff7f0e", ls="-.", lw=1.4, label=r"MW satellites ($6\times 10^{-28}\ \mathrm{cm}^2$)")

    ax1.plot(eps_grid, sig_p_350, ls="--", lw=1.8, color="#4d4d4d", label=r"$\sigma_{\chi p}$ ($m_{W_D}=350\ \mathrm{MeV}$)")
    ax1.plot(eps_grid, sig_ar_350, ls="-", lw=2.4, color="#1f77b4", label=r"$\sigma_{\chi N}^{\rm Ar40}$ ($350\ \mathrm{MeV}$, $100\%$ DM)")
    ax1.plot(eps_grid, sig_ar_150_meso, ls="-.", lw=2.0, color="#e66101", label=r"$f_\chi \sigma_{\chi N}^{\rm Ar40}$ ($150\ \mathrm{MeV}$, $17.0\%$)")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(1.0e-11, 1.0e-4)
    ax1.set_ylim(1.0e-46, 1.0e-26)
    ax1.set_xlabel(r"Kinetic mixing parameter $\varepsilon$")
    ax1.set_ylabel(r"Scattering cross section $[\mathrm{cm}^2]$")
    ax1.set_title(r"(a) Direct Detection Portal ($g_{N W_D} = 0$, $W_D$–$\gamma$ Mixing)")
    ax1.grid(True, which="both", alpha=0.22)
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.93)

    # Panel (b): (m_WD, epsilon) parameter space
    m_grid = np.geomspace(50.0, 859.0, 200)
    eps_ds50_ar_100 = np.array([max_epsilon_for_bound(DARKSIDE50_BOUND_CM2 / (AR40_Z_OVER_A ** 2), float(m)) for m in m_grid])
    eps_ds50_ar_17 = np.array([max_epsilon_for_bound(DARKSIDE50_BOUND_CM2 / (f_meso * (AR40_Z_OVER_A ** 2)), float(m)) for m in m_grid])
    eps_ds20k_ar_100 = np.array([max_epsilon_for_bound(3.0e-43 / (AR40_Z_OVER_A ** 2), float(m)) for m in m_grid])
    eps_cresst_100 = np.array([max_epsilon_for_bound(CRESST3_BOUND_CM2, float(m)) for m in m_grid])

    ax2.axvspan(100.0, 200.0, color="#ff7f0e", alpha=0.14, label=r"Perturbative $17\%$ meso ($100$–$200\ \mathrm{MeV}$)")
    ax2.axvspan(300.0, 450.0, color="#2ca02c", alpha=0.14, label=r"Heavy $100\%$ DM ($300$–$450\ \mathrm{MeV}$)")

    ax2.plot(m_grid, eps_cresst_100, ls=":", lw=1.6, color="#9467bd", label=r"CRESST-III ceiling ($100\%$ DM)")
    ax2.plot(m_grid, eps_ds50_ar_17, ls="-.", lw=2.0, color="#e66101", label=r"DarkSide-50 $^{40}\mathrm{Ar}$ ($17.0\%$ meso)")
    ax2.plot(m_grid, eps_ds50_ar_100, ls="-", lw=2.4, color="#d62728", label=r"DarkSide-50 $^{40}\mathrm{Ar}$ ($100\%$ DM)")
    ax2.plot(m_grid, eps_ds20k_ar_100, ls="--", lw=2.0, color="#1f77b4", label=r"DarkSide-20k reach ($\sim 3\times 10^{-43}$)")
    ax2.fill_between(m_grid, eps_ds50_ar_100, 1.0e-5, color="#d62728", alpha=0.08)

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(50.0, 859.0)
    ax2.set_xticks([50, 100, 150, 200, 300, 450, 600, 859])
    ax2.set_xticklabels(["50", "100", "150", "200", "300", "450", "600", "859"])
    ax2.set_ylim(1.0e-10, 5.0e-6)
    ax2.set_xlabel(r"Dark-vector mediator mass $m_{W_D}\ [\mathrm{MeV}]$")
    ax2.set_ylabel(r"Maximum kinetic mixing $\varepsilon$")
    ax2.set_title(r"(b) Allowed $(m_{W_D}, \varepsilon)$ Parameter Space ($G_D=3000\ \mathrm{GeV}^{-2}$)")
    ax2.grid(True, which="both", alpha=0.22)
    ax2.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.94)

    fig.tight_layout(w_pad=2.4)
    _save_pair(fig, "fig3_kinetic_mixing_darkside20k_target")


def main() -> int:
    f34 = _load_json("nvg_frontier34_chi_direct_detection_overburden_cmb_audit_results.json")
    f34b = _load_json("nvg_frontier34b_dark_vector_wd_resolution_audit_results.json")
    make_fig1(f34)
    make_fig2(f34b)
    make_fig3(f34, f34b)
    print(f"Generated 3 vector figure pairs (PDF+PNG) in {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
