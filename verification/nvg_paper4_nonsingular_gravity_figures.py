#!/usr/bin/env python3
"""Generate 4 publication-grade vector PDF + 300-DPI PNG figures for Paper 4 (Frontiers 1 + 4).

Reads verified ``verification/nvg_frontier1_bounce_nogo_litebird_results.json`` and
``verification/nvg_frontier4_hayward_qnm_shadow_lisa_results.json`` and writes
outputs to ``preprints/figures_paper4_nonsingular_gravity/``.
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
OUT_DIR = ROOT / "preprints" / "figures_paper4_nonsingular_gravity"
F1_PATH = HERE / "nvg_frontier1_bounce_nogo_litebird_results.json"
F4_PATH = HERE / "nvg_frontier4_hayward_qnm_shadow_lisa_results.json"


def _configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.6,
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


def make_fig1(f1: dict[str, Any]) -> None:
    b1 = f1["bounce_kappa_g_1_bag"]
    b2 = f1["bounce_kappa_g_W0_4"]
    stab = b1["stability_by_scale"]
    kw = [r["K_w"] for r in stab]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), constrained_layout=True)

    # (a) No-ghost and no-gradient stability across K_w
    ax = axes[0]
    ax.plot(kw, [r["Q_S_min"] for r in stab], "o-", color="#0072B2", lw=2.2, ms=5.0,
            label=r"$Q_{S,\min}(K_w)$ ($\kappa_g=1$)")
    ax.plot(kw, [r["Q_S_max"] for r in stab], "s--", color="#56B4E9", lw=1.7, ms=4.2,
            label=r"$Q_{S,\max}(K_w)$")
    ax.plot(kw, [r["cs2_eff_min"] for r in stab], "^-", color="#009E73", lw=2.0, ms=5.0,
            label=r"$c_{S,\mathrm{eff},\min}^2(K_w)$")
    ax.plot(kw, [r["cs2_eff_max"] for r in stab], "d--", color="#D55E00", lw=1.7, ms=4.4,
            label=r"$c_{S,\mathrm{eff},\max}^2(K_w)$")
    ax.axhline(0.0, color="black", lw=1.0, ls=":")
    ax.axhspan(-0.5, 0.0, color="#D55E00", alpha=0.08, label="Ghost / gradient domain")
    ax.set_xscale("log")
    ax.set_ylim(-0.35, 12.2)
    ax.set_xlabel(r"Dimensionless cuscuton stiffness $K_w$")
    ax.set_ylabel(r"Perturbation stability coefficients")
    ax.set_title(r"(a) Global Bounce Stability Beyond Horndeski No-Go")
    ax.grid(True, which="both")
    ax.legend(loc="upper left", fontsize=7.2, framealpha=0.93)
    ax.text(
        0.53, 0.50,
        "Symbolic proof:\n"
        r"$\mathcal{L}_X + 2X\mathcal{L}_{XX} \equiv 0$" + "\n"
        r"$c_T^2 \equiv 1$ exact" + "\n"
        r"$Q_{S,\min} = 1.505 > 0$" + "\n"
        r"$c_{S,\mathrm{eff}}^2 \in [0.342, 2.652]$",
        transform=ax.transAxes,
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F8FB", edgecolor="#0072B2", lw=0.8),
    )

    # (b) Mode transfer ratios and Wronskian accuracy
    ax = axes[1]
    sc1 = b1["scalar_ms_mode_transfer"]
    te1 = b1["tensor_mode_transfer"]
    sc2 = b2["scalar_ms_mode_transfer"]
    te2 = b2["tensor_mode_transfer"]
    ks = [r["k_tc"] for r in sc1]
    ax.plot(ks, [r["power_transfer_ratio"] for r in sc1], "o-", color="#0072B2", lw=2.1, ms=4.8,
            label=r"Scalar MS ($\kappa_g=1$)")
    ax.plot(ks, [r["power_transfer_ratio"] for r in te1], "s-", color="#D55E00", lw=2.0, ms=4.6,
            label=r"Tensor GW ($\kappa_g=1$)")
    ax.plot(ks, [r["power_transfer_ratio"] for r in sc2], "o--", color="#56B4E9", lw=1.6, ms=4.0,
            label=r"Scalar MS ($\kappa_g=4/\lambda_W$)")
    ax.plot(ks, [r["power_transfer_ratio"] for r in te2], "s--", color="#E69F00", lw=1.6, ms=4.0,
            label=r"Tensor GW ($\kappa_g=4/\lambda_W$)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Dimensionless wavenumber $k\,\tau_c$")
    ax.set_ylabel(r"Bounce power transfer ratio $|u_{\mathrm{out}}/u_{\mathrm{in}}|^2$")
    ax.set_title(r"(b) Mukhanov--Sasaki & Tensor Transfer Across Bounce")
    ax.grid(True, which="both")
    ax.legend(loc="lower left", fontsize=7.3, framealpha=0.93)
    ax.text(
        0.04, 0.80,
        f"Max Wronskian err:\n"
        f"  $\\kappa_g=1$: {b1['max_mode_wronskian_err']:.2e}\n"
        f"  $\\kappa_g=4/\\lambda_W$: {b2['max_mode_wronskian_err']:.2e}\n"
        f"Max Ham. err: {b1['max_constraint_error']:.2e}",
        transform=ax.transAxes,
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.7", lw=0.7),
    )

    _save_fig(fig, "fig1_bounce_stability_and_wronskian")


def make_fig2(f1: dict[str, Any]) -> None:
    lb = f1["litebird_low_l_forecast"]
    rows = lb["rows"]
    ells = [r["ell"] for r in rows]
    ratio = [r["r_over_r_star"] for r in rows]
    r_ref = [r["r_at_ref_rstar_0_003"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), constrained_layout=True)

    ax = axes[0]
    ax.plot(ells, ratio, "o-", color="#0072B2", lw=2.3, ms=5.2,
            label=r"$r(\ell)/r_* = 1 - \exp[-(\ell/\ell_c)^2]$")
    ax.axvline(lb["l_c"], color="#D55E00", ls="--", lw=1.4,
               label=rf"Bounce scale $\ell_c = {lb['l_c']:.1f}$")
    ax.axhline(1.0, color="0.5", ls=":", lw=1.0, label="Unattenuated UV plateau")
    ax.annotate(rf"$\ell=2$: ${ratio[0]:.4f}$", xy=(2, ratio[0]), xytext=(3.6, 0.14),
                arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.0), fontsize=8.0, color="#0072B2")
    ax.set_xscale("log")
    ax.set_xlim(1.8, 230)
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel(r"CMB multipole $\ell$")
    ax.set_ylabel(r"Relative tensor amplitude $r(\ell)/r_*$")
    ax.set_title(r"(a) Low-$\ell$ Primordial Tensor Suppression Profile")
    ax.grid(True, which="both")
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.93)

    ax = axes[1]
    ax.plot(ells, [v * 1e3 for v in r_ref], "s-", color="#009E73", lw=2.2, ms=5.0,
            label=rf"Forecasted $r(\ell)$ at $r_* = {lb['r_star_reference']:.3f}$")
    ax.axhline(1.0, color="#D55E00", ls="--", lw=1.6, label=r"LiteBIRD target $\sigma(r) = 1.0\times 10^{-3}$")
    ax.axhspan(0.0, 1.0, color="#D55E00", alpha=0.08)
    ax.fill_between(ells, 0.0, [v * 1e3 for v in r_ref], color="#009E73", alpha=0.10)
    ax.set_xscale("log")
    ax.set_xlim(1.8, 230)
    ax.set_ylim(0.0, 3.45)
    ax.set_xlabel(r"CMB multipole $\ell$")
    ax.set_ylabel(r"Tensor-to-scalar ratio $r(\ell)\times 10^{3}$")
    ax.set_title(r"(b) Observational Signature at LiteBIRD Sensitivity")
    ax.grid(True, which="both")
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.93)
    ax.text(
        0.04, 0.80,
        r"$r(\ell=2) = 7.26\times 10^{-4} < \sigma_{\mathrm{LiteBIRD}}$" + "\n"
        + r"$r(\ell\geq 10) = 3.00\times 10^{-3}$ (plateau)",
        transform=ax.transAxes,
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.7", lw=0.7),
    )

    _save_fig(fig, "fig2_litebird_low_l_tensor_suppression")


def make_fig3(f4: dict[str, Any]) -> None:
    scan = f4["hayward_horizon_shadow_qnm_scan"]
    td = f4["time_domain_cross_check"]
    ltilde = [r["l_tilde"] for r in scan]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), constrained_layout=True)

    # (a) Horizons, photon sphere, and shadow radius
    ax = axes[0]
    ax.plot(ltilde, [r["shadow_bc_over_M"] for r in scan], "o-", color="#0072B2", lw=2.3, ms=5.0,
            label=r"Shadow impact $b_c / M$ (EHT)")
    ax.plot(ltilde, [r["r_ph_over_M"] for r in scan], "s--", color="#009E73", lw=1.9, ms=4.5,
            label=r"Photon sphere $r_{\mathrm{ph}}/M$")
    ax.plot(ltilde, [r["r_plus_over_M"] for r in scan], "^-", color="#D55E00", lw=1.9, ms=4.5,
            label=r"Outer horizon $r_+/M$")
    ax.plot(ltilde, [r["r_minus_over_M"] for r in scan], "v:", color="#CC79A7", lw=1.8, ms=4.5,
            label=r"Inner de Sitter horizon $r_-/M$")
    ax.set_xlabel(r"Dimensionless regularization parameter $\tilde{\ell} = \ell_{\mathrm{NVG}} / (M/M_{\mathrm{ext}})$")
    ax.set_ylabel(r"Geometric scale $(r, b_c) / M$")
    ax.set_title(r"(a) Regular Hayward Horizon & Shadow Shrinkage")
    ax.grid(True)
    ax.legend(loc="center left", fontsize=7.3, framealpha=0.93)
    ax.text(
        0.55, 0.72,
        f"At $\\tilde{{\\ell}}=0.75$:\n"
        f"  $\\Delta b_c/b_c = {scan[-1]['shadow_shift_percent_vs_Schw']:.2f}\\%$\n"
        f"  $T_H/T_{{H,\\mathrm{{Schw}}}} = {scan[-1]['T_H_over_T_H_Schw']:.3f}$",
        transform=ax.transAxes,
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.7", lw=0.7),
    )

    # (b) QNM real & imaginary shifts + TD verification
    ax = axes[1]
    ax.plot(ltilde, [r["l2_shift_omegaR_percent"] for r in scan], "o-", color="#0072B2", lw=2.2, ms=4.8,
            label=r"$\ell=2$ frequency shift $\Delta\omega_R$ (WKB3)")
    ax.plot(ltilde, [r["l2_shift_omegaI_percent"] for r in scan], "s-", color="#D55E00", lw=2.2, ms=4.8,
            label=r"$\ell=2$ damping shift $\Delta\omega_I$ (WKB3)")
    # Plot 1+1D time-domain check points normalized to Schwarzschild WKB3 baseline
    schw_r = scan[0]["l2_wkb3_M_omega_R"]
    schw_i = scan[0]["l2_wkb3_M_omega_I"]
    td_lt = [r["l_tilde"] for r in td]
    td_dr = [100.0 * (r["td_M_omega_R"] - schw_r) / schw_r for r in td]
    td_di = [100.0 * (r["td_M_omega_I"] - schw_i) / schw_i for r in td]
    ax.scatter(td_lt, td_dr, marker="D", s=46, facecolors="none", edgecolors="black", linewidths=1.4, zorder=8,
               label=r"1+1D time-domain cross-check ($\omega_R$)")
    ax.scatter(td_lt, td_di, marker="^", s=50, facecolors="none", edgecolors="black", linewidths=1.4, zorder=8,
               label=r"1+1D time-domain cross-check ($\omega_I$)")
    ax.axhline(0.0, color="0.5", lw=0.9, ls=":")
    ax.set_xlabel(r"Dimensionless regularization parameter $\tilde{\ell}$")
    ax.set_ylabel(r"Shift vs. Schwarzschild (%)")
    ax.set_title(r"(b) Ringdown Hardening & Time-Domain Cross-Check")
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=7.2, framealpha=0.93)
    ax.text(
        0.04, 0.72,
        "WKB3 vs. 1+1D wave solver:\n"
        r"  $|\Delta\omega_R|/\omega_R \leq 0.33\%$" + "\n"
        + r"  $|\Delta\omega_I|/\omega_I \leq 1.13\%$",
        transform=ax.transAxes,
        fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.7", lw=0.7),
    )

    _save_fig(fig, "fig3_hayward_shadow_and_qnm_shift")


def make_fig4(f4: dict[str, Any]) -> None:
    st = f4["stellar_mass_bh_forecasts_at_ell_NVG"]
    lisa = f4["lisa_emri_tidal_heating_null"]
    mac = f4["macroscopic_scales"]["kappa_g_1_vacuum_bag"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), constrained_layout=True)

    # (a) Stellar mass BH QNMs at ell_NVG = 2.202 km
    ax = axes[0]
    ms = [r["M_Msun"] for r in st]
    freqs = [r["f_QNM_Hz"] for r in st]
    taus = [r["tau_QNM_ms"] for r in st]
    l1, = ax.plot(ms, freqs, "o-", color="#0072B2", lw=2.3, ms=5.5, label=r"Ringdown $f_{\mathrm{QNM}}$ (Hz)")
    ax.axvline(mac["M_crit_Msun"], color="#D55E00", ls="--", lw=1.6,
               label=rf"Horizon threshold $M_{{\mathrm{{crit}}}} = {mac['M_crit_Msun']:.3f}\,M_\odot$")
    ax.axvspan(0.5, mac["M_crit_Msun"], color="#D55E00", alpha=0.08, label="Horizonless compact core domain")
    ax.set_xlabel(r"Black-hole mass $M\,(M_\odot)$")
    ax.set_ylabel(r"Fundamental $\ell=2$ QNM frequency $f_{\mathrm{QNM}}$ (Hz)", color="#0072B2")
    ax.tick_params(axis="y", labelcolor="#0072B2")
    ax.set_xlim(1.2, 32.0)
    ax.grid(True)

    ax2 = ax.twinx()
    l2, = ax2.plot(ms, taus, "s--", color="#009E73", lw=1.9, ms=4.8, label=r"Damping time $\tau_{\mathrm{QNM}}$ (ms)")
    ax2.set_ylabel(r"Damping time $\tau_{\mathrm{QNM}}$ (ms)", color="#009E73")
    ax2.tick_params(axis="y", labelcolor="#009E73")
    ax.set_title(r"(a) Mass-Gap Ringdown Scale ($\ell_{\mathrm{NVG}} = 2.202\,\mathrm{km}$)")
    lines = [l1, l2] + [h for h in ax.get_legend_handles_labels()[0][1:]]
    labels = [l1.get_label(), l2.get_label()] + ax.get_legend_handles_labels()[1][1:]
    ax.legend(lines, labels, loc="upper right", fontsize=7.0, framealpha=0.93)

    # (b) LISA EMRI tidal heating null
    ax = axes[1]
    x = np.arange(len(lisa))
    w = 0.34
    kerr = [r["dPhi_Kerr_cycles"] for r in lisa]
    hless = [r["dPhi_horizonless_remnant_cycles"] for r in lisa]
    ax.bar(x - w / 2, kerr, width=w, color="#D55E00", edgecolor="black", lw=0.7,
           label=r"Classical Kerr BH ($\Delta\Phi_{\mathrm{tidal}} \approx 32$ cycles)")
    ax.bar(x + w / 2, hless, width=w, color="#0072B2", edgecolor="black", lw=0.7,
           label=r"Horizonless ultra-compact remnant ($0$ cycles)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['M_SMBH_Msun']:.0e}\n$M_\\odot$" for r in lisa])
    ax.set_ylim(0.0, 41.0)
    ax.set_xlabel(r"Supermassive primary mass $M_{\mathrm{SMBH}}$")
    ax.set_ylabel(r"1-yr LISA EMRI tidal-heating phase shift (cycles)")
    ax.set_title(r"(b) LISA Horizon vs. Horizonless Tidal-Heating Discriminant")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=7.3, framealpha=0.93)
    ax.text(
        0.04, 0.57,
        "Honest scale separation:\n"
        r"For SMBHs ($10^6\,M_\odot$), $\ell_{\mathrm{NVG}}/M \approx 1.5\times 10^{-6}$" + "\n"
        "(horizonful Hayward metric is indistinguishable from Kerr;\n"
        "LISA null test probes horizonless core alternatives).",
        transform=ax.transAxes,
        fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.7", lw=0.7),
    )

    _save_fig(fig, "fig4_stellar_bh_mass_gap_and_lisa_null")


def main() -> None:
    _configure_style()
    f1 = json.loads(F1_PATH.read_text(encoding="utf-8"))
    f4 = json.loads(F4_PATH.read_text(encoding="utf-8"))
    make_fig1(f1)
    make_fig2(f1)
    make_fig3(f4)
    make_fig4(f4)
    print(f"Generated 4 Paper-4 figure pairs in {OUT_DIR}")


if __name__ == "__main__":
    main()
