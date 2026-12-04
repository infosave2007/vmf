#!/usr/bin/env python3
"""Generate 4 publication-grade vector PDF + 300-DPI PNG figures for Paper 7.

Reads verified:
  - verification/nvg_frontier7_echo_comb_1p1d_results.json
  - verification/nvg_frontier8_cosmological_gw_comb_muares_results.json
  - verification/data/nvg_residual_stack_results.csv (240 O1-O4b coherent events)
  - verification/nvg_echo_hierarchical_upper_limit_p2s3_results.json
and emits outputs into preprints/figures_paper7_gw_combs_echo_o4/.
"""
from __future__ import annotations

import csv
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
from scipy.stats import chi2, kstest

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_DIR = ROOT / "preprints" / "figures_paper7_gw_combs_echo_o4"
F7_PATH = HERE / "nvg_frontier7_echo_comb_1p1d_results.json"
F8_PATH = HERE / "nvg_frontier8_cosmological_gw_comb_muares_results.json"
CSV_PATH = HERE / "data" / "nvg_residual_stack_results.csv"
P2S3_PATH = HERE / "nvg_echo_hierarchical_upper_limit_p2s3_results.json"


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


def make_fig1(f7: dict[str, Any]) -> None:
    scans = f7["echo_comb_1p1d_scans"]
    ctrl = f7["horizonful_negative_control"]
    colors = ["#0072B2", "#D55E00", "#009E73"]
    markers = ["o", "s", "^"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), constrained_layout=True)

    # (a) Time-domain 1+1D echo peak amplitudes
    ax = axes[0]
    for sc, col, mk in zip(scans, colors, markers):
        ts = [p["t_M"] for p in sc["echo_peaks"]]
        amps = [p["env_amp"] for p in sc["echo_peaks"]]
        lbl = (rf"$\tilde{{\ell}}={sc['l_tilde']:.4f}$ ($M={sc['M_phys_Msun_at_ell_NVG']:.3f}\,M_\odot$, "
               rf"$R_{{\rm eff}}={sc['R_eff_emergent']:.3f}$)")
        ax.plot(ts, amps, marker=mk, ls="-", color=col, lw=1.9, ms=5.0, label=lbl)

    c_ts = [p["t_M"] for p in ctrl["echo_peaks"]]
    c_amps = [p["env_amp"] for p in ctrl["echo_peaks"]]
    ax.plot(c_ts, c_amps, marker="X", ls="none", color="#333333", ms=7.0,
            label=r"Horizonful control ($\tilde{\ell}=0.50$, $n_{\rm echo}=0$)")
    ax.axhline(0.01, color="#555555", lw=0.9, ls=":")
    ax.set_yscale("log")
    ax.set_xlim(-20, 820)
    ax.set_ylim(2.5e-3, 0.55)
    ax.set_xlabel(r"Dimensionless coordinate time $t / M$")
    ax.set_ylabel(r"Pulse envelope peak $|\Psi_{\ell=2}|$")
    ax.set_title(r"(a) Parameter-Free $1+1$D Axial Regge--Wheeler Echoes")
    ax.grid(True, which="both")
    ax.legend(loc="upper right", fontsize=6.9, framealpha=0.93)
    ax.text(
        0.04, 0.07,
        r"Emergent reflection (no manual mirror):" + "\n"
        r"$\Delta t_{\rm echo} = 2.364,\,1.667,\,1.195\ \mathrm{ms}$" + "\n"
        r"Horizonful post-ringdown max $< 0.0032$",
        transform=ax.transAxes,
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F4F8FB", edgecolor="#0072B2", lw=0.8),
    )

    # (b) FFT comb teeth Mf
    ax = axes[1]
    for idx, (sc, col, mk) in enumerate(zip(scans, colors, markers)):
        teeth = np.array(sc["fft_comb_teeth_Mf"])
        n_idx = np.arange(len(teeth))
        ax.plot(n_idx, teeth, marker=mk, ls="-", color=col, lw=1.9, ms=5.2,
                label=(rf"$\tilde{{\ell}}={sc['l_tilde']:.4f}$: "
                       rf"$\Delta f={sc['comb_spacing_phys_Hz']:.1f}\ \mathrm{{Hz}}$"))
    ax.set_xlabel(r"Resonant cavity comb tooth index $k$")
    ax.set_ylabel(r"Normalized tooth frequency $M f_k$")
    ax.set_title(r"(b) Uniformly Spaced FFT Comb Teeth ($M f_k$)")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.3, framealpha=0.93)
    ax.text(
        0.48, 0.10,
        r"Harmonic tooth spacings $M\Delta f$:" + "\n"
        r"$\tilde{\ell}=0.7715$: $0.00428$ ($423.0\ \mathrm{Hz}$)" + "\n"
        r"$\tilde{\ell}=0.7735$: $0.00625$ ($599.8\ \mathrm{Hz}$)" + "\n"
        r"$\tilde{\ell}=0.7775$: $0.00822$ ($836.6\ \mathrm{Hz}$)",
        transform=ax.transAxes,
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF9F2", edgecolor="#D55E00", lw=0.8),
    )
    _save_fig(fig, "fig1_1p1d_echo_comb_and_reflectivity")


def make_fig2(f7: dict[str, Any], p2s3: dict[str, Any], csv_rows: list[dict[str, str]]) -> None:
    spins = [r["a_over_M"] for r in f7["kerr_hayward_spin_thresholds"]]
    mcrits = [r["M_crit_Msun_at_ell_NVG"] for r in f7["kerr_hayward_spin_thresholds"]]
    ms_obs = np.array([float(r["mass_final"]) for r in csv_rows])
    ps_obs = np.sort(np.array([float(r["p"]) for r in csv_rows]))
    r90_obs = np.array([float(r["rho90"]) for r in csv_rows])

    fisher_stat = -2.0 * float(np.sum(np.log(np.clip(ps_obs, 1e-12, 1.0))))
    fisher_p = float(chi2.sf(fisher_stat, 2 * len(ps_obs)))
    ks_stat, ks_p = kstest(ps_obs, "uniform")
    a90_raw = float(p2s3["sensitivity"]["posterior"]["upper90_raw"])

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.35), constrained_layout=True)

    # (a) Kerr-Hayward spin threshold vs O1-O4b 240 events mass range
    ax = axes[0]
    ax.plot(spins, mcrits, "o-", color="#0072B2", lw=2.2, ms=5.5, label=r"Kerr--Hayward $M_{\rm crit}(a/M)$")
    ax.fill_between(spins, 0.5, mcrits, color="#56B4E9", alpha=0.18, label=r"Horizonless echo-comb window")
    ax.axhspan(float(ms_obs.min()), 25.0, color="#009E73", alpha=0.12,
               label=rf"All 240 O1--O4b events ($M_f \geq {ms_obs.min():.2f}\,M_\odot$)")
    ax.axhline(float(ms_obs.min()), color="#009E73", lw=1.3, ls="--")
    for idx_pt in (0, 2, 3, 4, 5):
        ax.annotate(f"{mcrits[idx_pt]:.2f}", (spins[idx_pt], mcrits[idx_pt]),
                    textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.4, color="#004477")
    ax.set_yscale("log")
    ax.set_xlim(-0.04, 1.03)
    ax.set_ylim(1.2, 35.0)
    ax.set_xlabel(r"Dimensionless Kerr spin $a / M$")
    ax.set_ylabel(r"Critical horizonless mass threshold $M_{\rm crit}\ [M_\odot]$")
    ax.set_title(r"(a) Spin-Lifted Horizonless Threshold vs.\ O1--O4b Masses")
    ax.grid(True, which="both")
    ax.legend(loc="lower right", fontsize=7.2, framealpha=0.93)
    ax.text(
        0.04, 0.67,
        r"$M_{\rm crit}(0) = 1.94\,M_\odot \to M_{\rm crit}(0.9) = 6.10\,M_\odot$" + "\n"
        r"O1--O4b ($N=240$): $0/240$ with $M_f \leq 6.1\,M_\odot$" + "\n"
        r"($M_{f,\min}=7.20\,M_\odot$, median $57.9\,M_\odot$)",
        transform=ax.transAxes,
        fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F4F8FB", edgecolor="#0072B2", lw=0.8),
    )

    # (b) Empirical CDF of 240 archival p-values
    ax = axes[1]
    cdf_y = np.arange(1, len(ps_obs) + 1) / len(ps_obs)
    ax.plot([0, 1], [0, 1], "k--", lw=1.3, label=r"Exact Uniform null $U(0,1)$")
    ax.step(ps_obs, cdf_y, where="post", color="#D55E00", lw=2.1,
            label=r"240 O1--O4b residual-subtracted events")
    # highlight loudest event GW250114
    ax.scatter([0.6169], [np.mean(ps_obs <= 0.6169)], color="#CC79A7", s=45, zorder=5,
               label=r"GW250114 (SNR=78.6, $p=0.617$, $\rho_{90}=3.11$)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel(r"Coherent time-slide look-elsewhere $p$-value")
    ax.set_ylabel(r"Cumulative fraction of O1--O4b events")
    ax.set_title(r"(b) 240-Event O1--O4b Stack Uniformity & P2-S3 Audit")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.0, framealpha=0.93)
    ax.text(
        0.37, 0.06,
        f"Fisher $\\chi^2 = {fisher_stat:.1f}$ (dof 480): $p={fisher_p:.3f}$\n"
        f"KS vs $U(0,1)$: $D={ks_stat:.4f}$, $p={ks_p:.3f}$\n"
        f"$p<0.05$: $9/240$ ($3.75\\%$); med $\\rho_{{90}}={np.median(r90_obs):.2f}$\n"
        f"P2-S3 ($N={p2s3['n_events']}$): $A_{{90,\\rm syn}}={a90_raw:.4f}$ (no raw strain)",
        transform=ax.transAxes,
        fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFF7F2", edgecolor="#D55E00", lw=0.8),
    )
    _save_fig(fig, "fig2_kerr_hayward_spin_and_o1o4_240stack")


def make_fig3(f8: dict[str, Any]) -> None:
    scan = f8["o3_action_scan"]
    nuc = f8["nucleation_summary"]
    vars_dict = f8["sensitivity_variants"]
    ts = np.array([r["T_MeV"] for r in scan])
    s3t = np.array([r["S3_over_T"] for r in scan])
    targ = np.array([r["nucleation_target_4lnTH"] for r in scan])
    alphas = np.array([r["alpha"] for r in scan])

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.25), constrained_layout=True)

    # (a) Exact O(3) bounce action and nucleation
    ax = axes[0]
    ax.plot(ts, np.clip(s3t, 1.0, 2.0e4), "o-", color="#0072B2", lw=2.0, ms=4.5, label=r"$S_3(T)/T$ (exact $O(3)$ shooting)")
    ax.plot(ts, targ, "--", color="#D55E00", lw=1.8, label=r"Nucleation target $4\ln(T/H) \approx 171$")
    ax.axvline(nuc["T_spin_MeV"], color="#CC79A7", ls=":", lw=1.4, label=rf"Spinodal $T_{{\rm spin}}={nuc['T_spin_MeV']:.1f}\ \mathrm{{MeV}}$")
    ax.axvline(nuc["T_star_MeV"], color="#009E73", ls="-.", lw=1.5, label=rf"Nucleation $T_*={nuc['T_star_MeV']:.1f}\ \mathrm{{MeV}}$")
    ax.axvline(nuc["T_c_MeV"], color="#555555", ls="--", lw=1.2, label=rf"Critical $T_c={nuc['T_c_MeV']:.1f}\ \mathrm{{MeV}}$")
    ax.set_yscale("log")
    ax.set_xlim(155, 355)
    ax.set_ylim(10.0, 1.5e3)
    ax.set_xlabel(r"Temperature $T\ [\mathrm{MeV}]$")
    ax.set_ylabel(r"Euclidean bounce action $S_3 / T$")
    ax.set_title(r"(a) Derrick-Verified $O(3)$ Recondensation Action")
    ax.grid(True, which="both")
    ax.legend(loc="upper left", fontsize=6.7, framealpha=0.93)
    ax.text(
        0.04, 0.06,
        rf"$T_* = {nuc['T_star_MeV']:.2f}\ \mathrm{{MeV}}$" + "\n"
        rf"$\alpha = {nuc['alpha']:.4f},\ \beta/H = {nuc['beta_over_H']:.1f}$" + "\n"
        rf"Virial err $= {abs(nuc['derrick_virial_rel_err']):.1e}$",
        transform=ax.transAxes,
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F4F8FB", edgecolor="#0072B2", lw=0.8),
    )

    # (b) Alpha curve + sensitivity variants in (f_peak, Omega_peak)
    ax = axes[1]
    pts = [
        ("Frozen baseline", nuc["f_peak_uHz"], nuc["Omega_peak_h2"], "#0072B2", "o"),
        (r"Strong tilt ($3\times$)", vars_dict["strong_tilt_3x"]["f_peak_uHz"], vars_dict["strong_tilt_3x"]["Omega_peak_h2"], "#D55E00", "s"),
        (r"Early onset ($T_\chi=150$)", vars_dict["early_onset_Tchi150"]["f_peak_uHz"], vars_dict["early_onset_Tchi150"]["Omega_peak_h2"], "#009E73", "^"),
    ]
    for lbl, fp, om, col, mk in pts:
        ax.scatter([fp], [om], color=col, marker=mk, s=90, zorder=5, label=f"{lbl}: ({fp:.2f} $\\mu$Hz, {om:.2e})")
    ax.axhline(1.0e-16, color="#E69F00", ls="--", lw=1.4, label=r"$\mu$Ares sensitivity floor ($10^{-16}$)")
    ax.set_yscale("log")
    ax.set_xlim(155.0, 165.0)
    ax.set_ylim(5.0e-17, 5.0e-15)
    ax.set_xlabel(r"Peak GW frequency $f_{\rm peak}\ [\mu\mathrm{Hz}]$")
    ax.set_ylabel(r"Peak spectral density $\Omega_{\rm GW,peak} h^2$")
    ax.set_title(r"(b) Robustness Across Tilt & Onset Variants ($\mu$Ares Band)")
    ax.grid(True, which="both")
    ax.legend(loc="lower left", fontsize=6.8, framealpha=0.93)

    ax_in = ax.inset_axes([0.52, 0.56, 0.43, 0.36])
    ax_in.plot(ts, alphas, "-", color="#CC79A7", lw=1.8)
    ax_in.set_yscale("log")
    ax_in.set_title(r"Transition $\alpha(T)$", fontsize=7.5)
    ax_in.tick_params(labelsize=6.8)
    ax_in.grid(True, alpha=0.3)

    _save_fig(fig, "fig3_o3_bounce_and_nucleation_dynamics")


def make_fig4(f8: dict[str, Any]) -> None:
    teeth = f8["tolman_2M_comb_teeth"]
    det = f8["detector_confrontation"]
    nuc = f8["nucleation_summary"]

    freqs_hz = np.array([t["freq_uHz"] * 1.0e-6 for t in teeth])
    omegas = np.array([t["Omega_tooth_h2"] for t in teeth])

    fig, ax = plt.subplots(1, 1, figsize=(7.6, 4.3), constrained_layout=True)

    # Stem-like comb teeth on log-log plot
    for fk, ok in zip(freqs_hz, omegas):
        ax.plot([fk, fk], [1.0e-27, ok], color="#56B4E9", lw=1.5, alpha=0.85)
    ax.plot(freqs_hz, omegas, "o-", color="#0072B2", lw=1.9, ms=5.5,
            label=r"Tolman $M \to 2M$ comb teeth ($k=62\dots 77$)")

    # Key confrontational benchmarks
    ax.scatter([nuc["f_peak_Hz"]], [det["muAres_peak_Omega_h2"]], color="#D55E00", marker="*", s=160, zorder=6,
               label=rf"Comb peak: ${nuc['f_peak_uHz']:.1f}\ \mu\mathrm{{Hz}}$, $\Omega h^2 = {det['muAres_peak_Omega_h2']:.2e}$")
    ax.scatter([1.0e-3], [det["LISA_1mHz_Omega_h2"]], color="#009E73", marker="D", s=65, zorder=6,
               label=rf"LISA ($1\ \mathrm{{mHz}}$): $\Omega h^2 = {det['LISA_1mHz_Omega_h2']:.2e}$")
    ax.scatter([32.0e-9], [det["NANOGrav_32nHz_Omega_h2"]], color="#CC79A7", marker="v", s=75, zorder=6,
               label=rf"PTA / NANOGrav ($32\ \mathrm{{nHz}}$): ${det['NANOGrav_32nHz_Omega_h2']:.2e}$ (strict null)")

    # Sensitivity bands
    ax.axhspan(1.0e-27, det["muAres_sensitivity_threshold_h2"], color="#E69F00", alpha=0.14)
    ax.axhline(det["muAres_sensitivity_threshold_h2"], color="#E69F00", ls="--", lw=1.5,
               label=r"$\mu$Ares sensitivity floor ($\sim 10^{-16}$)")
    ax.axvspan(1.0e-9, 1.0e-7, color="#CC79A7", alpha=0.10, label=r"PTA / NANOGrav band")
    ax.axvspan(3.0e-4, 2.0e-2, color="#009E73", alpha=0.10, label=r"LISA band ($0.3\text{–}20\ \mathrm{mHz}$)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(5.0e-9, 5.0e-2)
    ax.set_ylim(1.0e-26, 3.0e-14)
    ax.set_xlabel(r"Gravitational-wave frequency $f\ [\mathrm{Hz}]$")
    ax.set_ylabel(r"Stochastic GW energy density $\Omega_{\rm GW}(f) h^2$")
    ax.set_title(r"Discrete Tolman $M \to 2M$ Cosmological GW Comb: PTA Null, $\mu$Ares, and LISA")
    ax.grid(True, which="both")
    ax.legend(loc="lower right", fontsize=7.2, framealpha=0.94)
    _save_fig(fig, "fig4_cosmological_gw_comb_muares_lisa")


def main() -> None:
    _configure_style()
    f7 = json.loads(F7_PATH.read_text(encoding="utf-8"))
    f8 = json.loads(F8_PATH.read_text(encoding="utf-8"))
    p2s3 = json.loads(P2S3_PATH.read_text(encoding="utf-8"))
    with CSV_PATH.open(newline="", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    make_fig1(f7)
    make_fig2(f7, p2s3, csv_rows)
    make_fig3(f8)
    make_fig4(f8)
    print(f"Generated 4 Paper 7 figure pairs in {OUT_DIR}")


if __name__ == "__main__":
    main()
