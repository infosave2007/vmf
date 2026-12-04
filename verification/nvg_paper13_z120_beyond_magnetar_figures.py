#!/usr/bin/env python3
"""Generate 4 publication-grade vector PDF + 300-DPI PNG figures for Paper 13.

Reads verified Cycle-9/10 zero-evidence artifacts (k_fin_nuc = 0, evidence_weight = 0.0):
  - verification/nvg_frontier21_z120_optimal_synthesis_routes_results.json
  - verification/nvg_frontier25_beyond_z120_end_periodic_table_rprocess_results.json
  - verification/nvg_frontier26_magnetar_qpos_crust_mountains_cw_results.json
and emits outputs into preprints/figures_paper13_z120_beyond_magnetar/.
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
OUT_DIR = ROOT / "preprints" / "figures_paper13_z120_beyond_magnetar"
F21_PATH = HERE / "nvg_frontier21_z120_optimal_synthesis_routes_results.json"
F25_PATH = HERE / "nvg_frontier25_beyond_z120_end_periodic_table_rprocess_results.json"
F26_PATH = HERE / "nvg_frontier26_magnetar_qpos_crust_mountains_cw_results.json"


def _configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.3,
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


def make_fig1(f21: dict[str, Any]) -> None:
    routes = f21["part_a_ten_route_comparison"]["routes"][:9]  # Top 9 hot-fusion routes
    short_labels = [r["label"].split(" (")[0] for r in routes]
    sig_fb = [r["peak_sigma_opt_fb"] for r in routes]
    ev_day = [r["realistic_events_per_day"] for r in routes]

    scans = f21["part_b_oriented_249Cf_belly_vs_tip"]["prolate_alpha_elongation_scans"]
    scan_a2 = next(s for s in scans if abs(s["alpha_elongation_fm_inv"] - 2.0) < 1e-6)
    scan_a6 = next(s for s in scans if abs(s["alpha_elongation_fm_inv"] - 6.0) < 1e-6)
    e_s = [r["E_star_MeV"] for r in scan_a2["excitation_orientation_curve"]]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), constrained_layout=True)

    ax = axes[0]
    ypos = np.arange(len(routes))
    ax.barh(ypos - 0.18, sig_fb, height=0.34, color="#56B4E9", edgecolor="#222222", lw=0.6, label=r"Peak $\sigma_{\rm ER}\ [\mathrm{fb}]$")
    ax.set_xscale("log")
    ax.set_xlim(1.0e-5, 5.0e5)
    ax.set_yticks(ypos)
    ax.set_yticklabels(short_labels, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel(r"Cross section $\sigma_{\rm ER}\ [\mathrm{fb}]$ (blue) / Yield $[\mathrm{day}^{-1}]$ (orange)")
    ax2 = ax.twiny()
    ax2.barh(ypos + 0.18, ev_day, height=0.34, color="#E69F00", edgecolor="#222222", lw=0.6, label=r"Realistic yield $[\mathrm{events/day}]$")
    ax2.set_xscale("log")
    ax2.set_xlim(1.0e-9, 5.0)
    ax2.set_xlabel(r"Realistic rate $[\mathrm{events/day}]$", color="#B26A00")
    ax.set_title(r"(a) $Z=120$ Synthesis: Nuclear Peak vs. Real-World Yield")
    ax.grid(True, axis="x", which="both")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=6.9, framealpha=0.94)

    ax = axes[1]
    ax.semilogy(e_s, [r["sigma_tip_aligned_fb"] for r in scan_a2["excitation_orientation_curve"]], "o-", lw=2.1, ms=5, color="#0072B2",
                label=r"Tip ($\theta=0^\circ$), $\alpha_{\rm el}=2\,\mathrm{fm}^{-1}$")
    ax.semilogy(e_s, [r["sigma_belly_aligned_fb"] for r in scan_a2["excitation_orientation_curve"]], "o--", lw=1.7, ms=4.5, color="#56B4E9",
                label=r"Belly ($\theta=90^\circ$), $\alpha_{\rm el}=2\,\mathrm{fm}^{-1}$")
    ax.semilogy(e_s, [r["sigma_tip_aligned_fb"] for r in scan_a6["excitation_orientation_curve"]], "s-", lw=1.7, ms=4.5, color="#009E73",
                label=r"Tip ($\theta=0^\circ$), $\alpha_{\rm el}=6\,\mathrm{fm}^{-1}$")
    ax.semilogy(e_s, [r["sigma_belly_aligned_fb"] for r in scan_a6["excitation_orientation_curve"]], "s--", lw=2.2, ms=5, color="#D55E00",
                label=r"Belly ($\theta=90^\circ$), $\alpha_{\rm el}=6\,\mathrm{fm}^{-1}$")
    ax.set_xlabel(r"Compound-nucleus excitation energy $E^*\ [\mathrm{MeV}]$")
    ax.set_ylabel(r"$^{50}\mathrm{Ti}+{}^{249}\mathrm{Cf}$ peak channel $\sigma_{\rm ER}\ [\mathrm{fb}]$")
    ax.set_ylim(0.5, 450.0)
    ax.set_title(r"(b) Oriented $^{249}\mathrm{Cf}$ Tip-vs-Belly Regime Crossover")
    ax.grid(True, which="both")
    ax.legend(loc="lower right", fontsize=6.9, framealpha=0.94)

    _save_fig(fig, "fig1_z120_ten_routes_and_oriented_249cf")


def make_fig2(f25: dict[str, Any]) -> None:
    rx = f25["synthesis_coulomb_cliff_Z120_to_Z124"]
    ldm = f25["ldm_negative_controls"]
    rp = f25["bns_rprocess_n184_fission_cycling"]["N184_scan"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)

    ax = axes[0]
    r_labels = [
        r"$^{50}\mathrm{Ti}+{}^{249}\mathrm{Cf}$" + "\n($Z=120$)",
        r"$^{54}\mathrm{Cr}+{}^{252}\mathrm{Cf}$" + "\n($Z=122$)",
        r"$^{54}\mathrm{Cr}+{}^{249}\mathrm{Cf}$" + "\n($Z=122$)",
        r"$^{58}\mathrm{Fe}+{}^{252}\mathrm{Cf}$" + "\n($Z=124$)",
        r"$^{58}\mathrm{Fe}+{}^{249}\mathrm{Cf}$" + "\n($Z=124$)",
    ]
    sel = [rx[0], rx[2], rx[1], rx[4], rx[3]]
    vals_fb = [r["peak_sigma_opt_fb"] for r in sel]
    cols = ["#009E73", "#0072B2", "#56B4E9", "#E69F00", "#D55E00"]
    xpos = np.arange(len(sel))
    bars = ax.bar(xpos, vals_fb, color=cols, edgecolor="#222222", lw=0.7, alpha=0.88)
    ax.scatter([2, 4], [ldm["Z122_54Cr_249Cf_LDM_peak_fb"], ldm["Z124_58Fe_249Cf_LDM_peak_fb"]],
               marker="X", s=70, color="#111111", zorder=6, label="No-shell LDM control")
    ax.set_yscale("log")
    ax.set_ylim(1.0e-8, 1.0e3)
    ax.set_xticks(xpos)
    ax.set_xticklabels(r_labels, fontsize=7.6)
    for b, fv in zip(bars, vals_fb):
        txt = f"{fv:.1f} fb" if fv >= 1.0 else (f"{fv*1000:.1f} ab" if fv >= 1e-3 else f"{fv*1000:.2e} ab")
        ax.text(b.get_x() + b.get_width() / 2.0, fv * 1.8, txt, ha="center", fontsize=6.8)
    ax.set_ylabel(r"Peak evaporation-residue cross section $\sigma_{\rm ER}\ [\mathrm{fb}]$")
    ax.set_title(r"(a) Superheavy Coulomb Cliff ($Z=120 \to 122 \to 124$)")
    ax.grid(True, axis="y", which="both")
    ax.legend(loc="upper right", fontsize=7.2, framealpha=0.94)

    ax = axes[1]
    zs = [r["Z"] for r in rp]
    bfs = [r["B_f_MeV"] for r in rp]
    sns = [r["S_n_MeV"] for r in rp]
    ax.plot(zs, bfs, "o-", lw=2.3, ms=5.5, color="#0072B2", label=r"NVG-Bridge8 fission barrier $B_f(Z, 184)$")
    ax.plot(zs, sns, "s--", lw=2.0, ms=5, color="#D55E00", label=r"Neutron separation energy $S_n(Z, 184)$")
    ax.axvline(116, color="#CC79A7", ls=":", lw=1.6, label=r"Fission-cycling wall $Z_{\rm wall} = 116$ ($B_f < S_n$)")
    ax.axvline(120, color="#009E73", ls="-.", lw=1.3, label=r"Laboratory target $Z=120$ (unreachable)")
    ax.fill_between([116, 121], 0.0, 44.0, color="#D55E00", alpha=0.08)
    ax.set_xlim(90, 121)
    ax.set_ylim(0.0, 44.0)
    ax.set_xlabel(r"Proton number $Z$ along $N = 184$ waiting shell")
    ax.set_ylabel(r"Energy scale $[\mathrm{MeV}]$")
    ax.set_title(r"(b) BNS-Merger $r$-Process Fission Cutoff Along $N=184$")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=6.9, framealpha=0.94)

    _save_fig(fig, "fig2_beyond_z120_coulomb_cliff_and_rprocess")


def make_fig3(f26: dict[str, Any]) -> None:
    win = f26["winner_elastic_crust_1_4_Msun"]
    nrm = win["observables_sigma0p1_normal"]
    pas = win["observables_sigma0p1_pasta_halved"]
    sf = win["observables_sigma0p1_superfluid_decoupled"]
    surv = f26["bridge8_8_survivors_scan"]

    ells = [2, 3, 4, 5, 6, 8, 10]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)

    ax = axes[0]
    y_nrm = [nrm["nu_n0_l"][str(l)] for l in ells]
    y_pas = [pas["nu_n0_l"][str(l)] for l in ells]
    y_sf = [sf["nu_n0_l"][str(l)] for l in ells]
    ax.fill_between(ells, y_pas, y_sf, color="#56B4E9", alpha=0.22, label="Pasta / superfluid entrainment bracket")
    ax.plot(ells, y_nrm, "o-", lw=2.3, ms=5.5, color="#0072B2", label=rf"NVG winner ($L=60$ MeV, $\nu_{{0,2}}={nrm['nu_n0_l']['2']:.1f}$ Hz)")
    for obs_f, col, ls in [(26.0, "#D55E00", "--"), (30.0, "#D55E00", ":"), (92.5, "#009E73", "--"), (150.0, "#CC79A7", "--")]:
        ax.axhline(obs_f, color=col, ls=ls, lw=1.1, alpha=0.8)
    ax.text(6.6, 20.5, "SGR 1806-20: 18, 26, 30 Hz", fontsize=7.2, color="#B24700")
    ax.text(6.6, 95.5, "SGR 1806-20: 92.5 Hz", fontsize=7.2, color="#006644")
    ax.text(2.2, 152.5, "SGR 1806-20: 150 Hz", fontsize=7.2, color="#883366")
    ax.set_xlabel(r"Angular harmonic degree $\ell$ ($n=0$ crustal torsional mode)")
    ax.set_ylabel(r"GR redshifted frequency $\nu_{0,\ell}\ [\mathrm{Hz}]$")
    ax.set_ylim(0.0, 175.0)
    ax.set_title(r"(a) Magnetar Fundamental Torsional QPOs vs. SGR 1806-20")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.0, framealpha=0.94)

    ax = axes[1]
    l_vals = [s["L_MeV"] for s in surv]
    meff = [s["M_eff_over_M_N"] for s in surv]
    nu02 = [s["nu_0_2_Hz"] for s in surv]
    nu12 = [s["nu_1_2_Hz"] for s in surv]
    xpos = np.arange(len(surv))
    ax.bar(xpos, nu02, width=0.55, color=["#D55E00" if s["is_winner"] else "#0072B2" for s in surv], alpha=0.86, label=r"$\nu_{0,2}$ (Hz)")
    ax.axhspan(18.0, 30.0, color="#E69F00", alpha=0.14, label="SGR 1806-20 / 1900+14 fundamental band")
    ax.set_xticks(xpos)
    ax.set_xticklabels([f"L{int(lv)}\n{mv:.2f}" for lv, mv in zip(l_vals, meff)], fontsize=7.2)
    ax2 = ax.twinx()
    ax2.plot(xpos, nu12, "s--", color="#009E73", lw=1.6, ms=5, label=r"Radial overtone $\nu_{1,2}$ (Hz)")
    ax2.set_ylabel(r"Radial overtone $\nu_{1,2}\ [\mathrm{Hz}]$", color="#007255")
    ax2.set_ylim(300.0, 700.0)
    ax.set_ylim(0.0, 40.0)
    ax.set_xlabel(r"Bridge-8 survivor ($L\ [\mathrm{MeV}]$, $M_{\rm eff}/M_N$)")
    ax.set_ylabel(r"Fundamental $\nu_{0,2}\ [\mathrm{Hz}]$")
    ax.set_title(r"(b) All 8 Bridge-8 Survivors ($L = 50\text{–}60$ MeV)")
    ax.grid(True, axis="y")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.7, framealpha=0.94)

    _save_fig(fig, "fig3_magnetar_torsional_qpos")


def make_fig4(f26: dict[str, Any]) -> None:
    cw = f26["pulsar_continuous_gw_audit"]
    win = f26["winner_elastic_crust_1_4_Msun"]["observables_sigma0p1_normal"]
    p_names = ["Crab\n59.2 Hz", "Vela\n22.4 Hz", "J0711-6830\n364.2 Hz", "J0437-4715\n347.4 Hz"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)

    ax = axes[0]
    xpos = np.arange(len(cw))
    lvk_eps = [r["LVK_implied_ellipticity_UL"] for r in cw]
    ax.bar(xpos, lvk_eps, width=0.48, color="#56B4E9", edgecolor="#222222", lw=0.7, alpha=0.85, label="LVK O3/O4 implied UL (at NVG $I_{zz}$)")
    ax.axhline(win["epsilon_max_UCB"], color="#D55E00", ls="-", lw=2.0, label=rf"NVG crust max UCB ($\sigma=0.1$): ${win['epsilon_max_UCB']:.2e}$")
    ax.axhline(win["epsilon_max_Gittins_soft"], color="#009E73", ls="--", lw=1.8, label=rf"Gittins-soft ceiling: ${win['epsilon_max_Gittins_soft']:.2e}$")
    ax.set_yscale("log")
    ax.set_ylim(1.0e-10, 5.0e-4)
    ax.set_xticks(xpos)
    ax.set_xticklabels(p_names, fontsize=7.6)
    ax.set_ylabel(r"Quadrupole ellipticity $\epsilon$")
    ax.set_title(r"(a) Elastic Mountain Ceiling vs. LVK O3/O4 Limits")
    ax.grid(True, axis="y", which="both")
    ax.legend(loc="upper right", fontsize=6.8, framealpha=0.94)

    ax = axes[1]
    h_ucb = [r["h0_NVG_max_UCB"] for r in cw]
    h_soft = [r["h0_NVG_Gittins_soft"] for r in cw]
    h_ul = [r["h0_LVK_UL"] for r in cw]
    ax.semilogy(xpos, h_ul, "ko--", lw=1.6, ms=6, label=r"LVK O3/O4 $h_0$ upper limit")
    ax.semilogy(xpos, h_ucb, "^-", lw=2.0, ms=6.5, color="#D55E00", label=r"NVG max UCB strain $h_0$ ($\sigma=0.1$)")
    ax.semilogy(xpos, h_soft, "s-", lw=1.9, ms=5.5, color="#0072B2", label=r"NVG Gittins-soft strain $h_0$")
    ax.axhline(1.0e-27, color="#009E73", ls=":", lw=1.6, label=r"Einstein Telescope 1-yr CW floor ($10^{-27}$)")
    ax.set_xticks(xpos)
    ax.set_xticklabels(p_names, fontsize=7.6)
    ax.set_ylim(5.0e-29, 1.0e-22)
    ax.set_ylabel(r"Continuous-GW strain $h_0$")
    ax.set_title(r"(b) Continuous-GW Reach (Fluid Control $h_0 \equiv 0$)")
    ax.grid(True, axis="y", which="both")
    ax.legend(loc="upper left", fontsize=6.8, framealpha=0.94)

    _save_fig(fig, "fig4_crust_mountains_and_cw_gw")


def main() -> int:
    _configure_style()
    f21 = json.loads(F21_PATH.read_text(encoding="utf-8"))
    f25 = json.loads(F25_PATH.read_text(encoding="utf-8"))
    f26 = json.loads(F26_PATH.read_text(encoding="utf-8"))
    make_fig1(f21)
    make_fig2(f25)
    make_fig3(f26)
    make_fig4(f26)
    print("Generated Paper 13 figures in", OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
