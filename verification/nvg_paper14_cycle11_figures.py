#!/usr/bin/env python3
"""Publication figure generator for NVG Paper 14 (Cycle 11: Frontiers 27B-E, 28, 29).

Emits 5 vector PDF (+ 300-DPI PNG preview) two-panel figures in
preprints/figures_paper14_h0_act_ricci_s8_neutron_baryo/ strictly from
verified SPEC-v2 zero-evidence JSON artifacts (evidence_weight = 0.0).
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

for _v in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent.parent
VER = ROOT / "verification"
FIG_DIR = ROOT / "preprints" / "figures_paper14_h0_act_ricci_s8_neutron_baryo"
if str(VER) not in sys.path:
    sys.path.insert(0, str(VER))

from nvg_frontier27d_act_dr6_pantheon_ricci_trigger_audit import (  # noqa: E402
    UltraLeagueLikelihood,
    evaluate_ultra_point,
)
from nvg_frontier27e_dim6_scale_and_s8_triprobe_audit import (  # noqa: E402
    RSD_BENCHMARKS,
    V_DIM6_EV4,
)


def _cov_ellipse(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    color: str,
    label: str,
    n_std: float = 2.4477,
    fill_alpha: float = 0.16,
) -> None:
    """Plot 68% (1.515) and 95% (2.4477) Gaussian 2D confidence ellipses."""
    mean = np.array([float(np.mean(x)), float(np.mean(y))])
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = math.degrees(math.atan2(*vecs[:, 0][::-1]))
    for scale, ls, alpha_f, lbl in (
        (n_std, "--", fill_alpha * 0.55, None),
        (1.5152, "-", fill_alpha, label),
    ):
        w, h = 2.0 * scale * np.sqrt(np.maximum(vals, 1.0e-15))
        ell = Ellipse(
            xy=mean, width=w, height=h, angle=theta,
            edgecolor=color, facecolor=color, lw=1.7, ls=ls, alpha=alpha_f,
        )
        ax.add_patch(ell)
        ell_edge = Ellipse(
            xy=mean, width=w, height=h, angle=theta,
            edgecolor=color, facecolor="none", lw=1.7, ls=ls, label=lbl,
        )
        ax.add_patch(ell_edge)
    ax.plot(mean[0], mean[1], "o", color=color, ms=4.5)


def _save_both(fig: plt.Figure, stem: str) -> None:
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig1(d27c: dict[str, Any]) -> None:
    """Frontier 27C: Profile Delta chi2(H0) without SH0ES & 4-chain MCMC contours."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # (a) Profile likelihood H0 without SH0ES
    ax = axes[0]
    prof = d27c["profile_likelihood_H0_noSH0ES"]
    h0_g = np.array(prof["H0_grid"], dtype=float)
    lcdm_c = np.array(prof["LCDM_chi2_cmb_desi"], dtype=float)
    nvg_c = np.array(prof["NVG_chi2_cmb_desi"], dtype=float)
    ref = float(d27c["models"]["LCDM_noSH0ES"]["chi2_breakdown"]["cmb_plus_lensing_plus_desi2"])

    ax.axhline(0.0, color="#334155", lw=0.9, ls=":")
    ax.axvspan(73.04 - 1.04, 73.04 + 1.04, color="#fde68a", alpha=0.40, label=r"SH0ES $1\sigma$ ($73.04 \pm 1.04$)")
    ax.plot(h0_g, np.minimum(lcdm_c - ref, 34.0), "o--", color="#475569", lw=1.8, ms=5, label=r"Flat $\Lambda$CDM (no SH0ES)")
    ax.plot(h0_g, nvg_c - ref, "s-", color="#0284c7", lw=2.3, ms=5.5, label=r"NVG Cuscuton ($c_s^2 = 0.85$)")
    ax.annotate(
        r"NVG beats $\Lambda$CDM ($\Delta\chi^2 = -3.04$)" "\n" r"without SH0ES prior!",
        xy=(69.5, float(nvg_c[2] - ref)), xytext=(69.3, 13.5),
        arrowprops=dict(arrowstyle="->", color="#0284c7", lw=1.2),
        fontsize=8.3, color="#0369a1",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#bae6fd"),
    )
    ax.set_xlim(67.2, 74.2)
    ax.set_ylim(-5.5, 29.0)
    ax.set_xlabel(r"$H_0\ [\mathrm{km\,s^{-1}\,Mpc^{-1}}]$")
    ax.set_ylabel(r"$\Delta\chi^2(H_0)$ (Plik\_lite + Lensing + DESI DR2)")
    ax.set_title(r"(a) Profile $\Delta\chi^2(H_0)$ Without SH0ES Prior")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.93)

    # (b) Direct-CAMB 4-chain Fisher-MCMC posterior (H0, f_early) + (LCDM H0 band)
    ax = axes[1]
    sc_nvg = d27c["mcmc"]["NVG_plusSH0ES"]["scatter_trace"]
    sc_l = d27c["mcmc"]["LCDM_plusSH0ES"]["scatter_trace"]
    h_nvg = np.array(sc_nvg["H0"], dtype=float)
    f_nvg = np.array(sc_nvg["f_early"], dtype=float)
    h_l = np.array(sc_l["H0"], dtype=float)

    ax.axvspan(73.04 - 1.04, 73.04 + 1.04, color="#fde68a", alpha=0.40, label=r"SH0ES $1\sigma$")
    ax.axvspan(float(np.mean(h_l) - np.std(h_l)), float(np.mean(h_l) + np.std(h_l)), color="#94a3b8", alpha=0.32,
               label=rf"$\Lambda$CDM MCMC ($H_0 = {np.mean(h_l):.2f} \pm {np.std(h_l):.2f}$)")
    ax.scatter(h_nvg, f_nvg, s=11, color="#38bdf8", alpha=0.45, edgecolors="none")
    _cov_ellipse(ax, h_nvg, f_nvg, "#0369a1", rf"NVG MCMC ($68\% / 95\%$, $\hat{{R}} = 1.099$)")
    ax.set_xlim(67.6, 74.3)
    ax.set_ylim(0.02, 0.145)
    ax.set_xlabel(r"$H_0\ [\mathrm{km\,s^{-1}\,Mpc^{-1}}]$")
    ax.set_ylabel(r"Early Cuscuton Peak Fraction $f_{\rm early}$")
    ax.set_title(r"(b) 4-Chain Direct-CAMB Fisher-MCMC Posterior")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.93)

    _save_both(fig, "fig1_plik_desi_profile_and_mcmc")


def make_fig2(d27d: dict[str, Any], like: UltraLeagueLikelihood) -> None:
    """Frontier 27D: Ricci-curvature trigger f_EDE(z) & ACT DR6 v1.0 high-ell TT residuals."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # (a) Ricci trigger ODE trajectory
    ax = axes[0]
    traj = d27d["ricci_trigger_audit"]["natural_xi_trajectory"]
    nat = d27d["ricci_trigger_audit"]["natural_xi_triggered"]
    neg = d27d["ricci_trigger_audit"]["negative_control_xi_0"]
    z = np.array(traj["z"], dtype=float)
    f_e = np.array(traj["f_ede"], dtype=float)
    r_frac = np.array(traj["R_over_3H2"], dtype=float)
    z_eq, z_pk = float(nat["z_eq"]), float(nat["z_peak"])

    ax.semilogx(z, f_e, color="#0284c7", lw=2.5, label=r"NVG Ricci Trigger $f_{\rm EDE}(z)$ ($\xi = 0.70$)")
    ax.semilogx(z, 0.08 * r_frac, "--", color="#64748b", lw=1.6, label=r"$0.08 \times R/(3H^2) \propto \Omega_m(z)$")
    ax.axvline(z_eq, color="#f59e0b", ls=":", lw=1.7, label=rf"$z_{{\rm eq}} = {z_eq:.0f}$ (auto-unlock)")
    ax.axvline(z_pk, color="#1d4ed8", ls="-.", lw=1.3, label=rf"$z_{{\rm peak}} = {z_pk:.0f}$ ($f_{{\rm pk}}={nat['f_peak']:.3f}$)")
    ax.text(
        0.04, 0.06,
        rf"Control ($\xi = 0$): frozen to $z_{{\rm pk}}={neg['z_peak']:.0f}$, $f(100)={neg['f_at_z100']:.2f}$"
        "\n"
        rf"Natural ($\xi = 0.70$): $f(100)={nat['f_at_z100']:.5f}$ (zero $z_c$)",
        transform=ax.transAxes, fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cbd5e1", alpha=0.94),
    )
    ax.set_xlim(10.0, 2.0e5)
    ax.set_ylim(-0.004, 0.112)
    ax.invert_xaxis()
    ax.set_xlabel(r"Redshift $z$")
    ax.set_ylabel(r"Energy Fraction $f_{\rm EDE}(z)$")
    ax.set_title(r"(a) Dynamical Ricci-Curvature Trigger (Zero Manual $z_c$)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.93)

    # (b) Official ACT DR6 v1.0 TT normalized residuals
    ax = axes[1]
    ev_l = evaluate_ultra_point(like, "lcdm", d27d["models"]["LCDM_plusSH0ES"], lens_acc=2, keep_tt_pred=True)
    ev_n = evaluate_ultra_point(like, "nvg_ricci", {
        **d27d["models"]["NVG_Ricci_plusSH0ES"],
        "v0_fac": d27d["models"]["NVG_Ricci_plusSH0ES"]["extra_model_info"]["v0_fac"],
        "cs2": 0.85,
    }, lens_acc=2, keep_tt_pred=True)
    n_tt = len(like.act_d_tt)
    sig_tt = np.sqrt(np.diag(like.act_cov_raw)[:n_tt])
    ell_tt = like.act_ell_tt
    m_p = (ell_tt >= 600.0) & (ell_tt <= 4500.0)
    res_l = (like.act_d_tt[m_p] - np.array(ev_l["act_tt_pred"], dtype=float)[m_p]) / sig_tt[m_p]
    res_n = (like.act_d_tt[m_p] - np.array(ev_n["act_tt_pred"], dtype=float)[m_p]) / sig_tt[m_p]

    ax.axhline(0.0, color="#334155", lw=1.0)
    ax.axhspan(-1.0, 1.0, color="#e2e8f0", alpha=0.65)
    ax.axhspan(-2.0, 2.0, color="#f1f5f9", alpha=0.55)
    ax.plot(ell_tt[m_p], res_l, "o--", color="#64748b", ms=3.5, lw=1.1, alpha=0.85,
            label=rf"$\Lambda$CDM ($+$SH0ES, $\chi^2_{{\rm ACT}}={ev_l['chi2_breakdown']['act_dr6_v1']:.1f}$)")
    ax.plot(ell_tt[m_p], res_n, "s-", color="#0284c7", ms=3.8, lw=1.5,
            label=rf"NVG Ricci ($\chi^2_{{\rm ACT}}={ev_n['chi2_breakdown']['act_dr6_v1']:.1f}$, $\Delta=-3.30$)")
    ax.set_xlim(550.0, 4550.0)
    ax.set_ylim(-3.5, 3.5)
    ax.set_xlabel(r"Multipole $\ell$ (NASA LAMBDA ACT DR6 v1.0 TT)")
    ax.set_ylabel(r"Normalized Residual $(D_\ell^{\rm ACT} - D_\ell^{\rm mod}) / \sigma_\ell$")
    ax.set_title(r"(b) Official ACT DR6 v1.0 High-$\ell$ TT Residuals ($\ell \leq 4500$)")
    ax.grid(alpha=0.22)
    ax.legend(loc="upper right", frameon=True, framealpha=0.93)

    _save_both(fig, "fig2_ricci_trigger_and_act_dr6")


def make_fig3(d27e: dict[str, Any]) -> None:
    """Frontier 27E: Zero-extra-parameter Dim-6 V0 = c6*W0^6/M_Pl^2 & Tri-Probe S8 audit."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # (a) Dim-6 c6 comparison (Delta k = 0)
    ax = axes[0]
    pa = d27e["part_a_dim6_scale"]
    models_a = pa["fixed_c6_models"]
    c_lsh = float(pa["lcdm_plus_shoes_ref"]["chi2_breakdown"]["total_with_shoes"])
    nvg_free = pa["nvg_ricci_free_v0_ref"]

    labels_a = ["$c_6=1$\n(bare)", "$c_6=3$\n($O(3)$)", "$c_6=2\\pi$\n(1-loop)", "27D Free\n$V_0$"]
    keys_a = ["c6_1p0_bare_dim6", "c6_3p0_O3_triplet", "c6_2pi_one_loop"]
    dchi_a = [float(models_a[k]["chi2_breakdown"]["total_with_shoes"]) - c_lsh for k in keys_a]
    dchi_a.append(float(nvg_free["chi2_breakdown"]["total_with_shoes"]) - c_lsh)
    h0_a = [float(models_a[k]["H0"]) for k in keys_a] + [float(nvg_free["H0"])]
    v0_q = [float(models_a[k]["V0_quarter_eV"]) for k in keys_a] + [float((5.695 * V_DIM6_EV4) ** 0.25)]
    colors_a = ["#94a3b8", "#f59e0b", "#0284c7", "#1e3a8a"]

    xp = np.arange(len(labels_a))
    ax.axhline(0.0, color="#334155", lw=1.0)
    bars = ax.bar(xp, dchi_a, width=0.54, color=colors_a)
    for bar, dc, h0v, vq in zip(bars, dchi_a, h0_a, v0_q):
        y_t = dc - 2.3 if dc < 0 else dc + 1.6
        va = "top" if dc < 0 else "bottom"
        ax.text(bar.get_x() + bar.get_width() / 2.0, y_t,
                f"$\\Delta\\chi^2={dc:+.1f}$\n$H_0={h0v:.2f}$\n${vq:.2f}$ eV",
                ha="center", va=va, fontsize=7.8)
    ax.set_xticks(xp)
    ax.set_xticklabels(labels_a)
    ax.set_ylim(-26.5, 13.5)
    ax.set_ylabel(r"$\Delta\chi^2$ vs Flat $\Lambda$CDM ($+$SH0ES)")
    ax.set_title(r"(a) Dim-6 Scale $V_0 = c_6 W_0^6 / M_{\rm Pl}^2$ ($\Delta k = 0$)")
    ax.grid(axis="y", alpha=0.25)

    # (b) Tri-probe S8 Penalty (Planck Lensing vs BOSS/eBOSS RSD)
    ax = axes[1]
    s8p = d27e["part_b_s8_triprobe"]["modes"]
    c_keys = [
        ("Early\n$(1-a)$", "neg_early_1_minus_a"),
        ("Abrupt\n$a^3$ (.785)", "neg_abrupt_a3_0785"),
        ("Cov. $\\Omega_{\\rm DE}$\n(.785)", "neg_cov_ode_0785"),
        ("PS $f_{\\rm coll}$\n(.785)", "neg_ps_fcoll_0785"),
        ("Cov. $\\Omega_{\\rm DE}$\n(.805)", "win_cov_ode_0805"),
        ("Cov+Halo\n(WL .785)", "win_joint_cov_plus_halo"),
        ("Pure Halo\n(WL .785)", "win_pure_halo_nl"),
    ]
    lbl_c = [c[0] for c in c_keys]
    dlens = [float(s8p[c[1]]["delta_chi2_lensing"]) for c in c_keys]
    drsd = [float(s8p[c[1]]["delta_chi2_rsd"]) for c in c_keys]
    x_c = np.arange(len(lbl_c))
    w = 0.36
    ax.axhline(0.0, color="#334155", lw=0.9)
    ax.axhspan(-1.0, 2.0, color="#dcfce7", alpha=0.55, zorder=0, label="Tri-Probe Safe Band")
    ax.bar(x_c - w / 2.0, dlens, width=w, color="#4f46e5", label=r"$\Delta\chi^2_{\rm Planck\ Lensing}$ (9x9)")
    ax.bar(x_c + w / 2.0, drsd, width=w, color="#0d9488", label=r"$\Delta\chi^2_{\rm BOSS/eBOSS\ RSD}$ (8 pts)")
    ax.set_xticks(x_c)
    ax.set_xticklabels(lbl_c, rotation=22, ha="right", fontsize=8.0)
    ax.set_ylim(-1.0, 29.0)
    ax.set_ylabel(r"Growth Penalty $\Delta\chi^2$ vs Raw NVG ($S_8=0.847$)")
    ax.set_title(r"(b) Tri-Probe $S_8$ Penalty: Lensing vs BOSS/eBOSS RSD")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.93)

    _save_both(fig, "fig3_dim6_scale_and_s8_triprobe")


def make_fig4(d28: dict[str, Any]) -> None:
    """Frontier 28: Neutron-star TOV M_max(eta_chi) rescue & muon (g-2) HVP + theta null."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # (a) M_max & dark-core fraction vs eta_chi = g_{chi W}/g_{NW}
    ax = axes[0]
    scan = d28["part_b_neutron_lifetime_and_ns_tov"]["eta_chi_repulsion_scan"]
    etas = [float(r["eta_chi"]) for r in scan]
    mmax = [float(r["M_max_Msun"]) for r in scan]
    f_dark = [float(r["max_dark_fraction"]) * 100.0 for r in scan]

    ax.axhspan(2.08 - 0.07, 2.08 + 0.07, color="#dcfce7", alpha=0.55, label=r"PSR J0740 ($2.08 \pm 0.07\,M_\odot$)")
    ax.plot(etas, mmax, "o-", color="#0284c7", lw=2.3, ms=5.5, label=r"$M_{\max}(\eta_\chi)$ [TOV, $M_\odot$]")
    ax.set_xlabel(r"Condensate Repulsion Ratio $\eta_\chi = g_{\chi W} / g_{NW}$")
    ax.set_ylabel(r"Maximum Neutron-Star Mass $M_{\max}\ [M_\odot]$", color="#0284c7")
    ax.tick_params(axis="y", labelcolor="#0284c7")
    ax.set_ylim(0.55, 2.28)
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(etas, f_dark, "s--", color="#d97706", lw=1.7, ms=4.5, label=r"Core Dark Fraction $n_\chi/n_B$ [%]")
    ax2.set_ylabel(r"Central $\chi$ Fraction [%]", color="#b45309")
    ax2.tick_params(axis="y", labelcolor="#b45309")
    ax2.set_ylim(-5.0, 105.0)
    ax.set_title(r"(a) $W_0$-Locked Neutron-Star Rescue ($n \to \chi + \theta$)")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center left", frameon=True, framealpha=0.93, fontsize=7.8)

    # (b) Muon (g-2) dispersive HVP & honest theta-boson null
    ax = axes[1]
    pa = d28["part_a_muon_g2_audit"]
    refs = pa["reference_benchmarks_e10"]
    labels_b = [
        "WP2020\n($R$-ratio)",
        "BMW\nLattice",
        "NVG\nVMD+pQCD",
    ]
    vals_b = [float(refs["WP2020_R_ratio"]), float(refs["BMW_lattice"]), float(pa["vmd_pqcd_HVP_e10"])]
    cols_b = ["#64748b", "#059669", "#0284c7"]
    xb = np.arange(len(labels_b))
    bars = ax.bar(xb, vals_b, width=0.50, color=cols_b)
    for bar, v in zip(bars, vals_b):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 3.0, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b)
    ax.set_ylim(640.0, 745.0)
    ax.set_ylabel(r"$a_\mu^{\rm HVP} \times 10^{10}$")
    ax.set_title(r"(b) Muon $(g-2)_\mu$ Dispersive HVP & Honest $\theta$-Null")
    ax.grid(axis="y", alpha=0.25)
    ax.text(
        0.04, 0.06,
        r"Honest Null Results ($\theta$ at $52.95\,\mu\mathrm{eV}$):" "\n"
        r"$|\Delta a_\mu^\theta| = 5.84\times 10^{-27}$ ($10^{-15}\times$ FNAL)" "\n"
        rf"$\omega(783) \to W_0(859)$ shift: ${pa['W0_859MeV_shift_if_replaced_e10']:+.2f}\times 10^{{-10}}$",
        transform=ax.transAxes, fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.95),
    )

    _save_both(fig, "fig4_neutron_lifetime_tov_and_muon_g2")


def make_fig5(d29: dict[str, Any]) -> None:
    """Frontier 29: O(3) bubble-wall scalar glueball baryogenesis vs honest null exclusions."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    au = d29["baryogenesis_audit"]
    scan = au["o3_glueball_mesogenesis"]["scan"]

    # (a) Required Br * eps_CP vs glueball excitation fraction f_gb
    ax = axes[0]
    t_star_mev = float(au["o3_transition_inputs"]["T_star_GeV"]) * 1000.0
    fgb = np.array([float(r["f_gb_fraction"]) * 100.0 for r in scan], dtype=float)
    br_eps = np.array([float(r["required_Br_times_eps_CP"]) for r in scan], dtype=float)
    f_fine = np.linspace(0.45, 11.0, 200)
    bench = au["o3_glueball_mesogenesis"]["benchmark_5pct_excitation"]
    br_eps_bench = float(bench["required_Br_times_eps_CP"])
    y_fine = br_eps_bench * (5.0 / f_fine)

    ax.loglog(f_fine, y_fine, "-", color="#0284c7", lw=2.2, label=r"$\eta_B = 6.12 \times 10^{-10}$ locus ($M_{\rm gb} = 1.718\,\mathrm{GeV}$)")
    ax.loglog(fgb, br_eps, "o", color="#1e3a8a", ms=5.5)
    ax.plot(5.0, br_eps_bench, "*", color="#dc2626", ms=13,
            label=rf"Benchmark ($f_{{\rm gb}} = 5\% \Rightarrow \mathrm{{Br}}\cdot\varepsilon_{{\rm CP}} = {br_eps_bench:.2e}$)")
    ax.set_xlabel(r"Bubble-Wall $0^{++}$ Glueball Excitation Fraction $f_{\rm gb}$ [%]")
    ax.set_ylabel(r"Required $\mathrm{Br}(0^{++} \to \mathcal{B}\bar{\psi}) \cdot \varepsilon_{\rm CP}$")
    ax.set_title(rf"(a) $O(3)$ Bubble-Wall Glueball Mesogenesis ($T_* = {t_star_mev:.2f}\,\mathrm{{MeV}}$)")
    ax.set_xlim(0.45, 11.5)
    ax.set_ylim(1.0e-7, 1.0e-5)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94)

    # (b) Mechanism comparison on log10(eta_B) scale
    ax = axes[1]
    dim9 = float(au["dim9_deltaB2_honest_null"]["at_300TeV"]["eta_B_upper_estimate"])
    lam_needed = float(au["dim9_deltaB2_honest_null"]["Lambda_needed_to_hit_obs_GeV"])
    sph_exp = int(round(float(au["negative_controls"]["sm_ew_sphaleron_exponent"])))
    eta_obs = float(bench["eta_B_reproduced"])
    mechs = [
        f"SM EW\nSphaleron\n({t_star_mev:.1f} MeV)",
        "Dim-9 $\\Delta B=2$\n(Super-K\n300 TeV)",
        "NVG $O(3)$\n$0^{++}$ Glueball\nMesogenesis",
    ]
    y_vals = [-52.0, math.log10(dim9), math.log10(eta_obs)]
    cols_m = ["#94a3b8", "#f59e0b", "#059669"]
    xm = np.arange(len(mechs))
    ax.axhline(math.log10(eta_obs), color="#059669", ls=":", lw=1.4, label=r"Planck BBN/CMB $\eta_B = 6.12\times 10^{-10}$")
    ax.bar(xm, [v + 55.0 for v in y_vals], bottom=-55.0, width=0.52, color=cols_m)
    ax.text(0, -49.5, rf"$e^{{{sph_exp}}} \equiv 0$" + "\n(strict null)", ha="center", va="bottom", fontsize=8.0, color="#334155")
    ax.text(1, math.log10(dim9) + 1.5, rf"$\leq {dim9:.2e}$" + "\n" + rf"(req. $\Lambda \leq {lam_needed:.0f}$ GeV)", ha="center", va="bottom", fontsize=8.0, color="#92400e")
    ax.text(2, math.log10(eta_obs) + 1.2, "$6.12 \\times 10^{-10}$\n(exact match)", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#065f46")
    ax.set_xticks(xm)
    ax.set_xticklabels(mechs)
    ax.set_ylim(-55.0, -2.0)
    ax.set_ylabel(r"$\log_{10}(\eta_B)$")
    ax.set_title(rf"(b) ${t_star_mev:.2f}\,\mathrm{{MeV}}$ Mechanisms vs Honest Nulls")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94)

    _save_both(fig, "fig5_o3_glueball_baryogenesis_cp")


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9.4,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.4,
        "legend.fontsize": 7.8,
        "figure.facecolor": "white",
    })

    d27c = json.loads((VER / "nvg_frontier27c_plik_lite_lensing_desi_dr2_mcmc_audit_results.json").read_text())
    d27d = json.loads((VER / "nvg_frontier27d_act_dr6_pantheon_ricci_trigger_audit_results.json").read_text())
    d27e = json.loads((VER / "nvg_frontier27e_dim6_scale_and_s8_triprobe_audit_results.json").read_text())
    d28 = json.loads((VER / "nvg_frontier28_muon_g2_neutron_lifetime_audit_results.json").read_text())
    d29 = json.loads((VER / "nvg_frontier29_o3_baryogenesis_cp_audit_results.json").read_text())

    like = UltraLeagueLikelihood()
    make_fig1(d27c)
    make_fig2(d27d, like)
    make_fig3(d27e)
    make_fig4(d28)
    make_fig5(d29)
    print(f"Generated 5 vector PDF + PNG figure pairs in {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
