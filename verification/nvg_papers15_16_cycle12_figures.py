#!/usr/bin/env python3
"""Publication vector figure generator for the Cycle 12 preprints (Frontiers 30-33).

Emits 6 vector PDF + 300-DPI PNG figures directly from verified JSON outputs
(`nvg_frontier30..33_*_results.json`) and the Ricci-trigger trajectory ODE.
"""
from __future__ import annotations

import json
import math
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

from nvg_frontier27d_act_dr6_pantheon_ricci_trigger_audit import (  # noqa: E402
    F_SCALE_RICCI,
    XI_RICCI_FIXED,
    solve_ricci_trigger_ode,
)
from nvg_frontier31_chi_sidm_core_cusp_bullet_gce_audit import (  # noqa: E402
    PLANCK_PANN_LIMIT_CM3_S_GEV,
    THERMAL_RELIC_SIGMAV_CM3_S,
)

FIG15_DIR = ROOT / "preprints" / "figures_paper15_jwst_birefringence_c6"
FIG16_DIR = ROOT / "preprints" / "figures_paper16_dark_baryon_sidm_bbn"


def _load_json(name: str) -> dict[str, Any]:
    return json.loads((VER / name).read_text(encoding="utf-8"))


def _save_pair(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_paper15_figures(f27e: dict[str, Any], f30: dict[str, Any], f33: dict[str, Any]) -> None:
    """Generate 3 vector figures for the JWST / cosmic birefringence preprint."""
    plt.rcParams.update({"font.size": 10.0, "axes.labelsize": 10.5, "axes.titlesize": 11.0})

    # ---- Fig 1: High-z Halo Boost & Primordial PBH Seed SMBH Growth ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    z_arr = np.array([8.0, 10.0, 12.0, 14.0, 16.0])
    c_2pi = f30["boost_vs_lcdm"]["nvg_27e_c6_2pi"]
    c_27d = f30["boost_vs_lcdm"]["nvg_27d_free_v0"]
    styles = [
        ("1e10", r"$M_{\rm halo} > 10^{10}\,M_\odot$", "#1f77b4", "o"),
        ("1e10.5", r"$M_{\rm halo} > 10^{10.5}\,M_\odot$", "#2ca02c", "s"),
        ("1e11", r"$M_{\rm halo} > 10^{11}\,M_\odot$", "#d62728", "^"),
    ]
    for mkey, lbl, col, mk in styles:
        y2pi = [c_2pi[f"z{int(zv)}"][mkey]["boost_ratio"] for zv in z_arr]
        y27d = [c_27d[f"z{int(zv)}"][mkey]["boost_ratio"] for zv in z_arr]
        ax1.plot(z_arr, y2pi, marker=mk, lw=2.2, color=col, label=f"{lbl} ($c_6=2\\pi$)")
        ax1.plot(z_arr, y27d, lw=1.4, ls="--", color=col, alpha=0.72)

    ax1.axhline(1.0, color="gray", ls=":", lw=1.2, label=r"$\Lambda$CDM baseline ($=1.0$)")
    ax1.set_yscale("log")
    ax1.set_xlim(7.8, 16.2)
    ax1.set_ylim(0.9, 19.0)
    ax1.set_xlabel("Redshift $z$")
    ax1.set_ylabel(r"Cumulative Halo Boost  $n(>M,z)\,/\,n_{\Lambda{\rm CDM}}(>M,z)$")
    ax1.set_title(r"(a) High-$z$ Sheth–Tormen Boost ($\Delta k=0$)")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.4, frameon=True)
    ax1.text(
        0.97, 0.06,
        f"Dashed: free-$V_0$ model\n$z=14, 10^{{11}}M_\\odot$: {c_2pi['z14']['1e11']['boost_ratio']:.2f}$\\times$",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.90),
    )

    smbh = f30["smbh_seed_audit"]
    pz = np.array(smbh["plot_z"], dtype=float)
    ax2.plot(pz, smbh["plot_curves_O3_1p94Msun"]["fEdd_1.0"], lw=2.0, ls="--", color="#7f7f7f",
             label=r"$f_{\rm Edd}=1.0$ ($\varepsilon_r=0.10$, pure Edd.)")
    ax2.plot(pz, smbh["plot_curves_O3_1p94Msun"]["fEdd_1.5"], lw=2.2, color="#1f77b4",
             label=r"$f_{\rm Edd}=1.5$ (mild super-Edd.)")
    ax2.plot(pz, smbh["plot_curves_O3_1p94Msun"]["fEdd_2.0"], lw=2.2, color="#d62728",
             label=r"$f_{\rm Edd}=2.0$ (super-Edd.)")
    gn = smbh["targets"]["GN_z11"]
    uhz = smbh["targets"]["UHZ1"]
    ax2.scatter([gn["z_obs"]], [gn["M_BH_Msun"]], s=90, color="#ff7f0e", marker="*", zorder=6,
                label=r"GN-z11 ($z=10.6,\,1.6\times 10^6\,M_\odot$)")
    ax2.scatter([uhz["z_obs"]], [uhz["M_BH_Msun"]], s=75, color="#9467bd", marker="D", zorder=6,
                label=r"UHZ1 ($z=10.1,\,4.0\times 10^7\,M_\odot$)")
    ax2.axhline(1.94, color="#2ca02c", ls=":", lw=1.2, label=r"$O(3)$ PBH seed ($1.94\,M_\odot$ at $z=30$)")
    ax2.set_yscale("log")
    ax2.invert_xaxis()
    ax2.set_xlim(30.5, 7.8)
    ax2.set_ylim(1.0, 2.0e9)
    ax2.set_xlabel(r"Redshift $z$ (cosmic time $\rightarrow$)")
    ax2.set_ylabel(r"Black Hole Mass $M_{\rm BH}\ [M_\odot]$")
    ax2.set_title(r"(b) $O(3)$ PBH Seed Growth vs JWST SMBHs")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.1, frameon=True)
    fig.tight_layout()
    _save_pair(fig, FIG15_DIR, "fig1_jwst_highz_halo_boost")

    # ---- Fig 2: Ricci-Trigger Field Excursion & Birefringence Tomography ----
    pa_e = f27e["part_a_dim6_scale"]
    s27d = pa_e["nvg_ricci_free_v0_ref"]
    s2pi = pa_e["fixed_c6_models"]["c6_2pi_one_loop"]
    ode_27d = solve_ricci_trigger_ode(
        float(s27d["H0"]), float(s27d["ombh2"]), float(s27d["omch2"]),
        xi=XI_RICCI_FIXED, v0_fac=float(s27d["extra_model_info"]["v0_fac"]),
        return_trajectory=True, build_camb_table=False,
    )
    ode_2pi = solve_ricci_trigger_ode(
        float(s2pi["H0"]), float(s2pi["ombh2"]), float(s2pi["omch2"]),
        xi=XI_RICCI_FIXED, v0_fac=float(s2pi["extra_model_info"]["v0_fac"]),
        return_trajectory=True, build_camb_table=False,
    )
    ode_xi0 = solve_ricci_trigger_ode(
        float(s2pi["H0"]), float(s2pi["ombh2"]), float(s2pi["omch2"]),
        xi=0.0, v0_fac=float(s2pi["extra_model_info"]["v0_fac"]),
        return_trajectory=True, build_camb_table=False,
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    for ode_res, lbl, col, ls in (
        (ode_2pi, r"Fixed-scale ($c_6=2\pi,\,\xi=0.70$)", "#d62728", "-"),
        (ode_27d, r"Free-$V_0$ ($\xi=0.70$)", "#1f77b4", "--"),
        (ode_xi0, r"Uncoupled control ($\xi=0.0$)", "#7f7f7f", ":"),
    ):
        opz = 1.0 + np.asarray(ode_res["trajectory"]["z"], dtype=float)
        phi_mpl = F_SCALE_RICCI * np.asarray(ode_res["trajectory"]["phi_over_f"], dtype=float)
        ax1.plot(opz, phi_mpl, lw=2.1, ls=ls, color=col, label=lbl)

    ax1.axvline(1.0 + 3764.0, color="#9467bd", ls="-.", lw=1.0, alpha=0.8)
    ax1.axvline(1.0 + 1090.0, color="#2ca02c", ls="-.", lw=1.0, alpha=0.8)
    ax1.axvline(1.0 + 8.0, color="#ff7f0e", ls="-.", lw=1.0, alpha=0.8)
    ax1.text(1.0 + 3764.0, 0.72, r"$z_{\rm eq}$", rotation=90, va="top", ha="right", fontsize=8.5, color="#9467bd")
    ax1.text(1.0 + 1090.0, 0.72, r"$z_*$", rotation=90, va="top", ha="right", fontsize=8.5, color="#2ca02c")
    ax1.text(1.0 + 8.0, 0.72, r"$z_{\rm reio}$", rotation=90, va="top", ha="right", fontsize=8.5, color="#ff7f0e")
    ax1.axhline(0.0, color="black", lw=0.7, alpha=0.4)
    ax1.set_xscale("log")
    ax1.invert_xaxis()
    ax1.set_xlim(3.0e4, 1.0)
    ax1.set_ylim(-0.35, 0.78)
    ax1.set_xlabel(r"$1 + z$ (cosmic time $\rightarrow$)")
    ax1.set_ylabel(r"Scalar Field $\phi(z)\,/\,M_{\rm Pl}$")
    ax1.set_title(r"(a) Ricci-Triggered Trajectory vs $\xi=0$ Control")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="lower left", fontsize=8.4, frameon=True)

    cb = f33["part_a_cosmic_birefringence"]
    r27d = cb["nvg_27d_free_v0"]["abs_beta_reio_over_beta_rec"] * 100.0
    r2pi = cb["nvg_27e_c6_2pi"]["abs_beta_reio_over_beta_rec"] * 100.0
    cats = [
        "Free-$V_0$\nModel",
        "Fixed-Scale\n($c_6=2\\pi$)",
        "Late Dark Energy\n(Quintessence typ.)",
    ]
    vals = [r27d, r2pi, 45.0]
    cols = ["#1f77b4", "#d62728", "#7f7f7f"]
    ax2.bar(cats, vals, color=cols, width=0.52, edgecolor="black", linewidth=0.7)
    ax2.errorbar([2], [55.0], yerr=[[25.0], [35.0]], fmt="none", ecolor="black", capsize=5, lw=1.4)
    for idx, val in enumerate(vals[:2]):
        ax2.annotate(
            f"{val:.2f}%",
            xy=(idx, val), xytext=(idx, 11.5),
            ha="center", va="bottom", fontsize=9.5, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=cols[idx], lw=1.0),
        )
    ax2.text(2, 92.0, "30–90%", ha="center", va="bottom", fontsize=9.2)
    ax2.axhline(5.0, color="#2ca02c", ls="--", lw=1.4, label=r"LiteBIRD / SO tomographic threshold ($\sim 5\%$)")
    ax2.set_ylim(0.0, 105.0)
    ax2.set_ylabel(r"Tomographic Ratio $|\beta_{\rm reio}\,/\,\beta_{\rm rec}|\ [\%]$")
    ax2.set_title(r"(b) Falsifiable Reionization Birefringence Split")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True)
    fig.tight_layout()
    _save_pair(fig, FIG15_DIR, "fig2_cosmic_birefringence_tomography")

    # ---- Fig 3: c6 Scale Ladder & High-z Decoupling of Late S8 Drag ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    cands = f33["part_b_c6_one_loop_topological_audit"]["candidates"]
    c6_vals = [float(c["c6"]) for c in cands]
    c6_cols = ["#bcbd22", "#8c564b", "#ff7f0e", "#1f77b4", "#d62728", "#9467bd"]
    y_pos = np.arange(len(cands))
    ax1.barh(y_pos, c6_vals, color=c6_cols, edgecolor="black", height=0.58, linewidth=0.7)
    ax1.axvline(f33["part_b_c6_one_loop_topological_audit"]["c6_fit_27D"], color="#1f77b4", ls="--", lw=1.2)
    for yp, val in zip(y_pos, c6_vals):
        ax1.text(val * 1.18, yp, f"{val:.3g}", va="center", ha="left", fontsize=9.0)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([
        r"Weak 1-loop $1/(16\pi^2)$",
        r"Bare dim-6 ($1$)",
        r"$O(3)$ triplet ($3$)",
        r"Unconstrained fit ($5.69$)",
        r"$S^1$ / $2\pi$ ($6.28$)",
        r"Strong $4\pi$ ($12.57$)",
    ], fontsize=8.8)
    ax1.set_xscale("log")
    ax1.set_xlim(3.0e-3, 45.0)
    ax1.set_xlabel(r"Dimensionless Wilson Prefactor $c_6$ in $V_0 = c_6 W_0^6 / M_{\rm Pl}^2$")
    ax1.set_title(r"(a) Wilson Scale $c_6$: Weak Loop Deficit vs Strong $O(3)$")
    ax1.grid(True, which="both", axis="x", alpha=0.25)

    om_2pi = float(s2pi["Omega_m"])
    ode_2pi = 1.0 - om_2pi
    beta_cov = float(f27e["part_b_s8_triprobe"]["calibrated_params"]["beta_cov_Omega_DE_0805"])
    z_grid = np.linspace(0.0, 14.0, 120)
    ode_z = ode_2pi / (om_2pi * ((1.0 + z_grid) ** 3.0) + ode_2pi)
    supp_pct = 100.0 * beta_cov * ode_z * 0.1
    ax2.plot(z_grid, ode_z * 100.0, lw=2.2, color="#1f77b4", label=r"$\Omega_{\rm DE}(z)\ [\%]$")
    ax2.plot(z_grid, supp_pct, lw=2.2, ls="--", color="#d62728", label=r"Linear $S_8$ drag $\propto \beta\Omega_{\rm DE}(z)\ [\%]$")
    ax2.axvline(10.0, color="#2ca02c", ls=":", lw=1.4)
    ax2.text(
        10.2, 18.0,
        "JWST regime ($z \\geq 10$)\n$\\Omega_{\\rm DE}(10)=0.17\\%$\nDrag $<0.02\\%$",
        fontsize=8.6, color="#2ca02c",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.90),
    )
    ax2.set_yscale("log")
    ax2.set_xlim(0.0, 14.2)
    ax2.set_ylim(2.0e-3, 120.0)
    ax2.set_xlabel("Redshift $z$")
    ax2.set_ylabel("Fraction / Linear Suppression [%]")
    ax2.set_title(r"(b) High-$z$ Decoupling of Late Covariant $S_8$ Drag")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="lower left", fontsize=8.4, frameon=True)
    fig.tight_layout()
    _save_pair(fig, FIG15_DIR, "fig3_c6_scale_and_highz_decoupling")


def make_paper16_figures(f31: dict[str, Any], f32: dict[str, Any]) -> None:
    """Generate 3 vector figures for the dark-baryon SIDM / BBN preprint."""
    plt.rcParams.update({"font.size": 10.0, "axes.labelsize": 10.5, "axes.titlesize": 11.0})

    # ---- Fig 1: Non-Perturbative Repulsive Yukawa vs Born & Light-Mediator Scan ----
    pa = f31["part_a_sidm_scattering"]
    band = sorted(pa["g_NW_sensitivity_band_eta1p20"], key=lambda r: float(r["g_NW"]))
    gnw_arr = [float(r["g_NW"]) for r in band]
    ex_arr = [float(r["bullet_4000kms_exact_cm2_g"]) for r in band]
    bn_arr = [float(r["bullet_4000kms_naive_born_cm2_g"]) for r in band]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    ax1.plot(gnw_arr, bn_arr, marker="s", ls="--", lw=2.0, color="#7f7f7f", label="Naive Born approx. (violates unitarity)")
    ax1.plot(gnw_arr, ex_arr, marker="o", lw=2.4, color="#1f77b4", label=r"Exact non-perturbative $l=0$ (DOP853)")
    ax1.axhline(0.50, color="#d62728", ls="-.", lw=1.5, label=r"Bullet Cluster bound ($0.50\ {\rm cm}^2/{\rm g}$)")
    ax1.axhspan(1.0, 5.0, color="#2ca02c", alpha=0.16, label=r"Dwarf Core–Cusp band ($1\text{–}5\ {\rm cm}^2/{\rm g}$)")
    ax1.set_yscale("log")
    ax1.set_ylim(2.0e-3, 8.0)
    ax1.set_xlim(4.4, 13.5)
    ax1.set_xlabel(r"Nucleon Vector Coupling $g_{NW}$ (at $\eta_\chi = g_{\chi W}/g_{NW} = 1.20$)")
    ax1.set_ylabel(r"Transfer Cross Section $\sigma_T / m_\chi\ [{\rm cm}^2/{\rm g}]$")
    ax1.set_title(r"(a) Exact Repulsive $W_0$ Scattering vs Naive Born")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.2, frameon=True)

    light = pa["light_mediator_counterfactual_alpha0p02"]
    m_arr = [float(r["m_med_MeV"]) for r in light]
    dw_arr = [float(r["dwarf_30kms_cm2_g"]) for r in light]
    bc_arr = [float(r["bullet_4000kms_cm2_g"]) for r in light]
    ax2.plot(m_arr, dw_arr, marker="o", lw=2.2, color="#2ca02c", label=r"Dwarf halo ($v=30\ {\rm km/s}$)")
    ax2.plot(m_arr, bc_arr, marker="^", lw=2.0, ls="--", color="#d62728", label=r"Bullet Cluster ($v=4000\ {\rm km/s}$)")
    ax2.axvspan(1.3, 5.5, color="#ff7f0e", alpha=0.18, label=r"Sub-10 MeV window ($m_{\rm med}\in[1.5,5]\ {\rm MeV}$)")
    ax2.axhline(0.50, color="#d62728", ls=":", lw=1.1)
    ax2.axhspan(1.0, 5.0, color="#2ca02c", alpha=0.10)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(1.2, 1100.0)
    ax2.set_ylim(1.0e-6, 15.0)
    ax2.set_xlabel(r"Counterfactual Mediator Mass $m_{\rm med}\ [{\rm MeV}]$")
    ax2.set_ylabel(r"$\sigma_T / m_\chi\ [{\rm cm}^2/{\rm g}]$")
    ax2.set_title(r"(b) Kinematic Velocity Window ($m_\chi = 938.5\ {\rm MeV}$)")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="lower left", fontsize=8.2, frameon=True)
    fig.tight_layout()
    _save_pair(fig, FIG16_DIR, "fig1_sidm_exact_vs_born_and_light_mediator")

    # ---- Fig 2: Planck CMB Annihilation Bound & Asymmetric vs Thermal Relic ----
    pb = f31["part_b_gce_and_cmb_annihilation"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))
    m_grid = np.geomspace(0.25, 100.0, 120)
    f_eff = float(pb["symmetric_swave_thermal_relic"]["f_eff"])
    p_ann_curve = f_eff * THERMAL_RELIC_SIGMAV_CM3_S / m_grid
    ax1.plot(m_grid, p_ann_curve, lw=2.3, color="#d62728", label=r"Symmetric $s$-wave thermal relic ($\langle\sigma v\rangle=3\times 10^{-26}$)")
    ax1.axhline(PLANCK_PANN_LIMIT_CM3_S_GEV, color="black", ls="--", lw=1.6, label=r"Planck 2018 CMB bound ($3.2\times 10^{-28}$)")
    ax1.fill_between(m_grid, PLANCK_PANN_LIMIT_CM3_S_GEV, 1.0e-23, color="#d62728", alpha=0.08)
    m0 = float(pb["m_chi_GeV"])
    p_sym = float(pb["symmetric_swave_thermal_relic"]["p_ann_cm3_s_GeV"])
    ax1.scatter([m0], [p_sym], s=95, color="#d62728", zorder=6)
    ax1.annotate(
        f"Symm. 0.94 GeV\nExcluded {pb['symmetric_swave_thermal_relic']['ratio_over_planck_bound']:.1f}$\\times$",
        xy=(m0, p_sym), xytext=(2.2, 1.5e-26),
        arrowprops=dict(arrowstyle="->", color="#d62728"), fontsize=9.0, color="#d62728",
    )
    ax1.scatter([m0], [6.0e-30], s=125, marker="*", color="#1f77b4", zorder=7,
                label=r"Asymmetric dark baryon $\chi$ ($n_{\bar\chi}\to 0$, CMB safe)")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(0.25, 100.0)
    ax1.set_ylim(1.0e-30, 5.0e-24)
    ax1.set_xlabel(r"Dark Particle Mass $m_\chi\ [{\rm GeV}]$")
    ax1.set_ylabel(r"CMB Energy Injection $p_{\rm ann}\ [{\rm cm}^3\,{\rm s}^{-1}\,{\rm GeV}^{-1}]$")
    ax1.set_title(r"(a) Planck CMB Exclusion of Symm. 0.94 GeV vs Asym. $\chi$")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=7.9, frameon=True)

    ax2.barh([0], [m0], color="#1f77b4", height=0.45, edgecolor="black", label=r"Dark baryon $\chi$: $m_\chi=0.9385\ {\rm GeV}$")
    ax2.barh([1], [2.0], left=[1.0], color="#ff7f0e", alpha=0.75, height=0.45, edgecolor="black", label=r"Fermi-LAT GCE ($1\text{–}3\ {\rm GeV}$)")
    ax2.barh([2], [35.0], left=[15.0], color="#7f7f7f", alpha=0.65, height=0.45, edgecolor="black", label=r"Typical $b\bar{b}$ GCE WIMP ($15\text{–}50\ {\rm GeV}$)")
    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels([r"Kinematic $m_\chi$ ceiling", "Fermi-LAT GCE", r"Standard $b\bar{b}$ WIMP"], fontsize=9.0)
    ax2.set_xscale("log")
    ax2.set_xlim(0.3, 80.0)
    ax2.set_xlabel(r"Energy / Mass Scale $[{\rm GeV}]$")
    ax2.set_title(r"(b) Kinematic and Asymmetric GCE Null")
    ax2.grid(True, which="both", axis="x", alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.2, frameon=True)
    fig.tight_layout()
    _save_pair(fig, FIG16_DIR, "fig2_cmb_annihilation_symmetric_vs_asymmetric")

    # ---- Fig 3: Precision BBN Dashboard (Y_p, D/H, 7Li/H) ----
    cases = f32["bbn_cases"]
    order_keys = [
        ("LCDM_bottle_878p4", r"$\Lambda$CDM\n(bottle)"),
        ("NVG_27D_bottle_878p4", r"Free-$V_0$\n(bottle)"),
        ("NVG_27E_c6_2pi_bottle_878p4", r"Fixed $c_6=2\pi$\n(bottle)"),
        ("NVG_27E_plus_theta_dNeff", r"$c_6=2\pi$\n($+\theta\,\Delta N_{\rm eff}$)"),
        ("NVG_27D_beam_887p7_counterfactual", r"Free-$V_0$\n(beam ctrl)"),
    ]
    x_idx = np.arange(len(order_keys))
    x_lbls = [k[1].replace("\\n", "\n") for k in order_keys]
    bar_cols = ["#7f7f7f", "#1f77b4", "#d62728", "#9467bd", "#ff7f0e"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    yp_vals = [cases[k[0]]["Y_p"] for k in order_keys]
    axes[0].axhspan(0.2453 - 0.0034, 0.2453 + 0.0034, color="#2ca02c", alpha=0.18, label=r"Aver+2021 ($1\sigma$)")
    axes[0].axhline(0.2453, color="#2ca02c", ls="--", lw=1.2)
    axes[0].scatter(x_idx, yp_vals, s=75, c=bar_cols, zorder=5, edgecolor="black")
    axes[0].set_ylim(0.2410, 0.2510)
    axes[0].set_xticks(x_idx)
    axes[0].set_xticklabels(x_lbls, fontsize=8.0)
    axes[0].set_ylabel(r"Helium Mass Fraction $Y_p$")
    axes[0].set_title(r"(a) $^{4}\mathrm{He}$ ($Y_p$): Fixed-Scale $+0.52\sigma$")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="lower right", fontsize=8.0)

    dh_vals = [cases[k[0]]["D_over_H_e5_LUNA_norm"] for k in order_keys]
    dh_err = math.hypot(0.030, 0.040)
    axes[1].axhspan(2.527 - dh_err, 2.527 + dh_err, color="#2ca02c", alpha=0.18, label=r"Cooke+18 ($\pm\sigma_{\rm tot}$)")
    axes[1].axhline(2.527, color="#2ca02c", ls="--", lw=1.2)
    axes[1].scatter(x_idx, dh_vals, s=75, c=bar_cols, zorder=5, edgecolor="black")
    axes[1].set_ylim(2.38, 2.62)
    axes[1].set_xticks(x_idx)
    axes[1].set_xticklabels(x_lbls, fontsize=8.0)
    axes[1].set_ylabel(r"$(\mathrm{D}/\mathrm{H})\times 10^{5}$ (LUNA rate)")
    axes[1].set_title(r"(b) Deuterium: Mild $-1.78\sigma$ Tension")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(loc="upper right", fontsize=8.0)

    li_vals = [cases[k[0]]["Li7_over_H_e10"] for k in order_keys]
    axes[2].axhspan(1.58 - 0.31, 1.58 + 0.31, color="#2ca02c", alpha=0.22, label=r"Sbordone+10 Spite")
    axes[2].axhline(1.58, color="#2ca02c", ls="--", lw=1.2)
    axes[2].scatter(x_idx, li_vals, s=75, c=bar_cols, zorder=5, edgecolor="black")
    axes[2].set_ylim(1.0, 5.4)
    axes[2].set_xticks(x_idx)
    axes[2].set_xticklabels(x_lbls, fontsize=8.0)
    axes[2].set_ylabel(r"$(^{7}\mathrm{Li}/\mathrm{H})\times 10^{10}$")
    axes[2].set_title(r"(c) Lithium-7: Null Result ($3.09\times$)")
    axes[2].grid(True, alpha=0.25)
    axes[2].legend(loc="center right", fontsize=8.0)

    fig.tight_layout()
    _save_pair(fig, FIG16_DIR, "fig3_bbn_yp_dh_li7_audit")


def main() -> int:
    f27e = _load_json("nvg_frontier27e_dim6_scale_and_s8_triprobe_audit_results.json")
    f30 = _load_json("nvg_frontier30_jwst_highz_galaxies_bh_seeds_audit_results.json")
    f31 = _load_json("nvg_frontier31_chi_sidm_core_cusp_bullet_gce_audit_results.json")
    f32 = _load_json("nvg_frontier32_bbn_neutron_decay_lithium_audit_results.json")
    f33 = _load_json("nvg_frontier33_cosmic_birefringence_and_c6_oneloop_audit_results.json")

    make_paper15_figures(f27e, f30, f33)
    make_paper16_figures(f31, f32)
    print("Generated 6 clean PDF+PNG figure pairs in Paper 15 and Paper 16 figure directories.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
