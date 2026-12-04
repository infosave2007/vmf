#!/usr/bin/env python3
"""Generate publication vector PDF + PNG figures for Paper 19 (Frontier 40 + K7 Derrick audit)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VER = ROOT / "verification"
FIG_DIR = ROOT / "preprints" / "figures_paper19_frontier40"


def _configure_style() -> None:
    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.2,
        "legend.fontsize": 7.6,
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig1(f40: dict[str, Any]) -> None:
    """Part A: 8-term joint NS+nuclear chi2 comparison and Dirac-Hartree finite nuclei."""
    pa = f40["part_a_joint_heldout_bridge8"]
    m_base = pa["models"]["Bridge8_baseline"]
    m_soft = pa["models"]["Bridge8_Soft"]
    nuc_b = pa["dirac_hartree_finite_nuclei"]["Bridge8_baseline"]
    nuc_s = pa["dirac_hartree_finite_nuclei"]["Bridge8_Soft"]

    terms = pa["prereg_terms"]
    labels = [
        r"$M_{\max}$" + "\nJ0740",
        r"$R_{2.07}$" + "\nJ0740",
        r"$R_{1.34}$" + "\nJ0030",
        r"$R_{1.42}$" + "\nJ0437",
        r"$R_{1.44}$" + "\nJ0614",
        r"$\tilde{\Lambda}$" + "\nGW170817",
        r"$S_2(0.10)$" + "\nNuclear",
        r"$E_{\rm PNM}$" + "\n0.10",
    ]
    c_base = np.array([m_base["chi2_terms"][t] for t in terms], dtype=float)
    c_soft = np.array([m_soft["chi2_terms"][t] for t in terms], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.35), constrained_layout=True)

    # (a) Term-by-term chi2 comparison
    ax = axes[0]
    x = np.arange(len(terms))
    w = 0.36
    ax.bar(x - w / 2, c_base, width=w, color="#D55E00", alpha=0.88,
           label=rf"Baseline ($L=60$): $\chi^2_8={m_base['chi2_8']:.2f}$, $p_{{\nu=8}}={m_base['p_value_nu8']:.4f}$")
    ax.bar(x + w / 2, c_soft, width=w, color="#0072B2", alpha=0.92,
           label=rf"Softened ($L=48$): $\chi^2_8={m_soft['chi2_8']:.2f}$ ($p_8={m_soft['p_value_nu8']:.3f}$, $p_6={m_soft['p_value_nu6_2fitted']:.3f}$)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel(r"Individual $\chi^2_k$ contribution")
    ax.set_title(r"(a) Joint 8-Term NS + Nuclear Constraint ($L \approx 44\text{–}48$ MeV Preferred)")
    ax.set_ylim(0.0, 11.4)
    ax.legend(loc="upper left", fontsize=7.1, framealpha=0.94)
    ax.text(
        0.54, 0.76,
        rf"Excl. J0614: $\chi^2_7 = {m_soft['chi2_noJ0614']:.2f}$" + "\n"
        rf"($p_{{\nu=7}} = {m_soft['p_value_noJ0614_nu7']:.3f},\ p_{{\nu=5}} = {m_soft['p_value_noJ0614_nu5_2fitted']:.3f}$)",
        transform=ax.transAxes,
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F4F8FB", edgecolor="#0072B2", lw=0.8),
    )

    # (b) Dirac-Hartree finite-nucleus response
    ax = axes[1]
    obs_labels = [
        r"$^{16}\mathrm{O}\ 1p$ SO" + "\n[MeV / 10]",
        r"$^{48}\mathrm{Ca}\ \Delta R_{np}$" + "\n[fm]",
        r"$^{208}\mathrm{Pb}\ \Delta R_{np}$" + "\n[fm]",
    ]
    yb = [
        nuc_b["O16"]["spin_orbit_1p_neutron_MeV"] / 10.0,
        nuc_b["Ca48"]["Delta_R_np_fm"],
        nuc_b["Pb208"]["Delta_R_np_fm"],
    ]
    ys = [
        nuc_s["O16"]["spin_orbit_1p_neutron_MeV"] / 10.0,
        nuc_s["Ca48"]["Delta_R_np_fm"],
        nuc_s["Pb208"]["Delta_R_np_fm"],
    ]
    x2 = np.arange(3)
    ax.bar(x2 - w / 2, yb, width=w, color="#D55E00", alpha=0.85, label="Baseline ($J=31.0, L=60$)")
    ax.bar(x2 + w / 2, ys, width=w, color="#009E73", alpha=0.90, label="Softened ($J=31.5, L=48$)")
    # Experimental reference points / bands
    ax.errorbar([0], [0.618], yerr=[[0.618 - 0.494], [0.742 - 0.618]], fmt="k*", ms=9, capsize=4, label=r"Exp. $^{16}\mathrm{O}$ window ($\pm 20\%$)")
    ax.errorbar([1], [0.121], yerr=[[0.035], [0.035]], fmt="ks", ms=5.5, capsize=4, label=r"CREX ($0.121\pm 0.035$ fm)")
    ax.errorbar([2], [0.283], yerr=[[0.071], [0.071]], fmt="k^", ms=6.0, capsize=4, label=r"PREX-2 ($0.283\pm 0.071$ fm)")
    ax.set_xticks(x2)
    ax.set_xticklabels(obs_labels, fontsize=8.3)
    ax.set_ylim(0.0, 0.80)
    ax.set_ylabel("Observable Value")
    ax.set_title(r"(b) Self-Consistent Dirac–Hartree Finite Nuclei (Zero Refit)")
    ax.legend(loc="upper right", fontsize=7.2, framealpha=0.94)

    _save_fig(fig, "fig1_bridge8_soft_8term_chi2_and_nuclei")


def make_fig2(f40: dict[str, Any]) -> None:
    """Part B: Type-II Abelian-Higgs U(1) core stabilization vs static scalar no-go."""
    pb = f40["part_b_type2_abelian_higgs_hayward"]
    ah = pb["type2_abelian_higgs"]
    aniso = pb["anisotropic_hayward_stress_energy_at_Bc2"]
    hs = pb["shifted_hayward_scales"]
    scan = ah["landau_zero_mode_scan"]

    bs = np.array([r["B_over_Bc"] for r in scan], dtype=float)
    meff2 = np.array([r["m_eff2_at_W0_MeV2"] / 1.0e5 for r in scan], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.35), constrained_layout=True)

    # (a) Landau zero-mode stabilization at W=0
    ax = axes[0]
    ax.plot(bs, meff2, "o-", color="#0072B2", lw=2.2, ms=6.0, label=r"$m_{\rm eff}^2(W=0) = q_\varphi B - \lambda_W W_0^2$")
    ax.axhline(0.0, color="#111111", lw=1.2, ls="--")
    ax.axvline(ah["B_c2_over_B_c"], color="#009E73", ls="-.", lw=1.6,
               label=rf"Type-II threshold $B_{{c2}}/B_c = \sqrt{{2}}\kappa_{{\rm GL}} = {ah['B_c2_over_B_c']:.3f}$")
    ax.axhspan(-9.0, 0.0, color="#D55E00", alpha=0.10)
    ax.axhspan(0.0, 5.0, color="#009E73", alpha=0.10)
    ax.scatter([0.0], [meff2[0]], color="#D55E00", marker="X", s=110, zorder=6,
               label=rf"Static scalar no-go ($m_{{\rm tach}} = {pb['static_scalar_nogo_control']['m_tachyon_MeV']:.1f}$ MeV)")
    ax.set_xlim(-0.1, 2.55)
    ax.set_ylim(-8.6, 4.8)
    ax.set_xlabel(r"Core Radial Magnetic Field Ratio $B / B_c$")
    ax.set_ylabel(r"Landau Zero-Mode Mass$^2$ at $W=0$ [$10^5\ \mathrm{MeV}^2$]")
    ax.set_title(r"(a) Core Stabilization Hypothesis ($\kappa_{\rm GL} = 1.1247 > 1/\sqrt{2}$)")
    ax.legend(loc="lower right", fontsize=7.4, framealpha=0.94)

    # (b) Stress-energy Hayward signature & core scale shift
    ax = axes[1]
    u0 = float(pb["frozen_vacuum_inputs"]["U0_MeV4"])
    rho_n = aniso["rho_MeV4"] / u0
    pr_n = aniso["p_r_MeV4"] / u0
    pt_n = aniso["p_t_MeV4"] / u0
    cats = [r"$\rho / U_0$", r"$p_r / U_0$", r"$p_t / U_0$", r"$(\rho+p_r)/U_0$", r"$(\rho+p_t)/U_0$"]
    vals = [rho_n, pr_n, pt_n, aniso["rho_plus_pr_MeV4"] / u0, aniso["rho_plus_pt_MeV4"] / u0]
    cols = ["#0072B2", "#D55E00", "#009E73", "#555555", "#CC79A7"]
    x3 = np.arange(len(cats))
    ax.bar(x3, vals, width=0.55, color=cols, alpha=0.90)
    ax.axhline(0.0, color="#111111", lw=1.0)
    ax.set_xticks(x3)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylabel(r"Normalized Stress-Energy Component ($U_0$ units)")
    ax.set_title(r"(b) Exact Hayward EOS Signature at $B = B_{c2}$")
    ax.set_ylim(-4.2, 6.8)
    ax.text(
        0.03, 0.76,
        rf"Anisotropy $(p_t-p_r)/\rho = {aniso['anisotropy_pt_minus_pr_over_rho']:.4f} \in [0, 1.50]$" + "\n"
        rf"$\ell_0 = {hs['pure_vacuum_ell0_km']:.3f}\to \ell_{{\rm eff}} = {hs['effective_ell_km']:.3f}\ \mathrm{{km}}$" + "\n"
        rf"$M_{{{{\rm crit}},0}} = {hs['pure_vacuum_M_crit0_Msun']:.3f}\to M_{{\rm crit,eff}} = {hs['effective_M_crit_Msun']:.3f}\,M_\odot$",
        transform=ax.transAxes,
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F4F8FB", edgecolor="#0072B2", lw=0.8),
    )

    _save_fig(fig, "fig2_type2_abelian_higgs_hayward_stabilization")


def make_fig3(f40: dict[str, Any]) -> None:
    """Part C: Polyakov-NVG QCD crossover T_pc(mu_B) and kappa_2 vs lattice QCD."""
    pc = f40["part_c_polyakov_qcd_curvature_kappa2"]
    sh = pc["sigma_half_height"]
    inf = pc["chiral_inflection"]
    bench = pc["lattice_qcd_benchmarks"]

    mus_h = sorted(float(k) for k in sh["T_pc_by_muB_MeV"])
    ts_h = [sh["T_pc_by_muB_MeV"][str(int(m))] for m in mus_h]
    mus_i = sorted(float(k) for k in inf["T_pc_by_muB_MeV"])
    ts_i = [inf["T_pc_by_muB_MeV"][str(int(m))] for m in mus_i]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.25), constrained_layout=True)

    # (a) T_pc(mu_B)
    ax = axes[0]
    ax.plot(mus_h, ts_h, "o-", color="#0072B2", lw=2.0, ms=5.5,
            label=rf"Half-height $\sigma_{{\rm norm}}=0.5$ ($T_{{\rm pc}}(0)={sh['T_pc0_MeV']:.2f}$ MeV)")
    ax.plot(mus_i, ts_i, "s--", color="#009E73", lw=1.8, ms=5.5,
            label=rf"Chiral inflection $-\partial\sigma/\partial T$ ($T_{{\rm pc}}(0)={inf['T_pc0_MeV']:.2f}$ MeV)")
    ax.axvline(0.0, color="#666666", ls=":", lw=1.1)
    ax.set_xlabel(r"Baryon Chemical Potential $\mu_B\ [\mathrm{MeV}]$")
    ax.set_ylabel(r"Pseudocritical Temperature $T_{\rm pc}(\mu_B)\ [\mathrm{MeV}]$")
    ax.set_title(r"(a) Symmetric $O(\mu_B^2)$ Crossover Line ($\mu_B\to -\mu_B$ Exact)")
    ax.set_ylim(170.8, 175.8)
    ax.legend(loc="lower left", fontsize=7.5, framealpha=0.94)

    # (b) kappa_2 comparison vs HotQCD and WB
    ax = axes[1]
    names = ["HotQCD\n2019", "PNJL\n(half-height)", "PNJL\n(inflection)", "Wuppertal-\nBudapest 2020"]
    vals = [bench["HotQCD_2019"]["kappa2"], sh["kappa2_h50"], inf["kappa2_h50"], bench["Wuppertal_Budapest_2020"]["kappa2"]]
    errs = [bench["HotQCD_2019"]["sigma"], 0.0, 0.0, bench["Wuppertal_Budapest_2020"]["sigma"]]
    cols = ["#E69F00", "#0072B2", "#009E73", "#CC79A7"]
    x4 = np.arange(len(names))
    ax.axhspan(bench["HotQCD_2019"]["kappa2"] - bench["HotQCD_2019"]["sigma"],
               bench["HotQCD_2019"]["kappa2"] + bench["HotQCD_2019"]["sigma"], color="#E69F00", alpha=0.14)
    ax.axhspan(bench["Wuppertal_Budapest_2020"]["kappa2"] - bench["Wuppertal_Budapest_2020"]["sigma"],
               bench["Wuppertal_Budapest_2020"]["kappa2"] + bench["Wuppertal_Budapest_2020"]["sigma"], color="#CC79A7", alpha=0.14)
    for ii in range(len(names)):
        ax.errorbar([x4[ii]], [vals[ii]], yerr=([errs[ii]] if errs[ii] > 0 else None),
                    fmt=("s" if errs[ii] > 0 else "D"), color=cols[ii], ms=9, capsize=5, lw=2.0)
        ax.text(x4[ii], vals[ii] + max(errs[ii], 0.0005) + 0.0007, f"{vals[ii]:.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x4)
    ax.set_xticklabels(names, fontsize=8.0)
    ax.set_ylim(0.006, 0.020)
    ax.set_ylabel(r"Crossover Curvature $\kappa_2$")
    ax.set_title(r"(b) Calibrated PNJL Sector Consistency vs. Lattice QCD")

    _save_fig(fig, "fig3_polyakov_nvg_qcd_crossover_kappa2")


def make_fig4(f8: dict[str, Any], f29: dict[str, Any], f35: dict[str, Any], f37: dict[str, Any]) -> None:
    """Derrick-verified K7 O(3) bounce and downstream cosmological cascade."""
    scan = f8["o3_action_scan"]
    nuc = f8["nucleation_summary"]
    ts = np.array([r["T_MeV"] for r in scan], dtype=float)
    s3t = np.array([r["S3_over_T"] for r in scan], dtype=float)
    vir = np.array([abs(r["derrick_virial_rel_err"]) for r in scan], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.25), constrained_layout=True)

    # (a) Derrick virial precision and bounce action
    ax = axes[0]
    ax.semilogy(ts, s3t, "o-", color="#0072B2", lw=2.0, ms=5.0, label=r"$S_3(T)/T$ (unclipped DOP853)")
    ax.axhline(nuc["S3_over_T_at_Tstar"], color="#D55E00", ls="--", lw=1.6, label=rf"$4\ln(T_*/H) = {nuc['S3_over_T_at_Tstar']:.1f}$")
    ax.axvline(nuc["T_star_MeV"], color="#009E73", ls="-.", lw=1.6, label=rf"$T_* = {nuc['T_star_MeV']:.2f}$ MeV ($\beta/H={nuc['beta_over_H']:.0f}$)")
    ax.set_xlabel(r"Temperature $T\ [\mathrm{MeV}]$")
    ax.set_ylabel(r"Bounce Action $S_3(T)/T$")
    ax.set_title(r"(a) Exact $O(3)$ Bounce & 3D Derrick Virial Audit")
    ax.set_ylim(4.0, 1.2e3)
    ax.legend(loc="upper left", fontsize=7.4, framealpha=0.94)

    ax_in = ax.inset_axes([0.52, 0.11, 0.44, 0.28])
    ax_in.semilogy(ts, vir, "s-", color="#009E73", lw=1.5, ms=3.5)
    ax_in.axhline(1.0e-2, color="#D55E00", ls=":", lw=1.2)
    ax_in.set_ylim(1.0e-7, 5.0e-2)
    ax_in.set_title(r"Derrick $|T_{\rm kin}+3V|/T_{\rm kin}$", fontsize=7.2)
    ax_in.tick_params(labelsize=6.6)

    # (b) Downstream cascade surviving K7
    ax = axes[1]
    o3_35 = f35["frozen_O3_transition"]
    mh_37 = f37["max_helical_benchmark"]
    nh_37 = f37["non_helical_batchelor"]
    bench_29 = f29["baryogenesis_audit"]["o3_glueball_mesogenesis"]["benchmark_5pct_excitation"]

    xlabels = [
        "Unsupp.\nGW Peak",
        "Shock-\nSupp. GW",
        "PTA\n(10 nHz)",
        "Mesogen.\n" + r"$\mathrm{Br}\varepsilon_{\rm CP}$",
        "Helical\n" + r"$B_{\rm eff}$ [G]",
        "Non-Hel.\n" + r"$B_{\rm eff}$ [G]",
    ]
    yvals = [
        nuc["Omega_peak_h2"],
        o3_35["Omega_peak_h2"],
        o3_35["Omega_10nHz_h2"],
        bench_29["required_Br_times_eps_CP"],
        mh_37["B_eff_blazar_G"],
        nh_37["B_eff_blazar_G"],
    ]
    cols = ["#0072B2", "#56B4E9", "#94a3b8", "#009E73", "#E69F00", "#D55E00"]
    xc = np.arange(len(xlabels))
    ax.bar(xc, yvals, width=0.56, color=cols, alpha=0.90)
    ax.set_yscale("log")
    ax.set_ylim(1.0e-30, 1.0e-4)
    ax.axhline(1.0e-16, color="#333333", ls="--", lw=1.2, label=r"$\mu$Ares floor / Fermi void bound ($10^{-16}$)")
    for ii, vv in enumerate(yvals):
        ax.text(ii, vv * 2.2, f"{vv:.1e}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(xlabels, fontsize=7.4)
    ax.set_ylabel("Dimensionless Amplitude / Coupling / Gauss")
    ax.set_title(r"(b) Corrected $T_* = 316.71\,\mathrm{MeV}$ Cascade Summary")
    ax.legend(loc="lower left", fontsize=7.4, framealpha=0.94)

    _save_fig(fig, "fig4_derrick_o3_bounce_and_cascade")


def main() -> int:
    _configure_style()
    f40 = json.loads((VER / "nvg_frontier40_joint_heldout_bridge8_and_type2_hayward_audit_results.json").read_text())
    f8 = json.loads((VER / "nvg_frontier8_cosmological_gw_comb_muares_results.json").read_text())
    f29 = json.loads((VER / "nvg_frontier29_o3_baryogenesis_cp_audit_results.json").read_text())
    f35 = json.loads((VER / "nvg_frontier35_nanograv_15yr_pta_o3_phase_transition_audit_results.json").read_text())
    f37 = json.loads((VER / "nvg_frontier37_void_intergalactic_magnetic_fields_audit_results.json").read_text())

    make_fig1(f40)
    make_fig2(f40)
    make_fig3(f40)
    make_fig4(f8, f29, f35, f37)
    print(f"Generated 4 Paper 19 figure pairs in {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
