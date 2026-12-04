#!/usr/bin/env python3
"""Generate 4 publication-grade vector PDF + 300-DPI PNG figures for Paper 8.

Reads verified:
  - verification/nvg_frontier13_polyakov_lattice_crossover_results.json
  - verification/nvg_frontier9_su3_hyperon_sigma_star_results.json
  - verification/nvg_frontier11_ns_cooling_cas_a_results.json
  - verification/nvg_frontier12_rmode_window_glitches_results.json
and emits outputs into preprints/figures_paper8_qcd_cep_ns_dynamics/.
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
OUT_DIR = ROOT / "preprints" / "figures_paper8_qcd_cep_ns_dynamics"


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


def make_fig1(f13: dict[str, Any]) -> None:
    thermo = f13["mu0_thermodynamics"]
    hq = f13["hotqcd_130_to_400MeV_comparison"]
    cep_tr = f13["crossover_and_cep_trace"]
    cep = f13["critical_endpoint"]

    ts = np.array([r["T_MeV"] for r in thermo])
    pt4 = np.array([r["P_over_T4"] for r in thermo])
    it4 = np.array([r["I_over_T4"] for r in thermo])
    phis = np.array([r["Phi"] for r in thermo])
    sigs = np.array([r["sigma_norm"] for r in thermo])

    hq_t = np.array([r["T_MeV"] for r in hq])
    hq_p = np.array([r["P_T4_HotQCD"] for r in hq])
    hq_i = np.array([r["I_T4_HotQCD"] for r in hq])

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.35), constrained_layout=True)

    # (a) 9/9 HotQCD continuum match
    ax = axes[0]
    ax.plot(ts, pt4, "-", color="#0072B2", lw=2.1, label=r"Polyakov--NVG $P/T^4$")
    ax.plot(ts, it4, "-", color="#D55E00", lw=2.1, label=r"Polyakov--NVG $I/T^4$")
    ax.scatter(hq_t, hq_p, color="#0072B2", marker="o", s=45, zorder=5, label=r"HotQCD $P/T^4$ ($9/9$ match)")
    ax.scatter(hq_t, hq_i, color="#D55E00", marker="s", s=45, zorder=5, label=r"HotQCD $I/T^4$ ($9/9$ match)")
    ax.axvline(f13["T_pc_MeV"], color="#009E73", ls="--", lw=1.3, label=rf"$T_{{\rm pc}} = {f13['T_pc_MeV']:.0f}\ \mathrm{{MeV}}$")
    ax.set_xlim(110, 410)
    ax.set_ylim(0.0, 5.1)
    ax.set_xlabel(r"Temperature $T\ [\mathrm{MeV}]$ ($\mu_B = 0$)")
    ax.set_ylabel(r"Normalized pressure $P/T^4$ & trace anomaly $I/T^4$")
    ax.set_title(r"(a) Continuum HotQCD Match ($130\text{–}400\ \mathrm{MeV}$)")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=6.9, framealpha=0.94)

    ax_in = ax.inset_axes([0.55, 0.56, 0.41, 0.36])
    ax_in.plot(ts, phis, "-", color="#009E73", lw=1.7, label=r"$\Phi(T)$")
    ax_in.plot(ts, sigs, "--", color="#CC79A7", lw=1.7, label=r"$\sigma/\sigma_0$")
    ax_in.set_title(r"Cold invariance $\Phi(30)=10^{-4}$", fontsize=7.0)
    ax_in.tick_params(labelsize=6.6)
    ax_in.legend(loc="center right", fontsize=6.4, framealpha=0.9)
    ax_in.grid(True, alpha=0.3)

    # (b) QCD phase boundary and CEP
    ax = axes[1]
    mubs = np.array([r["mu_B_MeV"] for r in cep_tr])
    tchs = np.array([r["T_ch_MeV"] for r in cep_tr])
    fo = np.array([r["first_order_jump"] for r in cep_tr])

    ax.plot(mubs[~fo], tchs[~fo], "o--", color="#0072B2", lw=2.1, ms=5.0, label=r"Smooth chiral crossover")
    ax.plot(mubs[fo], tchs[fo], "s-", color="#D55E00", lw=2.3, ms=5.2, label=r"First-order deconfinement transition")
    # Connect crossover to CEP smoothly
    if np.any(~fo) and np.any(fo):
        i_last_cross = int(np.where(~fo)[0][-1])
        i_first_fo = int(np.where(fo)[0][0])
        ax.plot([mubs[i_last_cross], mubs[i_first_fo]], [tchs[i_last_cross], tchs[i_first_fo]], "-", color="#CC79A7", lw=1.8)
    ax.scatter([cep["mu_B_CEP_MeV"]], [cep["T_CEP_MeV"]], color="#CC79A7", marker="*", s=190, zorder=6,
               label=rf"Predicted QCD CEP: $({cep['T_CEP_MeV']:.0f},\ {cep['mu_B_CEP_MeV']:.0f})\ \mathrm{{MeV}}$")
    ax.set_xlim(-20, 830)
    ax.set_ylim(115, 185)
    ax.set_xlabel(r"Baryon chemical potential $\mu_B\ [\mathrm{MeV}]$")
    ax.set_ylabel(r"Chiral transition temperature $T_{\rm ch}\ [\mathrm{MeV}]$")
    ax.set_title(r"(b) Polyakov--NVG Phase Diagram & QCD Critical Endpoint")
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=7.2, framealpha=0.94)
    _save_fig(fig, "fig1_polyakov_hotqcd_9of9_and_cep")


def make_fig2(f9: dict[str, Any]) -> None:
    branches = f9["su3_branches"]
    short_names = [
        "SU(6)\nref",
        r"$\alpha_v=0.5$" + "\n" + r"$\phi\times 1.5$",
        r"$\alpha_v=0.2$" + "\n" + r"$\phi\times 2.5$",
        r"$\alpha_v=0.1$" + "\n" + r"$\phi\times 3.2$",
        r"$\alpha_v=0.0$" + "\n" + r"$\phi\times 4.0$",
    ]
    x = np.arange(len(branches))
    mmax = np.array([b["M_max_Msun"] for b in branches])
    ylam = 100.0 * np.array([b["n_Lambda_over_nB_at_Mmax"] for b in branches])
    g16 = np.array([b["g1_mode_1_6_Msun_Hz"] for b in branches])
    g185 = np.array([b["g1_mode_1_85_Msun_Hz"] for b in branches])
    g195 = np.array([b["g1_mode_1_95_Msun_Hz"] for b in branches])

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), constrained_layout=True)

    # (a) Mass vs Lambda fraction trade-off
    ax = axes[0]
    ax2 = ax.twinx()
    l1 = ax.plot(x, mmax, "o-", color="#0072B2", lw=2.2, ms=6.0, label=r"$M_{\max}\ [M_\odot]$")
    l2 = ax2.plot(x, ylam, "s--", color="#D55E00", lw=2.0, ms=5.5, label=r"Central $\Lambda$ fraction $y_\Lambda(M_{\max})\ [\%]$")
    ax.axhline(2.08, color="#009E73", ls=":", lw=1.4, label=r"$2.08\,M_\odot$ heavy-pulsar floor")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=7.6)
    ax.set_ylim(1.55, 2.20)
    ax2.set_ylim(-2.0, 31.0)
    ax.set_ylabel(r"Maximum TOV mass $M_{\max}\ [M_\odot]$", color="#0072B2")
    ax2.set_ylabel(r"Core $\Lambda$-hyperon fraction $y_\Lambda\ [\%]$", color="#D55E00")
    ax.set_title(r"(a) SU(3) Mass-vs.-Strangeness Trade-Off ($k_{\rm nuc}=0$)")
    ax.grid(True)
    lines = l1 + l2
    labels = [l.get_label() for l in lines] + [r"$2.08\,M_\odot$ bound"]
    ax.legend(lines + [plt.Line2D([0], [0], color="#009E73", ls=":", lw=1.4)], labels,
              loc="center right", fontsize=7.0, framealpha=0.94)

    # (b) g1 asteroseismic jump
    ax = axes[1]
    w = 0.25
    ax.bar(x - w, g16, width=w, color="#56B4E9", edgecolor="#004477", label=r"$1.60\,M_\odot$")
    ax.bar(x, g185, width=w, color="#0072B2", edgecolor="#002244", label=r"$1.85\,M_\odot$")
    ax.bar(x + w, g195, width=w, color="#D55E00", edgecolor="#662200", label=r"$1.95\,M_\odot$")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=7.6)
    ax.set_ylim(0.0, 790.0)
    ax.set_ylabel(r"Composition $g_1$-mode frequency $\nu_{g_1}\ [\mathrm{Hz}]$")
    ax.set_title(r"(b) Hyperon $g_1$-Mode Beacon vs.\ Vector Stiffening")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=7.3, framealpha=0.94)
    ax.text(
        0.34, 0.56,
        r"Active hyperon branch ($1.966\,M_\odot$):" + "\n"
        r"$\nu_{g_1}(1.95\,M_\odot)=467.4\ \mathrm{Hz}$ (+266 Hz)" + "\n"
        r"Stiff $2.080\,M_\odot$ branch: $215.4\ \mathrm{Hz}$ ($y_\Lambda=0$)",
        transform=ax.transAxes,
        fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFF9F2", edgecolor="#D55E00", lw=0.8),
    )
    _save_fig(fig, "fig2_su3_hyperon_tradeoff_and_g1")


def make_fig3(f11: dict[str, Any]) -> None:
    seqs = f11["cooling_sequences"]
    ms = np.array([s["M_Msun"] for s in seqs])
    t330 = np.array([s["T_s_inf_MK_at_330yr_CasA"] for s in seqs])
    t1e4 = np.array([s["T_s_inf_MK_at_1e4yr_Vela"] for s in seqs])
    t1e5 = np.array([s["T_s_inf_MK_at_1e5yr_B0656"] for s in seqs])
    xpmax = np.array([s["max_proton_frac"] for s in seqs])
    errs = 100.0 * np.array([s["energy_balance_rel_err"] for s in seqs])

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), constrained_layout=True)

    # (a) Cooling cliff above M_DUrca
    ax = axes[0]
    ax.plot(ms, t330, "o-", color="#D55E00", lw=2.1, ms=5.5, label=r"Age $330\ \mathrm{yr}$ (Cas A epoch)")
    ax.plot(ms, t1e4, "s-", color="#0072B2", lw=2.1, ms=5.5, label=r"Age $10^4\ \mathrm{yr}$ (Vela epoch)")
    ax.plot(ms, t1e5, "^-", color="#009E73", lw=2.1, ms=5.5, label=r"Age $10^5\ \mathrm{yr}$ (PSR B0656+14)")
    ax.axvline(f11["M_DUrca_threshold_Msun"], color="#CC79A7", ls="--", lw=1.6,
               label=rf"dUrca threshold $M_{{\rm dUrca}}={f11['M_DUrca_threshold_Msun']:.3f}\,M_\odot$")
    ax.scatter([1.40], [1.8256], color="#D55E00", s=95, edgecolor="black", zorder=6)
    ax.annotate(r"$1.40\,M_\odot$ Cas A: $1.83\ \mathrm{MK}$" + "\n" + r"$-3.78\%/\mathrm{decade}$",
                (1.40, 1.8256), textcoords="offset points", xytext=(10, 12), fontsize=7.2,
                arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9))
    ax.set_yscale("log")
    ax.set_xlim(1.15, 2.10)
    ax.set_ylim(0.035, 3.8)
    ax.set_xlabel(r"Neutron-star gravitational mass $M\ [M_\odot]$")
    ax.set_ylabel(r"Redshifted surface temp $T_s^\infty\ [\mathrm{MK}]$")
    ax.set_title(r"(a) GR Isothermal Cooling Across Direct-Urca Threshold")
    ax.grid(True, which="both")
    ax.legend(loc="lower left", fontsize=7.0, framealpha=0.94)

    # (b) Central proton fraction vs dUrca threshold + energy balance
    ax = axes[1]
    ax.plot(ms, 100.0 * xpmax, "o-", color="#0072B2", lw=2.2, ms=6.0, label=r"Central proton fraction $x_{p,\max}(M)\ [\%]$")
    ax.axhline(13.65, color="#CC79A7", ls="--", lw=1.6, label=r"Muon-corrected dUrca threshold ($13.65\%$)")
    ax.fill_between(ms, 13.65, np.maximum(13.65, 100.0 * xpmax), color="#CC79A7", alpha=0.16)
    ax.set_xlim(1.15, 2.10)
    ax.set_ylim(10.0, 15.3)
    ax.set_xlabel(r"Neutron-star gravitational mass $M\ [M_\odot]$")
    ax.set_ylabel(r"Maximum core proton fraction $x_{p,\max}\ [\%]$")
    ax.set_title(r"(b) Proton Fraction Gate & GR Energy Conservation")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.2, framealpha=0.94)

    ax_in = ax.inset_axes([0.52, 0.14, 0.44, 0.34])
    ax_in.bar(range(len(ms)), errs, color="#009E73")
    ax_in.set_xticks(range(len(ms)))
    ax_in.set_xticklabels([f"{m:.2f}" for m in ms], fontsize=6.2, rotation=20)
    ax_in.set_ylabel("err %", fontsize=6.5)
    ax_in.set_title(r"ODE balance err $<0.16\%$", fontsize=6.9)
    ax_in.tick_params(labelsize=6.2)
    ax_in.grid(True, axis="y", alpha=0.3)

    _save_fig(fig, "fig3_gr_ns_cooling_cas_a_and_durca")


def make_fig4(f12: dict[str, Any]) -> None:
    curve = f12["rmode_instability_curve_1p4Msun"]
    pulsars = f12["observed_pulsar_stability_audit"]
    kepler = f12["kepler_breakup_limits"]
    vela = f12["vela_glitch_entrainment_audit"]

    t_c = np.array([r["T_core_K"] for r in curve])
    nu_bare = np.array([r["nu_crit_bare_core_Hz"] for r in curve])
    nu_ekm = np.array([r["nu_crit_Ekman_slip025_Hz"] for r in curve])
    kep_14 = next(r["nu_Kepler_GR_Hz"] for r in kepler if abs(r["M_Msun"] - 1.40) < 1e-6)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.35), constrained_layout=True)

    # (a) r-mode instability window
    ax = axes[0]
    ax.plot(t_c, nu_ekm, "o-", color="#0072B2", lw=2.2, ms=5.0, label=r"Ekman viscous boundary ($\mathrm{slip}=0.25$)")
    ax.plot(t_c, nu_bare, "s--", color="#56B4E9", lw=1.8, ms=4.5, label=r"Bare core ($mUrca$/bulk viscosity only)")
    ax.axhline(kep_14, color="#D55E00", ls="-.", lw=1.6, label=rf"GR Kepler limit ($1.4\,M_\odot$: {kep_14:.1f} Hz)")
    ax.fill_between(t_c, nu_ekm, kep_14, color="#E69F00", alpha=0.14, label=r"LMXB non-linear saturation window")

    for psr in pulsars:
        col = "#009E73" if psr["linearly_stable_slip025"] else "#CC79A7"
        mk = "^" if psr["linearly_stable_slip025"] else "D"
        ax.scatter([psr["T_core_est_K"]], [psr["spin_Hz"]], color=col, marker=mk, s=55, zorder=6)
        short = psr["pulsar"].split(" (")[0].replace("PSR ", "")
        dx, dy = (6, 4) if psr["spin_Hz"] < 500 else (-38, 7)
        ax.annotate(short, (psr["T_core_est_K"], psr["spin_Hz"]),
                    textcoords="offset points", xytext=(dx, dy), fontsize=6.8, color="#222222")

    ax.set_xscale("log")
    ax.set_xlim(6.0e6, 1.3e10)
    ax.set_ylim(0.0, 960.0)
    ax.set_xlabel(r"Core temperature $T_{\rm core}\ [\mathrm{K}]$")
    ax.set_ylabel(r"Spin frequency $\nu_s\ [\mathrm{Hz}]$")
    ax.set_title(r"(a) $r$-Mode Ekman Window vs.\ Observed Pulsars")
    ax.grid(True, which="both")
    ax.legend(loc="upper right", fontsize=6.8, framealpha=0.94)

    # (b) Kepler breakup across masses + Vela entrainment
    ax = axes[1]
    km = np.array([r["M_Msun"] for r in kepler])
    kgr = np.array([r["nu_Kepler_GR_Hz"] for r in kepler])
    knewt = np.array([r["nu_Newton_Hz"] for r in kepler])
    ax.plot(km, kgr, "o-", color="#0072B2", lw=2.2, ms=5.5, label=r"GR mass-shedding $\nu_K^{\rm GR}$")
    ax.plot(km, knewt, "s--", color="#56B4E9", lw=1.7, ms=4.5, label=r"Newtonian $(G M / R^3)^{1/2} / 2\pi$")
    ax.axhline(716.0, color="#D55E00", ls=":", lw=1.7, label=r"Fastest pulsar PSR J1748-2446ad (716 Hz)")
    ax.set_xlim(1.15, 2.15)
    ax.set_ylim(600, 2300)
    ax.set_xlabel(r"Neutron-star mass $M\ [M_\odot]$")
    ax.set_ylabel(r"Kepler breakup frequency $\nu_K\ [\mathrm{Hz}]$")
    ax.set_title(r"(b) GR Kepler Limits & Vela Crustal Entrainment Audit")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.0, framealpha=0.94)
    ax.text(
        0.37, 0.25,
        r"Bridge 9A Vela glitch audit:" + "\n"
        rf"$I_{{\rm crust}} / I = {vela['I_crust_over_I_percent']:.3f}\% > G_{{\rm Vela}} = 1.6\%$" + "\n"
        rf"Max tolerated Chamel entrainment:" + "\n"
        rf"$m_n^* / m_n \leq {vela['max_tolerated_neutron_entrainment_m_star_over_m']:.3f}$",
        transform=ax.transAxes,
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F4F8FB", edgecolor="#0072B2", lw=0.8),
    )
    _save_fig(fig, "fig4_rmode_ekman_kepler_and_vela_glitches")


def main() -> None:
    _configure_style()
    f13 = json.loads((HERE / "nvg_frontier13_polyakov_lattice_crossover_results.json").read_text(encoding="utf-8"))
    f9 = json.loads((HERE / "nvg_frontier9_su3_hyperon_sigma_star_results.json").read_text(encoding="utf-8"))
    f11 = json.loads((HERE / "nvg_frontier11_ns_cooling_cas_a_results.json").read_text(encoding="utf-8"))
    f12 = json.loads((HERE / "nvg_frontier12_rmode_window_glitches_results.json").read_text(encoding="utf-8"))
    make_fig1(f13)
    make_fig2(f9)
    make_fig3(f11)
    make_fig4(f12)
    print(f"Generated 4 Paper 8 figure pairs in {OUT_DIR}")


if __name__ == "__main__":
    main()
