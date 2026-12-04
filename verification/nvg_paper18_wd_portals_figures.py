#!/usr/bin/env python3
"""Publication vector figure generator for Paper 18 (W_D electromagnetic, nuclear VMD, and magnetic portals).

Emits 3 vector PDF + 300-DPI PNG figures directly from verified JSON output
(`nvg_frontier34c_wd_em_nuclear_magnetic_portals_audit_results.json`).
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

import nvg_frontier31_chi_sidm_core_cusp_bullet_gce_audit as f31  # noqa: E402
import nvg_frontier34_chi_direct_detection_overburden_cmb_audit as f34  # noqa: E402
import nvg_frontier34b_dark_vector_wd_resolution_audit as f34b  # noqa: E402
import nvg_frontier34c_wd_em_nuclear_magnetic_portals_audit as f34c  # noqa: E402

FIG_DIR = ROOT / "preprints" / "figures_paper18_wd_em_nuclear_magnetic"


def _load_json(name: str) -> dict[str, Any]:
    return json.loads((VER / name).read_text(encoding="utf-8"))


def _save_pair(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig1(f34c_data: dict[str, Any]) -> None:
    """Figure 1: Visible decay lengths and the two-sided BBN vs DarkSide-50 viable corridor."""
    plt.rcParams.update({"font.size": 10.0, "axes.labelsize": 10.5, "axes.titlesize": 10.8})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    pa = f34c_data["part_a_electromagnetic_portal"]
    rows = pa["mass_scan"]
    m_vals = np.array([r["m_WD_MeV"] for r in rows], dtype=float)
    ctau_1e8 = np.array([r["ctau_WD_m_at_1e8"] for r in rows], dtype=float)
    ctau_28e8 = ctau_1e8 * ((1.0e-8 / 2.84e-8) ** 2)
    lab20_1e8 = np.array([r["lab_decay_length_20GeV_m_at_1e8"] for r in rows], dtype=float)

    # Panel (a): c*tau and boosted decay length
    ax1.axvspan(100.0, 200.0, color="#ff7f0e", alpha=0.12, label=r"Perturbative $17\%$ meso ($100$–$200\ \mathrm{MeV}$)")
    ax1.axvspan(300.0, 450.0, color="#2ca02c", alpha=0.12, label=r"Heavy $100\%$ DM ($300$–$450\ \mathrm{MeV}$)")
    ax1.axvline(2.0 * f34c.M_MU_GEV * 1000.0, color="#555555", ls=":", lw=1.4, label=r"$\mu^+\mu^-$ threshold ($211.3\ \mathrm{MeV}$)")

    ax1.plot(m_vals, lab20_1e8 / 1000.0, ls="-.", lw=1.8, color="#7b3294", marker="^", ms=4.8, label=r"Lab $\gamma c\tau$ ($E=20\ \mathrm{GeV}$, $\varepsilon=10^{-8}$)")
    ax1.plot(m_vals, ctau_1e8 / 1000.0, ls="-", lw=2.4, color="#1f77b4", marker="o", ms=5.5, label=r"Proper decay length $c\tau$ ($\varepsilon=10^{-8}$)")
    ax1.plot(m_vals, ctau_28e8 / 1000.0, ls="--", lw=1.9, color="#d62728", marker="s", ms=4.5, label=r"Proper $c\tau$ ($\varepsilon=2.84\times 10^{-8}$)")

    ax1.set_yscale("log")
    ax1.set_xlim(90.0, 465.0)
    ax1.set_ylim(5.0e-2, 4.0e3)
    ax1.set_xlabel(r"Dark-vector mediator mass $m_{W_D}\ [\mathrm{MeV}]$")
    ax1.set_ylabel(r"Visible decay length $c\tau_{W_D}\ [\mathrm{km}]$")
    ax1.set_title(r"(a) Visible $W_D \to e^+e^-,\mu^+\mu^-$ Decay Lengths ($m_{W_D} \ll 2m_\chi$)")
    ax1.grid(True, which="both", alpha=0.22)
    ax1.legend(loc="upper right", fontsize=7.4, frameon=True, framealpha=0.94)

    # Panel (b): two-sided corridor (thermal BBN floor vs DarkSide-50 ceiling)
    eps_bbn = np.array([r["epsilon_min_thermal_BBN_tau0p1s"] for r in rows], dtype=float)
    eps_ds50_100 = np.array([r["epsilon_max_DarkSide50_Ar40_100pct"] for r in rows], dtype=float)
    eps_ds50_17 = np.array([r["epsilon_max_DarkSide50_Ar40_17pct_meso"] for r in rows], dtype=float)
    eps_ds20k_100 = np.array([f34b.max_epsilon_for_bound(3.0e-43 / (f34b.AR40_Z_OVER_A ** 2), float(m)) for m in m_vals], dtype=float)
    eps_vmd_loop = float(f34c_data["part_b_nuclear_portal"]["benchmarks"]["dark_QCD_350MeV"]["eps_eff_from_loop_epsB_1e7"])

    ax2.axvspan(100.0, 200.0, color="#ff7f0e", alpha=0.12)
    ax2.axvspan(300.0, 450.0, color="#2ca02c", alpha=0.12)
    ax2.fill_between(m_vals, eps_bbn, eps_ds50_100, color="#1f77b4", alpha=0.10, label=r"Two-sided viable corridor ($100\%$ DM)")

    ax2.plot(m_vals, eps_ds50_17, ls="-.", lw=1.9, color="#e66101", label=r"DarkSide-50 $^{40}\mathrm{Ar}$ ($17.0\%$ meso)")
    ax2.plot(m_vals, eps_ds50_100, ls="-", lw=2.3, color="#d62728", label=r"DarkSide-50 $^{40}\mathrm{Ar}$ ($100\%$ DM)")
    ax2.plot(m_vals, eps_ds20k_100, ls="--", lw=1.9, color="#1f77b4", label=r"DarkSide-20k reach ($\sim 3\times 10^{-43}\ \mathrm{cm}^2$)")
    ax2.plot(m_vals, eps_bbn, ls="-", lw=2.2, color="#6a3d9a", marker="v", ms=4.5, label=r"Thermal BBN floor ($\tau_{W_D} < 0.1\ \mathrm{s}$)")
    ax2.axhline(eps_vmd_loop, color="#2ca02c", ls=":", lw=1.9, label=r"1-loop VMD $\gamma\leftrightarrow W_0\leftrightarrow W_D$ ($\varepsilon_B=10^{-7}\Rightarrow 6.18\times 10^{-9}$)")

    ax2.set_yscale("log")
    ax2.set_xlim(90.0, 465.0)
    ax2.set_ylim(2.0e-11, 4.5e-6)
    ax2.set_xlabel(r"Dark-vector mediator mass $m_{W_D}\ [\mathrm{MeV}]$")
    ax2.set_ylabel(r"Kinetic mixing $\varepsilon$")
    ax2.set_title(r"(b) Two-Sided Viable Corridor: Thermal BBN vs. Direct Detection")
    ax2.grid(True, which="both", alpha=0.22)
    ax2.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.94, ncol=1)

    fig.tight_layout(w_pad=2.4)
    _save_pair(fig, "fig1_visible_decay_lifetimes_and_bbn_corridor")


def make_fig2(f34c_data: dict[str, Any]) -> None:
    """Figure 2: Massive W0-WD q^2 suppression vs VMD chain and eps_B -> eps_eff mapping."""
    plt.rcParams.update({"font.size": 10.0, "axes.labelsize": 10.5, "axes.titlesize": 10.8})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    pb = f34c_data["part_b_nuclear_portal"]
    g_nw = float(pb["g_NW_runtime_EOS"])
    kappa_vmd = float(pb["VMD_conversion_ratio_e_over_gNW"])
    q_halo_gev = float(pb["q_halo_MeV"]) / 1000.0
    m_350 = 0.350

    mix_grid = np.geomspace(1.0e-11, 1.0e-2, 240)
    sig_kin_unit = (
        ((f34.MU_CHI_N_GEV ** 2) / math.pi)
        * (g_nw ** 2)
        * f34b.BENCHMARK_GD_GEV_INV2
        * (q_halo_gev ** 4)
        / ((f31.M_W0_GEV ** 4) * (m_350 ** 2))
        * (f31.HBAR_C_CM_GEV ** 2)
    )
    sig_mass_unit = (
        ((f34.MU_CHI_N_GEV ** 2) / math.pi)
        * (g_nw ** 2)
        * f34b.BENCHMARK_GD_GEV_INV2
        / (m_350 ** 2)
        * (f31.HBAR_C_CM_GEV ** 2)
    )
    sig_vmd_ar_350 = (f34b.AR40_Z_OVER_A ** 2) * np.array(
        [f34b.sigma_chi_p_kinetic_mixing_cm2(float(kappa_vmd * e), 350.0) for e in mix_grid]
    )

    ax1.axhspan(1.0e-43, 1.0e-42, color="#2ca02c", alpha=0.14, label="DarkSide-20k target window")
    ax1.axhline(f34b.DARKSIDE50_BOUND_CM2, color="#d62728", ls="-", lw=1.6, label=r"DarkSide-50 ($10^{-41}\ \mathrm{cm}^2$)")
    ax1.plot(mix_grid, sig_mass_unit * (mix_grid ** 2), ls="-.", lw=2.0, color="#9467bd", label=r"Mass mixing $\theta_{\rm mass}$ (no $q^2$ suppression)")
    ax1.plot(mix_grid, sig_vmd_ar_350, ls="-", lw=2.4, color="#1f77b4", label=r"VMD bridge $\gamma\leftrightarrow W_0\leftrightarrow W_D$ ($^{40}\mathrm{Ar}$)")
    ax1.plot(mix_grid, sig_kin_unit * (mix_grid ** 2), ls="--", lw=2.0, color="#e66101", label=r"Direct $W_0$–$W_D$ kinetic mixing ($(q/m_{W_0})^4$)")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(1.0e-11, 1.0e-2)
    ax1.set_ylim(1.0e-50, 1.0e-28)
    ax1.set_xlabel(r"Nuclear–dark vector mixing parameter ($\varepsilon_B$ or $\theta_{\rm mass}$)")
    ax1.set_ylabel(r"Direct-detection cross section $[\mathrm{cm}^2]$")
    ax1.set_title(r"(a) Direct $q^2$ Suppression vs. Unsuppressed VMD Photon Portal")
    ax1.grid(True, which="both", alpha=0.22)
    ax1.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.94)

    # Panel (b): eps_eff = kappa_VMD * eps_B mapping
    eps_b_grid = np.geomspace(1.0e-9, 3.0e-6, 200)
    eps_eff = kappa_vmd * eps_b_grid
    eps_ds50_350 = float(pb["benchmarks"]["dark_QCD_350MeV"]["eps_B_max_VMD_DarkSide50_100pct"])
    eps_ds50_150 = float(pb["benchmarks"]["pert_meso_150MeV"]["eps_B_max_VMD_DarkSide50_17pct_meso"])
    eps_bbn_350 = float(next(r for r in f34c_data["part_a_electromagnetic_portal"]["mass_scan"] if r["m_WD_MeV"] == 350.0)["epsilon_min_thermal_BBN_tau0p1s"])

    ax2.axhspan(1.0e-9, 2.84e-8, color="#2ca02c", alpha=0.12, label="DarkSide-20k reachable VMD band")
    ax2.axhline(2.84e-8, color="#d62728", ls="-", lw=1.6, label=r"DarkSide-50 $^{40}\mathrm{Ar}$ ($350\ \mathrm{MeV},\ 100\%$)")
    ax2.axhline(eps_bbn_350, color="#6a3d9a", ls="--", lw=1.6, label=r"Thermal BBN floor ($350\ \mathrm{MeV}$)")
    ax2.plot(eps_b_grid, eps_eff, ls="-", lw=2.5, color="#1f77b4", label=rf"$\varepsilon_{{\rm eff}}^{{\rm VMD}} = (e/g_{{NW}})\,\varepsilon_B = {kappa_vmd:.4f}\,\varepsilon_B$")

    ax2.plot([1.0e-7], [kappa_vmd * 1.0e-7], marker="*", ms=12, color="#d9822b", ls="none", label=r"1-loop nuclear mixing $\varepsilon_B = 10^{-7}$")
    ax2.annotate(
        r"$\varepsilon_B = 10^{-7} \Rightarrow \varepsilon_{\rm eff} = 6.18\times 10^{-9}$" + "\n(inside DarkSide-20k target!)",
        xy=(1.0e-7, kappa_vmd * 1.0e-7), xytext=(1.2e-8, 2.2e-10),
        arrowprops=dict(arrowstyle="->", color="#d9822b", lw=1.4),
        fontsize=8.2, color="#8a4b08", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff8e8", edgecolor="#d9822b", alpha=0.95),
    )

    ax2.axvline(eps_ds50_350, color="#d62728", ls=":", lw=1.3)
    ax2.axvline(eps_ds50_150, color="#e66101", ls=":", lw=1.3)

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(1.0e-9, 3.0e-6)
    ax2.set_ylim(2.0e-11, 2.0e-7)
    ax2.set_xlabel(r"Bare nuclear–dark vector mixing $\varepsilon_B$ ($W_0$–$W_D$)")
    ax2.set_ylabel(r"Induced photon kinetic mixing $\varepsilon_{\rm eff}^{\rm VMD}$")
    ax2.set_title(r"(b) VMD Mapping from Nuclear Mixing $\varepsilon_B$ to Direct Detection")
    ax2.grid(True, which="both", alpha=0.22)
    ax2.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.94)

    fig.tight_layout(w_pad=2.4)
    _save_pair(fig, "fig2_vmd_nuclear_bridge_and_q2_suppression")


def make_fig3(f34c_data: dict[str, Any]) -> None:
    """Figure 3: Precision EM/nuclear/magnetic safety margins and ALPS-II coherence length."""
    plt.rcParams.update({"font.size": 10.0, "axes.labelsize": 10.5, "axes.titlesize": 10.8})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7))

    pa_rows = {r["m_WD_MeV"]: r for r in f34c_data["part_a_electromagnetic_portal"]["mass_scan"]}
    pb = f34c_data["part_b_nuclear_portal"]["benchmarks"]
    pc = f34c_data["part_c_magnetic_portal"]["benchmarks"]

    # Panel (a): log10(|predicted / precision scale|) for eps = 1e-8
    labels = [
        r"Muon $(g-2)_\mu$ vs. $2.5\times 10^{-9}$",
        r"$\mu\mathrm{H}$ Lamb shift vs. $0.3\ \mathrm{meV}$",
        r"$pp$ nuclear $1.5\ \mathrm{fm}$ vs. $0.24\ \mathrm{MeV}$",
        r"Proton NMR $\Delta\mu_p/\mu_p$ vs. $10^{-8}$",
        r"UCN$\tau$ $1\,\mathrm{T}$ $Q$-shift vs. $1\ \mathrm{MeV}$",
        r"Magnetar $10^{15}\,\mathrm{G}$ Zeeman vs. $1\ \mathrm{GeV}$",
    ]
    ratios_150 = [
        abs(pa_rows[150.0]["delta_a_mu_at_1e8"]) / 2.5e-9,
        abs(pa_rows[150.0]["delta_E_lamb_muH_meV_at_1e8"]) / 0.30,
        abs(pb["pert_meso_150MeV"]["delta_V_pp_at_1p5fm_MeV_eps1e8"]) / 0.236,
        abs(pc["pert_meso_150MeV"]["delta_mu_p_over_mu_p_1loop_eps1e8"]) / 1.0e-8,
        abs(f34c_data["part_c_magnetic_portal"]["UCN_trap_1T_fractional_Q_shift"]),
        abs(pc["pert_meso_150MeV"]["chi_Zeeman_splitting_magnetar_1e15G_MeV_eps1e8"]) / 1000.0,
    ]
    ratios_350 = [
        abs(pa_rows[350.0]["delta_a_mu_at_1e8"]) / 2.5e-9,
        abs(pa_rows[350.0]["delta_E_lamb_muH_meV_at_1e8"]) / 0.30,
        abs(pb["dark_QCD_350MeV"]["delta_V_pp_at_1p5fm_MeV_eps1e8"]) / 0.236,
        abs(pc["dark_QCD_350MeV"]["delta_mu_p_over_mu_p_1loop_eps1e8"]) / 1.0e-8,
        abs(f34c_data["part_c_magnetic_portal"]["UCN_trap_1T_fractional_Q_shift"]),
        abs(pc["dark_QCD_350MeV"]["chi_Zeeman_splitting_magnetar_1e15G_MeV_eps1e8"]) / 1000.0,
    ]

    y = np.arange(len(labels))
    h = 0.36
    ax1.barh(y + h / 2, [-math.log10(v) for v in ratios_150], height=h, color="#e66101", alpha=0.88, label=r"$m_{W_D}=150\ \mathrm{MeV}$ ($\varepsilon=10^{-8}$)")
    ax1.barh(y - h / 2, [-math.log10(v) for v in ratios_350], height=h, color="#1f77b4", alpha=0.88, label=r"$m_{W_D}=350\ \mathrm{MeV}$ ($\varepsilon=10^{-8}$)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.4)
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, 23.5)
    ax1.set_xlabel(r"Safety margin [$-\log_{10}(\mathrm{shift}/\mathrm{limit})$]")
    ax1.set_title(r"(a) Precision EM, Nuclear, and Magnetic Null Margins")
    ax1.grid(True, axis="x", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.94)

    # Panel (b): ALPS-II coherence length vs m_WD
    m_grid = np.geomspace(1.0e-3, 1.0e3, 240)
    m_gev = m_grid / 1000.0
    l_opt = (4.0 * math.pi * 1.165e-9 / (m_gev ** 2)) * f34c.HBAR_C_GEV_M
    l_xray = (4.0 * math.pi * 1.0e-5 / (m_gev ** 2)) * f34c.HBAR_C_GEV_M

    ax2.axvspan(100.0, 450.0, color="#2ca02c", alpha=0.14, label=r"Viable $W_D$ mass band ($100$–$450\ \mathrm{MeV}$)")
    ax2.axhline(100.0, color="#d62728", ls=":", lw=1.6, label=r"ALPS-II magnet string ($L \sim 100\ \mathrm{m}$)")
    ax2.plot(m_grid, l_opt, ls="-", lw=2.3, color="#1f77b4", label=r"Optical laser ($\omega = 1.165\ \mathrm{eV}$)")
    ax2.plot(m_grid, l_xray, ls="--", lw=2.0, color="#7b3294", label=r"Hard X-ray ($\omega = 10\ \mathrm{keV}$)")

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(1.0e-3, 1.0e3)
    ax2.set_ylim(1.0e-25, 1.0e5)
    ax2.set_xlabel(r"Dark-vector mass $m_{W_D}\ [\mathrm{MeV}]$")
    ax2.set_ylabel(r"Magnetic oscillation length $L_{\rm osc}\ [\mathrm{m}]$")
    ax2.set_title(r"(b) Why Optical LSW Magnets Are Blind ($L_{\rm osc} \ll L_{\rm magnet}$)")
    ax2.grid(True, which="both", alpha=0.22)
    ax2.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.94)

    fig.tight_layout(w_pad=3.0)
    _save_pair(fig, "fig3_precision_em_nuclear_magnetic_safety")


def main() -> int:
    data = _load_json("nvg_frontier34c_wd_em_nuclear_magnetic_portals_audit_results.json")
    make_fig1(data)
    make_fig2(data)
    make_fig3(data)
    print(f"Generated 3 vector figure pairs (PDF+PNG) in {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
