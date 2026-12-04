#!/usr/bin/env python3
"""Generate 4 publication-grade vector PDF + 300-DPI PNG figures for Paper 11.

Reads verified Cycle-9 artifacts:
  - verification/nvg_frontier17_pns_supernova_neutrino_burst_results.json
  - verification/nvg_frontier18_bns_postmerger_gw170817_results.json
  - verification/nvg_frontier20_z120_synthesis_cross_sections_results.json
and emits outputs into preprints/figures_paper11_pns_bns_z120_synthesis/.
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
OUT_DIR = ROOT / "preprints" / "figures_paper11_pns_bns_z120_synthesis"
F17_PATH = HERE / "nvg_frontier17_pns_supernova_neutrino_burst_results.json"
F18_PATH = HERE / "nvg_frontier18_bns_postmerger_gw170817_results.json"
F20_PATH = HERE / "nvg_frontier20_z120_synthesis_cross_sections_results.json"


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


def make_fig1(f17: dict[str, Any]) -> None:
    seqs = f17["pns_sequences"]
    sn = f17["sn1987a_binding_energy_audit"]
    b2 = f17["second_neutrino_burst_audit"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)

    # (a) M_G_max vs M_B_max along cold and lepton-rich PNS sequences
    ax = axes[0]
    s_vals = [r["s_per_baryon"] for r in seqs]
    mg = [r["M_G_max_Msun"] for r in seqs]
    mb = [r["M_B_max_Msun"] for r in seqs]
    x = np.arange(len(seqs))
    ax.bar(x - 0.17, mg, width=0.33, color="#0072B2", alpha=0.88, label=r"Max Gravitational Mass $M_{G,\max}$")
    ax.bar(x + 0.17, mb, width=0.33, color="#D55E00", alpha=0.85, label=r"Max Baryonic Mass $M_{B,\max}$")
    ax.axhline(mb[0], color="#D55E00", lw=1.0, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels([r"Cold ($s=0$)", r"$s=1, Y_L=0.4$", r"$s=2, Y_L=0.4$", r"$s=4, Y_L=0.4$"], fontsize=8.0)
    ax.set_ylim(1.85, 2.58)
    ax.set_ylabel(r"Maximum stellar mass [$M_\odot$]")
    ax.set_title(r"(a) Hot PNS Thermal Lift ($M_G$) vs. Prakash Capacity ($M_B$)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=7.0, framealpha=0.94)
    for i in range(len(seqs)):
        ax.text(x[i] - 0.17, mg[i] + 0.015, f"{mg[i]:.3f}", ha="center", fontsize=6.9, color="#004477")
        ax.text(x[i] + 0.17, mb[i] + 0.015, f"{mb[i]:.3f}", ha="center", fontsize=6.9, color="#883300")

    # (b) SN 1987A binding energy & CEP temperature threshold
    ax = axes[1]
    masses_ref = np.array([1.40, 1.60])
    e_bind = np.array([sn["E_bind_1_40_1e53_erg"], sn["E_bind_1_60_1e53_erg"]])
    ax.axhspan(2.0, 4.0, color="#E8F6EC", alpha=0.9, label=r"SN 1987A observed neutrino band ($2\text{--}4\times 10^{53}\,\mathrm{erg}$)")
    ax.bar([0, 1], e_bind, width=0.42, color="#009E73", edgecolor="#111111", lw=0.7,
           label=r"Frozen NVG-Bridge8 $\Delta E_{\rm bind} = (M_B - M_G)c^2$")
    for i, val in enumerate(e_bind):
        ax.text(i, val + 0.10, rf"${val:.2f}\times 10^{{53}}\,\mathrm{{erg}}$", ha="center", fontsize=8.0, color="#005533")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([r"Cold $M_G = 1.40\,M_\odot$", r"Cold $M_G = 1.60\,M_\odot$"])
    ax.set_ylim(0.0, 4.7)
    ax.set_ylabel(r"Gravitational binding energy $\Delta E_{\rm bind}\ [10^{53}\,\mathrm{erg}]$")
    ax.set_title(r"(b) SN 1987A Energy Budget & Second-Burst Null Check")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=7.0, framealpha=0.94)
    ax.text(0.04, 0.12,
            r"Honest 2nd-burst audit vs. Frontier 13 CEP:" + "\n" +
            rf"  $T_{{\max}}^{{\rm PNS}} = {b2['max_core_T_reached_in_PNS_MeV']:.1f}\ \mathrm{{MeV}} < T_{{\rm CEP}} = {b2['frontier13_T_CEP_MeV']:.0f}\ \mathrm{{MeV}}$" + "\n" +
            r"  $c_s^2 > 0$ smoothly $\Rightarrow$ No 2nd QCD neutrino burst",
            transform=ax.transAxes, fontsize=7.3,
            bbox=dict(boxstyle="round,pad=0.33", fc="#FFFDF6", ec="#CCCCCC"))

    _save_fig(fig, "fig1_hot_pns_sequences_and_sn1987a")


def make_fig2(f18: dict[str, Any]) -> None:
    thres = f18["prompt_collapse_thresholds"]
    kn = f18["at2017gfo_kilonova_ejecta_budget"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)

    # (a) M_thres across EOS branches vs GW170817 & GW190425
    ax = axes[0]
    labels = ["Cold\nBridge-8", "Frontier 9\nHyperon", "Bridge 11\nHot 40 MeV"]
    vals = [r["M_thres_mean_Msun"] for r in thres]
    errs = [0.5 * abs(r["M_thres_B17_Msun"] - r["M_thres_BBJ13_Msun"]) for r in thres]
    cols = ["#0072B2", "#CC79A7", "#D55E00"]
    xpos = np.arange(len(thres))
    ax.bar(xpos, vals, yerr=errs, capsize=4, width=0.45, color=cols, alpha=0.86, edgecolor="#111111", lw=0.7)
    ax.axhline(2.74, color="#009E73", lw=1.8, ls="--", label=r"GW170817 ($M_{\rm tot}=2.74\,M_\odot \Rightarrow$ HMNS survives)")
    ax.axhline(3.40, color="#B22222", lw=1.8, ls="-.", label=r"GW190425 ($M_{\rm tot}=3.40\,M_\odot \Rightarrow$ Prompt BH)")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.06, f"{v:.3f}", ha="center", fontsize=8.0)
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels)
    ax.set_ylim(2.4, 3.65)
    ax.set_ylabel(r"Prompt-collapse threshold $M_{\rm thres}\ [M_\odot]$")
    ax.set_title(r"(a) Binary Neutron-Star Prompt-Collapse Classification")
    ax.grid(True, axis="y")
    ax.legend(loc="lower right", fontsize=7.0, framealpha=0.94)

    # (b) AT2017gfo kilonova ejecta budget
    ax = axes[1]
    q10 = kn["equal_mass_q1_0"]
    q075 = kn["asymmetric_q0_75"]
    ax.axhspan(0.03, 0.06, color="#E8F6EC", alpha=0.9, label=r"AT2017gfo inferred ejecta ($0.03\text{--}0.06\,M_\odot$)")
    dyn = [q10["M_ej_dyn_Msun"], q075["M_ej_dyn_Msun"]]
    wind = [q10["M_ej_disk_wind_30pct_Msun"], q075["M_ej_disk_wind_30pct_Msun"]]
    ax.bar([0, 1], dyn, width=0.42, color="#0072B2", label=r"Dynamical ejecta $M_{\rm ej,dyn}$")
    ax.bar([0, 1], wind, bottom=dyn, width=0.42, color="#E69F00", label=r"Disk wind ($0.30\,M_{\rm disk}$)")
    for i, (d_v, w_v) in enumerate(zip(dyn, wind)):
        tot = d_v + w_v
        ax.text(i, tot + 0.003, rf"Total ${tot:.3f}\,M_\odot$", ha="center", fontsize=8.0)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([r"Equal mass ($q=1.0$)", r"Asymmetric ($q=0.75$)"])
    ax.set_ylim(0.0, 0.095)
    ax.set_ylabel(r"Ejecta mass [$M_\odot$]")
    ax.set_title(r"(b) AT2017gfo Kilonova Ejecta Budget on NVG-Bridge8")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=7.0, framealpha=0.94)

    _save_fig(fig, "fig2_bns_prompt_collapse_and_ejecta")


def make_fig3(f18: dict[str, Any]) -> None:
    pm = f18["postmerger_gw_predictions"]
    nc = f18["negative_controls_soft_vs_stiff"]
    det = pm["detector_network_forecasts"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)

    # (a) f_peak vs soft/stiff controls and full-GR f-mode
    ax = axes[0]
    r_line = np.linspace(10.3, 14.7, 50)
    f_line = 8.813 - 0.493 * r_line
    ax.plot(r_line, f_line, "--", color="#555555", lw=1.5, label=r"Bauswein universal $f_{\rm peak}(R_{1.6})$")
    r16 = f18["gw170817_zero_refit_stars"]["1.60_Msun"]["R_km"]
    ax.scatter([10.5, 14.5], [nc["f_peak_soft_kHz"], nc["f_peak_stiff_kHz"]], color="#888888", s=65, marker="s",
               label=r"Synthetic soft / stiff controls ($R_{1.6}=10.5, 14.5$ km)")
    ax.scatter([r16], [pm["f_peak_GW170817_137_137_kHz"]], color="#D55E00", s=95, marker="o", edgecolor="#111111", zorder=5,
               label=rf"NVG-Bridge8 GW170817 ($f_{{\rm peak}}={pm['f_peak_GW170817_137_137_kHz']:.3f}$ kHz)")
    ax.axhline(pm["nu_f_GR_140_kHz_from_F3"], color="#0072B2", ls=":", lw=1.4,
               label=rf"Frontier-3 cold GR $f$-mode $\nu_f^{{\rm GR}}(1.4)={pm['nu_f_GR_140_kHz_from_F3']:.3f}$ kHz")
    ax.set_xlabel(r"Neutron star radius $R_{1.6}\ [\mathrm{km}]$")
    ax.set_ylabel(r"Frequency $[\mathrm{kHz}]$")
    ax.set_title(r"(a) Post-Merger Peak Frequency $f_{\rm peak}$ & Controls")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=6.9, framealpha=0.94)

    # (b) Detector network SNR @ 40 Mpc and SNR=8 horizon
    ax = axes[1]
    d_names = ["aLIGO O4", "aLIGO A#", "ET-D", "CE 40km"]
    snrs = [r["SNR_at_40Mpc_GW170817"] for r in det]
    horizons = [r["detection_horizon_SNR8_Mpc"] for r in det]
    xpos = np.arange(len(det))
    ax.bar(xpos - 0.17, snrs, width=0.33, color="#0072B2", alpha=0.88, label=r"Post-merger SNR at $40\,\mathrm{Mpc}$")
    ax.axhline(1.0, color="#666666", lw=0.9, ls=":")
    ax.set_xticks(xpos)
    ax.set_xticklabels(d_names)
    ax.set_ylabel(r"Post-merger SNR at $40\,\mathrm{Mpc}$", color="#005588")
    ax.set_ylim(0.0, 8.2)
    ax.grid(True, axis="y")
    for i, s_v in enumerate(snrs):
        ax.text(xpos[i] - 0.17, s_v + 0.15, f"{s_v:.2f}", ha="center", fontsize=7.4, color="#004477")

    ax2 = ax.twinx()
    ax2.bar(xpos + 0.17, horizons, width=0.33, color="#009E73", alpha=0.85, label=r"Horizon ($\mathrm{SNR}=8$) [Mpc]")
    ax2.set_ylim(0.0, 41.0)
    ax2.set_ylabel(r"Detection horizon [Mpc]", color="#006644")
    for i, h_v in enumerate(horizons):
        ax2.text(xpos[i] + 0.17, h_v + 0.7, f"{h_v:.1f}", ha="center", fontsize=7.4, color="#005533")
    ax.set_title(r"(b) Next-Generation Post-Merger Reach ($f_{\rm peak} = 2.478$ kHz)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.0, framealpha=0.94)

    _save_fig(fig, "fig3_postmerger_fpeak_and_et_ce_horizon")


def make_fig4(f20: dict[str, Any]) -> None:
    bench = f20["benchmarks"]
    ranked = f20["z120_ranked_synthesis_reactions"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)

    # (a) Z=120 excitation curves vs Og294 & zero-shell control
    ax = axes[0]
    styles = [
        ("#009E73", "o-", r"$^{50}\mathrm{Ti}+{}^{249}\mathrm{Cf} \to {}^{299}120^*$" + f" ({ranked[0]['peak_sigma_opt_fb']:.1f} fb)"),
        ("#0072B2", "s-", r"$^{50}\mathrm{Ti}+{}^{252}\mathrm{Cf} \to {}^{302}120^*$" + f" ({ranked[1]['peak_sigma_opt_fb']:.1f} fb)"),
        ("#D55E00", "^-", r"$^{54}\mathrm{Cr}+{}^{248}\mathrm{Cm} \to {}^{302}120^*$" + f" ({ranked[2]['peak_sigma_opt_fb']:.2f} fb)"),
        ("#CC79A7", "v-", r"$^{58}\mathrm{Fe}+{}^{244}\mathrm{Pu} \to {}^{302}120^*$" + f" ({ranked[3]['peak_sigma_opt_fb']:.3f} fb)"),
    ]
    for r, (col, fmt, lbl) in zip(ranked, styles):
        es = [c["E_star_MeV"] for c in r["excitation_curve"]]
        s4 = [max(1.0e-5, c["sigma_4n_fb"]) for c in r["excitation_curve"]]
        ax.plot(es, s4, fmt, color=col, lw=1.9, ms=4.3, label=lbl)

    og = bench["Og294_48Ca_249Cf"]
    og_es = [c["E_star_MeV"] for c in og["excitation_curve"]]
    og_3n = [max(1.0e-5, c["sigma_3n_fb"]) for c in og["excitation_curve"]]
    ax.plot(og_es, og_3n, "k--", lw=1.5, label=r"Calib: $^{48}\mathrm{Ca}+{}^{249}\mathrm{Cf}\to {}^{294}\mathrm{Og}+3n$ (500 fb)")

    ldm = bench["Z120_no_shell_LDM_negative_control"]
    ldm_es = [c["E_star_MeV"] for c in ldm["excitation_curve"]]
    ldm_4n = [max(1.0e-5, c["sigma_4n_fb"]) for c in ldm["excitation_curve"]]
    ax.plot(ldm_es, ldm_4n, ":", color="#666666", lw=1.4,
            label=rf"LDM zero-shell ctrl ($-4.15$ dec. collapse)")

    ax.set_yscale("log")
    ax.set_xlim(24.0, 54.0)
    ax.set_ylim(1.0e-4, 3.0e3)
    ax.set_xlabel(r"Compound-nucleus excitation energy $E^*\ [\mathrm{MeV}]$")
    ax.set_ylabel(r"Evaporation-residue cross section $\sigma_{\rm ER}\ [\mathrm{fb}]$")
    ax.set_title(r"(a) Zero-Refit $Z=120$ ($4n$) Excitation Functions")
    ax.grid(True, which="both")
    ax.legend(loc="lower right", fontsize=6.4, framealpha=0.94)

    # (b) Ranked beam time days/event at 1 pmuA vs 6 pmuA
    ax = axes[1]
    r_show = ranked[:3]
    labels = [r"50Ti+249Cf" + "\n" + rf"($E_{{\rm lab}}={r_show[0]['optimal_E_lab_MeV']:.1f}$ MeV)",
              r"50Ti+252Cf" + "\n" + rf"($E_{{\rm lab}}={r_show[1]['optimal_E_lab_MeV']:.1f}$ MeV)",
              r"54Cr+248Cm" + "\n" + rf"($E_{{\rm lab}}={r_show[2]['optimal_E_lab_MeV']:.1f}$ MeV)"]
    d1 = [r["days_per_event_1pmuA"] for r in r_show]
    d6 = [r["days_per_event_6pmuA_SHE_upgrade"] for r in r_show]
    xp = np.arange(len(r_show))
    ax.bar(xp - 0.17, d1, width=0.33, color="#0072B2", alpha=0.88, label=r"$1\ \mathrm{p}\mu\mathrm{A}$ baseline beam")
    ax.bar(xp + 0.17, d6, width=0.33, color="#009E73", alpha=0.88, label=r"$6\ \mathrm{p}\mu\mathrm{A}$ SHE Factory upgrade")
    ax.set_yscale("log")
    ax.set_ylim(1.0, 8.0e3)
    ax.set_xticks(xp)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel(r"Expected beam time per event [days]")
    ax.set_title(r"(b) Synthesis Luminosity Forecast ($0.3\,\mathrm{mg/cm}^2$ Target)")
    ax.grid(True, axis="y")
    for i, (v1, v6) in enumerate(zip(d1, d6)):
        ax.text(xp[i] - 0.17, v1 * 1.25, f"{v1:.1f} d", ha="center", fontsize=7.2, color="#004477")
        ax.text(xp[i] + 0.17, v6 * 1.25, f"{v6:.1f} d", ha="center", fontsize=7.2, color="#005533")
    ax.legend(loc="upper left", fontsize=7.2, framealpha=0.94)

    _save_fig(fig, "fig4_z120_excitation_functions_and_beamtime")


def main() -> int:
    _configure_style()
    f17 = json.loads(F17_PATH.read_text(encoding="utf-8"))
    f18 = json.loads(F18_PATH.read_text(encoding="utf-8"))
    f20 = json.loads(F20_PATH.read_text(encoding="utf-8"))
    make_fig1(f17)
    make_fig2(f18)
    make_fig3(f18)
    make_fig4(f20)
    print(f"Generated 4 figure pairs in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
