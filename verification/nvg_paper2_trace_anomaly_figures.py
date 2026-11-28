#!/usr/bin/env python3
"""Generate 4 publication-grade vector PDF + 300-DPI PNG figures for Paper 2 (Bridge 10).

Reads verified ``verification/nvg_unified_trace_anomaly_dilaton_results.json`` and writes
outputs to ``preprints/figures_paper2_trace_anomaly/``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

for _blas_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle, Wedge
import numpy as np

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_DIR = ROOT / "preprints" / "figures_paper2_trace_anomaly"
B10_PATH = HERE / "nvg_unified_trace_anomaly_dilaton_results.json"

N0_REF = 0.160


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


RMF_STYLE = {
    "NL3": ("#D55E00", "--"),
    "FSUGold": ("#E69F00", "-."),
    "IU-FSU": ("#009E73", ":"),
    "FSUGold2": ("#CC79A7", (0, (4, 1.5, 1, 1.5))),
    "FSUGarnet": ("#56B4E9", (0, (3, 1, 1, 1, 1, 1))),
}


def make_fig1(d: dict[str, Any]) -> None:
    tac = d["trace_anomaly_and_conformality"]
    nvg_c = tac["winner_conformality_curve"]
    rmf_c = tac["rmf_conformality_curves"]
    h2h = {r["model"]: r for r in tac["head_to_head_6_models"]}
    decomp = tac["winner_decomposition_profile"]

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.2), constrained_layout=True)

    # (a) Trace Anomaly Delta = 1/3 - P/eps vs n_B/n0
    ax = axes[0, 0]
    xn = np.array([r["n_fm3"] / N0_REF for r in nvg_c])
    yd = np.array([r["Delta"] for r in nvg_c])
    ax.axhline(0.0, color="0.25", lw=1.0, ls="--", label=r"Conformal boundary $\Delta = 0$")
    ax.axhspan(-0.26, 0.0, color="#D55E00", alpha=0.05)
    ax.plot(xn, yd, color="#0072B2", lw=2.4, label="NVG-Bridge8 (zero refit)")
    nvg_h = h2h["NVG-Bridge8"]
    ax.scatter([nvg_h["n_c_Mmax_fm3"] / N0_REF], [nvg_h["Delta_Mmax"]], s=95, marker="*", color="#0072B2", edgecolor="k", zorder=7)
    ax.scatter([nvg_h["n_c_1_4_fm3"] / N0_REF], [nvg_h["Delta_1_4"]], s=42, marker="o", color="#0072B2", edgecolor="k", zorder=6)
    ax.annotate(
        f"$M_{{\\max}}$ ($\\Delta={nvg_h['Delta_Mmax']:+.3f}$)",
        xy=(nvg_h["n_c_Mmax_fm3"] / N0_REF, nvg_h["Delta_Mmax"]),
        xytext=(6.2, 0.12),
        fontsize=7.7,
        color="#0072B2",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", lw=0.9, color="#0072B2"),
    )
    for nm, (col, ls) in RMF_STYLE.items():
        rc = rmf_c[nm]
        xr = np.array([r["n_fm3"] / N0_REF for r in rc])
        yr = np.array([r["Delta"] for r in rc])
        ax.plot(xr, yr, color=col, lw=1.5, ls=ls, label=nm)
        rh = h2h[nm]
        ax.scatter([rh["n_c_Mmax_fm3"] / N0_REF], [rh["Delta_Mmax"]], s=38, marker="D", color=col, edgecolor="k", zorder=5)
    ax.set_xlim(0.4, 10.5)
    ax.set_ylim(-0.24, 0.36)
    ax.set_xlabel(r"Normalized baryon density $n_B / n_0$")
    ax.set_ylabel(r"Normalized trace anomaly $\Delta = \frac{1}{3} - \frac{P}{\varepsilon}$")
    ax.set_title(r"(a) QCD Trace Anomaly vs. Fujimoto–Fukushima–McLerran Bound")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.0, ncol=2, framealpha=0.92)

    # (b) Speed of Sound c_s^2 vs n_B/n0
    ax = axes[0, 1]
    yc = np.array([r["cs2"] for r in nvg_c])
    ax.axhline(1.0 / 3.0, color="0.3", lw=1.0, ls=":", label=r"Conformal limit $c_s^2 = 1/3$")
    ax.plot(xn, yc, color="#0072B2", lw=2.4, label=f"NVG-Bridge8 (peak {nvg_h['peak_cs2']:.3f})")
    ax.scatter([nvg_h["n_c_Mmax_fm3"] / N0_REF], [nvg_h["cs2_Mmax"]], s=95, marker="*", color="#0072B2", edgecolor="k", zorder=7)
    for nm, (col, ls) in RMF_STYLE.items():
        rc = rmf_c[nm]
        xr = np.array([r["n_fm3"] / N0_REF for r in rc])
        yr = np.array([r["cs2"] for r in rc])
        ax.plot(xr, yr, color=col, lw=1.5, ls=ls, label=nm)
        rh = h2h[nm]
        ax.scatter([rh["n_c_Mmax_fm3"] / N0_REF], [rh["cs2_Mmax"]], s=38, marker="D", color=col, edgecolor="k", zorder=5)
    ax.set_xlim(0.4, 11.5)
    ax.set_ylim(0.0, 0.94)
    ax.set_xlabel(r"Normalized baryon density $n_B / n_0$")
    ax.set_ylabel(r"Squared speed of sound $c_s^2 = \mathrm{d}P/\mathrm{d}\varepsilon$")
    ax.set_title(r"(b) Non-Monotonic Speed-of-Sound Bump & Conformal Relaxation")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=7.1, ncol=2, framealpha=0.92)

    # (c) Annala et al. (2023) (Delta, Delta') plane & d_c < 0.2 circle
    ax = axes[1, 0]
    wedge = Wedge((0.0, 0.0), 0.20, 0.0, 360.0, facecolor="#009E73", alpha=0.14, edgecolor="#009E73", lw=1.3, ls="--", label=r"Annala et al. (2023) $d_c < 0.20$")
    ax.add_patch(wedge)
    ax.axhline(0.0, color="0.4", lw=0.8, ls=":")
    ax.axvline(0.0, color="0.4", lw=0.8, ls=":")

    sub_n = [r for r in nvg_c if nvg_h["n_c_1_4_fm3"] - 0.02 <= r["n_fm3"] <= nvg_h["n_c_Mmax_fm3"] + 0.01]
    ax.plot([r["Delta"] for r in sub_n], [r["Delta_prime"] for r in sub_n], color="#0072B2", lw=2.5, label=f"NVG-Bridge8 ($d_c={nvg_h['d_c_Mmax']:.3f}$)")
    ax.scatter([nvg_h["Delta_Mmax"]], [nvg_h["Delta_prime_Mmax"]], s=105, marker="*", color="#0072B2", edgecolor="k", zorder=7)
    for nm, (col, ls) in RMF_STYLE.items():
        rh = h2h[nm]
        sub_r = [r for r in rmf_c[nm] if rh["n_c_1_4_fm3"] - 0.02 <= r["n_fm3"] <= rh["n_c_Mmax_fm3"] + 0.01]
        ax.plot([r["Delta"] for r in sub_r], [r["Delta_prime"] for r in sub_r], color=col, lw=1.5, ls=ls, label=f"{nm} ($d_c={rh['d_c_Mmax']:.3f}$)")
        ax.scatter([rh["Delta_Mmax"]], [rh["Delta_prime_Mmax"]], s=42, marker="D", color=col, edgecolor="k", zorder=6)
    ax.text(0.01, -0.045, "Near-conformal\n($d_c < 0.2$)", color="#007050", fontsize=7.6, ha="center", fontweight="bold")
    ax.set_xlim(-0.22, 0.26)
    ax.set_ylim(-0.34, 0.05)
    ax.set_xlabel(r"Trace anomaly $\Delta = \frac{1}{3} - \frac{P}{\varepsilon}$")
    ax.set_ylabel(r"Logarithmic slope $\Delta' = \mathrm{d}\Delta/\mathrm{d}\ln\varepsilon$")
    ax.set_title(r"(c) Annala Conformality Plane ($1.4\,M_\odot \to M_{\max}$, No Free Quarks)")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=6.7, framealpha=0.94)

    # (d) Exact Sector-by-Sector Trace Decomposition
    ax = axes[1, 1]
    rows_d = [r for r in decomp if r["n_over_n0"] <= 10.5]
    xd = np.array([r["n_over_n0"] for r in rows_d])
    eps_d = np.array([r["eps_MeV_fm3"] for r in rows_d])
    t_kin = np.array([r["theta_kin_MeV_fm3"] for r in rows_d]) / (3.0 * eps_d)
    t_ch = np.array([r["theta_ch_MeV_fm3"] for r in rows_d]) / (3.0 * eps_d)
    t_v2 = np.array([r["theta_vec2_MeV_fm3"] for r in rows_d]) / (3.0 * eps_d)
    t_w = np.array([r["theta_W_MeV_fm3"] for r in rows_d]) / (3.0 * eps_d)
    t_tot = np.array([r["theta_exact_MeV_fm3"] for r in rows_d]) / (3.0 * eps_d)
    ax.plot(xd, t_tot, color="k", lw=2.3, label=r"Total $\Delta = \Theta^\mu_\mu/(3\varepsilon)$")
    ax.plot(xd, t_kin, color="#0072B2", lw=1.8, ls="--", label=r"Fermion mass $\Theta_{\rm kin}/(3\varepsilon)$")
    ax.plot(xd, t_ch, color="#009E73", lw=1.8, ls="-.", label=r"Chiral potential $4U_{\rm ch}/(3\varepsilon)$")
    ax.plot(xd, t_v2, color="#D55E00", lw=1.8, ls=":", label=r"Vector mass $\Theta_{\rm vec,2}/(3\varepsilon)$")
    ax.plot(xd, t_w, color="#CC79A7", lw=1.6, label=r"Dilaton $4U_W/(3\varepsilon)$ & $\Theta_{\rm vec,4}\equiv 0$")
    ax.axhline(0.0, color="0.4", lw=0.8)
    ax.axvline(nvg_h["n_c_Mmax_fm3"] / N0_REF, color="0.35", lw=0.9, ls="--")
    ax.text(nvg_h["n_c_Mmax_fm3"] / N0_REF - 0.14, 0.24, r"$n_c(M_{\max})$", fontsize=7.6, color="0.3", ha="right")
    ax.text(
        0.97, 0.05,
        f"Max identity err: {tac['max_trace_identity_rel']:.1e}\n$\\Theta_{{\\rm vec,4}} \\equiv \\Theta_{{\\omega\\rho}} \\equiv 0$",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.25", fc="w", alpha=0.90),
    )
    ax.set_xlim(0.4, 10.2)
    ax.set_ylim(-0.22, 0.36)
    ax.set_xlabel(r"Normalized baryon density $n_B / n_0$")
    ax.set_ylabel(r"Sector contribution $\Theta_i / (3\varepsilon)$")
    ax.set_title(r"(d) Exact Covariant Trace-Anomaly Decomposition")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.1, framealpha=0.92)

    _save_fig(fig, "fig1_trace_anomaly_and_conformality_scorecard")


def make_fig2(d: dict[str, Any]) -> None:
    tac = d["trace_anomaly_and_conformality"]
    decomp = [r for r in tac["winner_decomposition_profile"] if r["n_over_n0"] <= 10.2]
    st_ctrl = d["stueckelberg_decoupling_and_negative_control"]
    ms = d["migdal_shifman_ym_dilaton_audit"]
    nvg_h = tac["head_to_head_6_models"][0]

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.2), constrained_layout=True)

    # (a) Dual Order Parameters M*/M_N vs W/W0
    ax = axes[0, 0]
    xd = np.array([r["n_over_n0"] for r in decomp])
    m_rat = np.array([r["M_eff_over_M_N"] for r in decomp])
    w_rat = np.array([r["W_over_W0"] for r in decomp])
    ax.plot(xd, m_rat, color="#0072B2", lw=2.4, label=r"Chiral effective mass $M_{\rm eff}/M_N$")
    ax.plot(xd, w_rat, color="#D55E00", lw=2.3, ls="--", label=r"Gluon/dilaton condensate $W/W_0$")
    ax.axvline(nvg_h["n_c_Mmax_fm3"] / N0_REF, color="0.4", lw=0.9, ls=":")
    ax.text(nvg_h["n_c_Mmax_fm3"] / N0_REF + 0.14, 0.56, r"$n_c(M_{\max})$", fontsize=7.6, color="0.3")
    ax.annotate("83% chiral\nrestoration", xy=(5.9, 0.17), xytext=(6.6, 0.34), fontsize=7.6, color="#0072B2",
                arrowprops=dict(arrowstyle="->", lw=0.85, color="#0072B2"))
    ax.annotate("Gluon gap locked\nwithin 0.14%", xy=(5.9, 1.001), xytext=(3.1, 0.85), fontsize=7.6, color="#D55E00",
                arrowprops=dict(arrowstyle="->", lw=0.85, color="#D55E00"))
    ax.set_xlim(0.4, 10.2)
    ax.set_ylim(0.05, 1.08)
    ax.set_xlabel(r"Normalized baryon density $n_B / n_0$")
    ax.set_ylabel(r"Normalized order parameter")
    ax.set_title(r"(a) Chiral–Gluon Condensate Decoupling (Quarkyonic Window)")
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=7.5, framealpha=0.92)

    # (b) Stueckelberg Force Balance + Negative Control sign reversal
    ax = axes[0, 1]
    f_st = np.array([r["F_stueckelberg_MeV3"] for r in decomp]) / 1.0e9
    f_sc = np.array([r["F_scalar_nucleon_MeV3"] for r in decomp]) / 1.0e9
    ax.plot(xd, f_st, color="#009E73", lw=2.2, label=r"Stueckelberg hardening $+q_\phi^2 W A_0^2$")
    ax.plot(xd, f_sc, color="#D55E00", lw=2.1, ls="--", label=r"Nucleon scalar pull $+g_W n_s$")
    n_lock_r = st_ctrl["n_lock_over_n0"]
    ax.axvline(n_lock_r, color="0.3", lw=1.0, ls=":")
    ax.text(n_lock_r - 0.14, 0.0057, f"$n_{{\\rm lock}}={n_lock_r:.2f}\\,n_0$\n($W=W_0$)", fontsize=7.5, color="0.25", ha="right")
    ax.set_xlim(0.4, 10.2)
    ax.set_xlabel(r"Normalized baryon density $n_B / n_0$")
    ax.set_ylabel(r"Source force in $W$ EOM ($\mathrm{GeV}^3$)")
    ax.set_title(r"(b) Stueckelberg Force Balance vs. Fixed-$m_\omega$ Negative Control")
    ax.grid(True)

    ax_in = ax.inset_axes([0.46, 0.12, 0.50, 0.44])
    ctrl_r = st_ctrl["stueckelberg_on_vs_off_control"]
    xc = [r["n_over_n0"] for r in ctrl_r]
    ax_in.axhline(0.0, color="0.4", lw=0.7)
    ax_in.plot(xc, [r["delta_W_ON_percent"] for r in ctrl_r], "o-", color="#009E73", ms=3.5, lw=1.5, label="Stueckelberg ON")
    ax_in.plot(xc, [r["delta_W_OFF_percent"] for r in ctrl_r], "x--", color="#D55E00", ms=4.0, lw=1.5, label="Fixed $m_\\omega$ (OFF)")
    ax_in.set_xlabel(r"$n_B/n_0$", fontsize=7.0)
    ax_in.set_ylabel(r"$\delta W/W_0$ (%)", fontsize=7.0)
    ax_in.tick_params(labelsize=6.8)
    ax_in.grid(True, alpha=0.25)
    ax_in.legend(loc="lower left", fontsize=6.4, framealpha=0.92)
    ax.legend(loc="upper left", fontsize=7.2, framealpha=0.92)

    # (c) Migdal-Shifman 1-Loop YM Dilaton Effective Mass Gap Hardening
    ax = axes[1, 0]
    ms_cols = ["#D55E00", "#E69F00", "#009E73", "#56B4E9", "#0072B2"]
    for idx, row in enumerate(ms["summary_rows"]):
        ev_str = f"{row['E_vac_quarter_MeV']:.2f}"
        prof = ms["density_profiles"][ev_str]
        xp = np.array([r["n_fm3"] / N0_REF for r in prof])
        yp = np.array([r["m_W_eff_over_m_W_vac"] for r in prof])
        lbl = f"$E_{{\\rm vac}}^{{1/4}}={row['E_vac_quarter_MeV']:.0f}$ MeV ($m_W={row['m_W_vac_MeV']:.0f}$)"
        ax.plot(xp, yp, color=ms_cols[idx], lw=1.9, label=lbl)
    ax.axhline(1.0, color="0.3", lw=0.9, ls="--")
    ax.axvline(nvg_h["n_c_Mmax_fm3"] / N0_REF, color="0.4", lw=0.9, ls=":")
    ax.set_xlim(0.5, 8.1)
    ax.set_xlabel(r"Normalized baryon density $n_B / n_0$")
    ax.set_ylabel(r"Effective dilaton gap $m_W^{\rm eff}(n_B) / m_W^{\rm vac}$")
    ax.set_title(r"(c) 1-Loop YM Migdal–Shifman Dilaton Gap Hardening")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.1, framealpha=0.92)

    # (d) Robustness across E_vac^(1/4) = 250..517 MeV
    ax = axes[1, 1]
    ev_x = np.array([r["E_vac_quarter_MeV"] for r in ms["summary_rows"]])
    mmax_y = np.array([r["M_max_Msun"] for r in ms["summary_rows"]])
    dc_y = np.array([r["d_c_Mmax"] for r in ms["summary_rows"]])
    del_y = np.array([r["Delta_Mmax"] for r in ms["summary_rows"]])
    dw_y = np.array([100.0 * (r["W_over_W0_at_Mmax"] - 1.0) for r in ms["summary_rows"]])

    l1 = ax.plot(ev_x, dc_y, "s-", color="#0072B2", lw=2.0, ms=5.5, label=r"$d_c(M_{\max})$ (Annala $<0.2$)")
    l2 = ax.plot(ev_x, del_y, "o--", color="#009E73", lw=2.0, ms=5.5, label=r"$\Delta(M_{\max}) > 0$ (FFM)")
    ax.axhline(0.20, color="#0072B2", lw=0.9, ls=":")
    ax.axhline(0.0, color="0.35", lw=0.8)
    ax.set_xlabel(r"Yang–Mills vacuum scale $E_{\rm vac}^{1/4}$ (MeV)")
    ax.set_ylabel(r"Conformality observables $\Delta,\ d_c$")
    ax.set_ylim(-0.02, 0.24)
    ax.grid(True)

    ax2 = ax.twinx()
    l3 = ax2.plot(ev_x, dw_y, "D-.", color="#D55E00", lw=1.9, ms=5.0, label=r"$\delta W(M_{\max})/W_0$ (%)")
    ax2.set_ylabel(r"Core condensate hardening $\delta W/W_0$ (%)", color="#D55E00")
    ax2.tick_params(axis="y", labelcolor="#D55E00")
    ax2.set_ylim(0.0, max(dw_y) * 1.25)

    lines = l1 + l2 + l3
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=7.2, framealpha=0.92)
    ax.text(
        0.52, 0.62,
        f"Across SVZ (250) to NVG (517 MeV):\n$M_{{\\max}} = {min(mmax_y):.3f}\\text{{–}}{max(mmax_y):.3f}\\,M_\\odot$",
        transform=ax.transAxes, fontsize=7.5, ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="w", alpha=0.92),
    )
    ax.set_title(r"(d) Stability Across Canonical SVZ to NVG Dilaton Scales")

    _save_fig(fig, "fig2_chiral_gluon_decoupling_and_stueckelberg_lock")


def make_fig3(d: dict[str, Any]) -> None:
    ft = d["finite_t_phase_diagram_and_asymmetry"]
    pg = ft["phase_diagram_grid"]
    ct = ft["contours"]
    lg = ft["liquid_gas_critical_point"]
    th = ft["thermal_axis_mu0"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5), constrained_layout=True)

    # (a) 2D (T, mu_B) Phase Diagram & Stueckelberg Separatrix
    ax = axes[0]
    T_g = np.array(pg["T_MeV"])
    mu_g = np.array(pg["mu_B_MeV"])
    W_pct = 100.0 * (np.array(pg["W_over_W0"]) - 1.0)
    MU, TT = np.meshgrid(mu_g, T_g)
    vmax = max(abs(float(np.min(W_pct))), abs(float(np.max(W_pct))))
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    pcm = ax.pcolormesh(MU, TT, W_pct, cmap="RdBu_r", norm=norm, shading="gouraud", alpha=0.78)
    cbar = fig.colorbar(pcm, ax=ax, pad=0.02, aspect=22)
    cbar.set_label(r"$\delta W/W_0 = 100(W/W_0 - 1)$ (%)", fontsize=8.3)

    # Extract exact non-vacuum separatrix where W transitions from < W0 to >= W0 (ignore numerical noise ~0 in vacuum)
    w_sep_pts = []
    for i, tv in enumerate(T_g):
        row = W_pct[i]
        for j in range(len(mu_g) - 1):
            if row[j] < -1.0e-4 and row[j + 1] >= 0.0:
                frac = -row[j] / (row[j + 1] - row[j])
                w_sep_pts.append((float(mu_g[j] + frac * (mu_g[j + 1] - mu_g[j])), float(tv)))
                break
    ch_l = ct["chiral_crossover_M_half"]
    cf_l = ct["conformal_Delta_zero"]
    ax.plot([p[0] for p in w_sep_pts], [p[1] for p in w_sep_pts], color="k", lw=2.3, label=r"Stueckelberg separatrix $W = W_0$")
    ax.plot([p["mu_B_MeV"] for p in ch_l], [p["T_MeV"] for p in ch_l], color="#0072B2", lw=2.0, ls="--", label=r"Chiral crossover $M_{\rm eff}/M_N = 0.5$")
    ax.plot([p["mu_B_MeV"] for p in cf_l], [p["T_MeV"] for p in cf_l], color="#009E73", lw=2.0, ls="-.", label=r"Conformal contour $\Delta = 0$")
    ax.scatter([lg["mu_B_c_MeV"]], [lg["T_c_MeV"]], s=70, marker="o", color="#E69F00", edgecolor="k", zorder=6, label=f"Liquid–gas CP ($T_c={lg['T_c_MeV']:.1f}$ MeV)")
    ax.annotate("", xy=(1620.0, 17.0), xytext=(930.0, 17.0), arrowprops=dict(arrowstyle="->", lw=2.4, color="#8B0000"))
    ax.text(1275.0, 22.0, "Cold NS core ($T\\approx 0$)", fontsize=7.4, color="#8B0000", ha="center", fontweight="bold")
    ax.text(280.0, 145.0, "Thermal softening\n($W < W_0$)", fontsize=7.8, color="#08306B", ha="center", fontweight="bold")
    ax.text(1360.0, 155.0, "Stueckelberg\nhardening ($W > W_0$)", fontsize=7.8, color="#7F0000", ha="center", fontweight="bold")
    ax.set_xlim(0.0, 1650.0)
    ax.set_ylim(10.0, 230.0)
    ax.set_xlabel(r"Baryon chemical potential $\mu_B$ (MeV)")
    ax.set_ylabel(r"Temperature $T$ (MeV)")
    ax.set_title(r"(a) $(T, \mu_B)$ Phase Map & Gluon-Gap Protection Separatrix")
    ax.legend(loc="lower left", fontsize=6.9, framealpha=0.92)

    # (b) Hot mu_B = 0 Thermal Axis
    ax = axes[1]
    t_nvg = np.array([r["T_MeV"] for r in th["NVG_quartic"]])
    m_nvg = np.array([r["M_eff_over_M_N"] for r in th["NVG_quartic"]])
    d_nvg = np.array([r["Delta"] for r in th["NVG_quartic"]])
    l1 = ax.plot(t_nvg, m_nvg, color="#0072B2", lw=2.2, label=r"$M_{\rm eff}/M_N$ (NVG)")
    l2 = ax.plot(t_nvg, d_nvg, color="#009E73", lw=2.0, ls="--", label=r"$\Delta(T,0)$ (peak @ " + f"{ft['mu0_trace_anomaly_peak_T_MeV']:.0f} MeV)")
    ax.axvline(ft["mu0_chiral_crossover_T_MeV"], color="0.4", lw=0.9, ls=":")
    ax.set_xlim(100.0, 245.0)
    ax.set_ylim(0.0, 1.06)
    ax.set_xlabel(r"Temperature $T$ (MeV) at $\mu_B = 0$ ($A_0 \equiv 0$)")
    ax.set_ylabel(r"Chiral mass $M_{\rm eff}/M_N$ & trace anomaly $\Delta$")
    ax.grid(True)

    ax2 = ax.twinx()
    w_nvg = 100.0 * (np.array([r["W_over_W0"] for r in th["NVG_quartic"]]) - 1.0)
    w_350 = 100.0 * (np.array([r["W_over_W0"] for r in th["MS_Evac_350"]]) - 1.0)
    w_250 = 100.0 * (np.array([r["W_over_W0"] for r in th["MS_Evac_250"]]) - 1.0)
    l3 = ax2.plot(t_nvg, w_nvg, color="#CC79A7", lw=1.7, ls="-.", label=r"$\delta W/W_0$ (NVG quartic)")
    l4 = ax2.plot(t_nvg, w_350, color="#E69F00", lw=1.8, ls=":", label=r"$\delta W/W_0$ (MS $E_{\rm vac}^{1/4}=350$)")
    l5 = ax2.plot(t_nvg, w_250, color="#D55E00", lw=2.1, label=r"$\delta W/W_0$ (MS SVZ 250 MeV)")
    ax2.set_ylabel(r"Thermal gluon softening $\delta W/W_0$ (%)", color="#D55E00")
    ax2.tick_params(axis="y", labelcolor="#D55E00")
    ax2.set_ylim(-5.2, 0.4)

    lines = l1 + l2 + l3 + l4 + l5
    ax.legend(lines, [ln.get_label() for ln in lines], loc="center left", bbox_to_anchor=(0.02, 0.50), fontsize=6.9, framealpha=0.94)
    ax.set_title(r"(b) $\mu_B = 0$ Axis: Chiral Crossover & Thermal $W$ Softening")

    _save_fig(fig, "fig3_phase_diagram_T_muB_asymmetry")


def make_fig4(d: dict[str, Any]) -> None:
    tac = d["trace_anomaly_and_conformality"]
    survs = tac["all_8_survivors_conformality"]
    h2h = tac["head_to_head_6_models"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), constrained_layout=True)

    # (a) All 8 NVG survivors vs 5 RMF models on (Delta(Mmax), d_c(Mmax)) plane
    ax = axes[0]
    rect = Rectangle((0.0, 0.0), 0.12, 0.20, facecolor="#009E73", alpha=0.12, edgecolor="#009E73", lw=1.2, ls="--",
                     label=r"Joint FFM ($\Delta>0$) $\cap$ Annala ($d_c<0.2$)")
    ax.add_patch(rect)
    ax.axvline(0.0, color="0.3", lw=0.9, ls=":")
    ax.axhline(0.20, color="0.3", lw=0.9, ls=":")

    ax.scatter(
        [s["Delta_Mmax"] for s in survs],
        [s["d_c_Mmax"] for s in survs],
        s=52, color="#009E73", edgecolor="k", zorder=5, label=r"NVG 8 survivors (all bounded + $2.1\,M_\odot$)",
    )
    win = next(s for s in survs if s["is_winner"])
    ax.scatter([win["Delta_Mmax"]], [win["d_c_Mmax"]], s=140, marker="*", color="#0072B2", edgecolor="k", zorder=7, label="NVG-Bridge8 Winner")

    offsets = {
        "NL3": (0.012, -0.012),
        "FSUGold": (-0.018, 0.016),
        "IU-FSU": (0.008, -0.016),
        "FSUGold2": (-0.055, 0.024),
        "FSUGarnet": (-0.072, -0.022),
    }
    for r in h2h[1:]:
        nm = r["model"]
        col = RMF_STYLE[nm][0]
        fc = col if r["global_vacuum_bounded_and_unique"] else "white"
        ax.scatter([r["Delta_Mmax"]], [r["d_c_Mmax"]], s=62, marker="D", facecolor=fc, edgecolor=col, lw=1.8, zorder=6)
        dx, dy = offsets[nm]
        tag = f"{nm}" + ("" if r["global_vacuum_bounded_and_unique"] else " (unbnd)")
        ax.text(r["Delta_Mmax"] + dx, r["d_c_Mmax"] + dy, tag, fontsize=7.2, color=col, fontweight="bold")

    ax.set_xlim(-0.21, 0.125)
    ax.set_ylim(0.06, 0.37)
    ax.set_xlabel(r"Central trace anomaly $\Delta(M_{\max})$")
    ax.set_ylabel(r"Annala conformality distance $d_c(M_{\max})$")
    ax.set_title(r"(a) All 8 NVG Survivors vs. 5 Live RMF Comparators")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.0, framealpha=0.93)

    # (b) 6x6 Pass/Fail Structural Matrix
    ax = axes[1]
    col_labels = [
        "Bounded\nVac",
        r"$M_{\max}$" + "\n" + r"$\geq 2.08$",
        r"$\Lambda_{1.4}$" + "\n" + r"$\leq 580$",
        r"FFM" + "\n" + r"$\Delta>0$",
        r"Annala" + "\n" + r"$d_c<0.2$",
        r"Non-mono" + "\n" + r"$c_s^2$",
    ]
    row_labels = [r["model"] for r in h2h]
    mat = np.zeros((len(h2h), 6), dtype=int)
    for i, r in enumerate(h2h):
        mat[i, 0] = 1 if r["global_vacuum_bounded_and_unique"] else 0
        mat[i, 1] = 1 if r["M_max_Msun"] >= 2.08 else 0
        mat[i, 2] = 1 if r["Lambda_1_4"] <= 580.0 else 0
        mat[i, 3] = 1 if r["ffm_delta_positive_in_stable_stars"] else 0
        mat[i, 4] = 1 if r["annala_dc_lt_0_2"] else 0
        mat[i, 5] = 1 if r["non_monotonic_cs2_peak"] else 0

    for i in range(len(h2h)):
        for j in range(6):
            ok = bool(mat[i, j])
            fc = "#D4EFDF" if ok else "#FADBD8"
            tc = "#145A32" if ok else "#78281F"
            txt = "PASS" if ok else "FAIL"
            ax.add_patch(Rectangle((j, len(h2h) - 1 - i), 1.0, 1.0, facecolor=fc, edgecolor="white", lw=1.8))
            ax.text(j + 0.5, len(h2h) - 1 - i + 0.5, txt, ha="center", va="center", fontsize=8.0, fontweight="bold", color=tc)
        score = int(np.sum(mat[i]))
        ax.text(6.15, len(h2h) - 1 - i + 0.5, f"{score}/6", ha="left", va="center", fontsize=8.3,
                fontweight="bold", color="#0072B2" if score == 6 else "0.35")

    ax.set_xlim(0.0, 6.75)
    ax.set_ylim(0.0, len(h2h))
    ax.set_xticks(np.arange(6) + 0.5)
    ax.set_xticklabels(col_labels, fontsize=7.6)
    ax.set_yticks(np.arange(len(h2h)) + 0.5)
    ax.set_yticklabels(list(reversed(row_labels)), fontsize=8.2)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(r"(b) Six-Criterion Structural & Conformality Scorecard")

    _save_fig(fig, "fig4_8survivors_and_head_to_head_matrix")


def main() -> int:
    _configure_style()
    d = json.loads(B10_PATH.read_text(encoding="utf-8"))
    make_fig1(d)
    make_fig2(d)
    make_fig3(d)
    make_fig4(d)
    print(f"Wrote 4 PDF+PNG figure pairs to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
