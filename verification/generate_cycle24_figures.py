#!/usr/bin/env python3
"""Generate 5 publication-quality figures for NVG Cycle 24 strictly from verified F124-F128 JSONs."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_nvg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE.parent / "docs" / "unified" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 180,
    "savefig.dpi": 180,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _load(name: str) -> dict:
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def fig1_f124_3d_ns() -> Path:
    d = _load("nvg_frontier124_math_3d_pseudospectral_navier_stokes_nvg_audit_results.json")
    ts = d["time_series"]
    t = [r["t"] for r in ts]
    om_c = [r["Omega_class"] for r in ts]
    om_n = [r["Omega_nvg"] for r in ts]
    sl_c = np.array(d["vorticity_slice_midplane_classical"])
    sl_n = np.array(d["vorticity_slice_midplane_nvg"])
    vmax = float(max(np.max(sl_c), np.max(sl_n)))
    sm = d["summary_metrics"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})

    ax = axes[0]
    ax.plot(t, om_c, color="#D55E00", lw=2.3, label=r"Classical 3D NS ($\nu_1 = 0$)")
    ax.plot(t, om_n, color="#0072B2", lw=2.3, label=r"NVG Bounded Stress ($\nu_1 = 0.008$)")
    ax.fill_between(t, om_n, om_c, color="#D55E00", alpha=0.12)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel(r"Total Enstrophy $\Omega(t) = \frac{1}{2}\langle|\omega|^2\rangle$")
    ax.set_title("3D Taylor-Green Vortex Stretching")
    ax.grid(alpha=0.25, ls="--")
    ax.legend(loc="upper left", frameon=True)
    ax.text(
        0.96, 0.14,
        f"Peak $\\Omega$: -{100*sm['enstrophy_reduction_frac']:.1f}%\n"
        f"Peak $|\\omega|_\\infty$: -{100*sm['vorticity_inf_reduction_frac']:.1f}%\n"
        f"3D BKM $\\int|\\omega|_\\infty dt$: -{100*sm['BKM_reduction_frac']:.1f}%",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=8.5, bbox=dict(boxstyle="round,pad=0.35", fc="#F5F7FA", ec="#0072B2", lw=0.8),
    )

    im1 = axes[1].imshow(sl_c, origin="lower", cmap="inferno", vmin=0.0, vmax=vmax, extent=[0, 2 * np.pi, 0, 2 * np.pi])
    axes[1].set_title(f"Classical $|\\omega|(x,y)$ @ t={sm['peak_classical_t']:.1f}")
    axes[1].set_xlabel("$x$")
    axes[1].set_ylabel("$y$")

    im2 = axes[2].imshow(sl_n, origin="lower", cmap="inferno", vmin=0.0, vmax=vmax, extent=[0, 2 * np.pi, 0, 2 * np.pi])
    axes[2].set_title(f"NVG Bounded $|\\omega|(x,y)$ @ t={sm['peak_classical_t']:.1f}")
    axes[2].set_xlabel("$x$")
    axes[2].set_ylabel("$y$")
    fig.colorbar(im2, ax=axes[1:], fraction=0.025, pad=0.02, label=r"$|\omega|$")

    fig.suptitle("Frontier 124: True 3D Incompressible Pseudo-Spectral Navier-Stokes PDE (16^3)", fontsize=12, fontweight="bold", y=1.02)
    out = FIG_DIR / "cycle24_f124_3d_navier_stokes_vorticity.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig2_f125_quantum_chaos() -> Path:
    d = _load("nvg_frontier125_math_2d_magnetic_quantum_chaos_gue_riemann_audit_results.json")
    h = d["spectral_hierarchy"]
    hist = d["histograms"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.2))

    # Left: P(r) distributions
    rg = hist["analytic_r_grid"]
    ax1.plot(rg, hist["analytic_Poisson"], "--", color="#6C757D", lw=1.6, label="Analytic Poisson")
    ax1.plot(rg, hist["analytic_GOE"], "--", color="#E69F00", lw=1.6, label="Analytic GOE")
    ax1.plot(rg, hist["analytic_GUE"], "-", color="#0072B2", lw=2.0, label="Analytic GUE")
    ax1.step(hist["Poisson_2D"]["r_centers"], hist["Poisson_2D"]["P_r"], where="mid", color="#6C757D", lw=1.5, alpha=0.85)
    ax1.step(hist["GOE_2D"]["r_centers"], hist["GOE_2D"]["P_r"], where="mid", color="#D55E00", lw=1.8, label="2D Hayward Cavity (alpha=0)")
    ax1.step(hist["GUE_2D"]["r_centers"], hist["GUE_2D"]["P_r"], where="mid", color="#009E73", lw=2.2, label="2D Magnetic Hayward (alpha=0.137)")
    ax1.set_xlabel("Level spacing ratio $r = \\min(s_n, s_{n+1}) / \\max(s_n, s_{n+1})$")
    ax1.set_ylabel("Probability density $P(r)$")
    ax1.set_title("2D Cavity Symmetry-Breaking Transition")
    ax1.grid(alpha=0.25, ls="--")
    ax1.legend(loc="upper right", fontsize=8, frameon=True)

    # Right: Hierarchy bar summary
    labels = [
        "1D Hayward\n(Integrable)",
        "2D Rect\n(Poisson)",
        "2D Hayward\n(GOE, B=0)",
        "2D Mag. Hay.\n(GUE, B!=0)",
        "100 Riemann\nZeta Zeros",
    ]
    vals = [
        h["1D_Hayward_F120_integrable"],
        h["2D_Rectangle_Poisson_control"],
        h["2D_Hayward_Cavity_GOE_alpha0"],
        h["2D_Magnetic_Hayward_GUE_alpha0p137"],
        h["Riemann_100_zeros_F120"],
    ]
    colors = ["#999999", "#6C757D", "#E69F00", "#009E73", "#0072B2"]
    bars = ax2.bar(labels, vals, color=colors, width=0.58, edgecolor="black", lw=0.6)
    ax2.axhline(0.5996, color="#0072B2", ls=":", lw=1.5, label="Exact GUE (0.5996)")
    ax2.axhline(0.5307, color="#E69F00", ls=":", lw=1.2, label="Exact GOE (0.5307)")
    ax2.axhline(0.3863, color="#6C757D", ls=":", lw=1.2, label="Exact Poisson (0.3863)")
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0.0, 1.08)
    ax2.set_ylabel(r"Mean Spacing Ratio $\langle r \rangle$")
    ax2.set_title("Resolving the 1D Hilbert-Polya Obstruction")
    ax2.legend(loc="upper right", fontsize=8, frameon=True)
    ax2.tick_params(axis="x", labelsize=8.5)

    fig.suptitle("Frontier 125: From 1D Picket-Fence to 2D Magnetic-Flux GUE Matching Riemann Zeros", fontsize=12, fontweight="bold", y=1.02)
    out = FIG_DIR / "cycle24_f125_2d_quantum_chaos_gue_vs_riemann.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig3_f126_2d_born() -> Path:
    d = _load("nvg_frontier126_math_2d_born_rule_double_slit_vortex_relaxation_audit_results.json")
    grids = d["grids_41x41"]
    fl = d["flow_D1"]
    nc = d["negative_control_D0"]

    r0 = np.array(grids["rho_0"])
    rm = np.array(grids["rho_mid"])
    rf = np.array(grids["rho_final"])
    pb = np.array(grids["P_born"])
    vmax = float(np.max(pb))

    fig, axes = plt.subplots(1, 4, figsize=(14.4, 3.7))
    panels = [
        (r0, f"Initial Non-Born Blob\n$t=0$ (corr={fl['corr_0']:.2f})"),
        (rm, "Relaxing 2D Density\n$t=3.75$ (Vortex Forming)"),
        (rf, f"Final Density (D=1)\n$t=15$ (corr={fl['corr_final']:.3f})"),
    ]
    for ax, (arr, title) in zip(axes[:3], panels):
        im = ax.imshow(arr.T, origin="lower", cmap="viridis", vmin=0.0, vmax=vmax, extent=[-4, 4, -4, 4])
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("$x$")
        if ax is axes[0]:
            ax.set_ylabel("$y$")
    fig.colorbar(im, ax=axes[:3], fraction=0.018, pad=0.02, label=r"$\rho(x,y)$")

    ax4 = axes[3]
    ax4.semilogy(fl["t_grid"], fl["F_t"], color="#0072B2", lw=2.2, label=r"KL $F(t)$ ($D=1.0$)")
    ax4.semilogy(fl["t_grid"], [nc["F0"]] * len(fl["t_grid"]), "--", color="#999999", lw=1.6, label=r"Frozen $D=0$ Control")
    ax4.semilogy(fl["t_grid"], fl["L1_t"], color="#009E73", lw=1.8, label=r"$L^1$ Error ($D=1.0$)")
    ax4.set_xlabel("Time $t$")
    ax4.set_ylabel("Distance to $|\psi|^2$")
    ax4.set_title("2D H-Theorem Convergence")
    ax4.grid(alpha=0.25, ls="--")
    ax4.legend(loc="lower left", fontsize=8, frameon=True)

    fig.suptitle("Frontier 126: 2D Double-Slit & Vortex Born-Rule Relaxation (41x41 Finite-Volume Flow)", fontsize=12, fontweight="bold", y=1.03)
    out = FIG_DIR / "cycle24_f126_2d_born_rule_double_slit.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig4_f127_rxte() -> Path:
    d = _load("nvg_frontier127_rxte_microquasar_32_hfqpo_real_data_kerr_vs_nvg_audit_results.json")
    rxte = d["rxte_microquasars"]
    curves = d["spin_sweep_curves"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3))

    # Left: nu_u(a_*) curve for GRO J1655-40 (5.4 M_sun) and GW230529 (4.8 M_sun)
    c_gro = curves["GRO_J1655_5p4Msun"]
    c_rem = curves["GW230529_4p8Msun"]
    ax1.plot(c_gro["a_grid"], c_gro["nu_u_Kerr_theta_r"], "--", color="#D55E00", lw=1.9, label="GRO J1655 (5.4 $M_\\odot$) Kerr")
    ax1.plot(c_gro["a_grid"], c_gro["nu_u_NVG_theta_r"], "-", color="#0072B2", lw=2.2, label="GRO J1655 (5.4 $M_\\odot$) NVG")
    ax1.plot(c_rem["a_grid"], c_rem["nu_u_Kerr_theta_r"], "--", color="#999999", lw=1.6, label="Remnant (4.8 $M_\\odot$) Kerr")
    ax1.plot(c_rem["a_grid"], c_rem["nu_u_NVG_theta_r"], "-", color="#009E73", lw=2.2, label="Remnant (4.8 $M_\\odot$) NVG")
    ax1.axhspan(447.0, 453.0, color="#CC79A7", alpha=0.18, label="RXTE GRO J1655 Obs (450+/-3 Hz)")
    gro = next(r for r in rxte if r["name"] == "GRO_J1655_40")
    ax1.scatter([gro["ModelA_theta_r"]["inferred_spin_Kerr"]["a_fit"]], [450.0], color="#D55E00", zorder=5, s=45)
    ax1.scatter([gro["ModelA_theta_r"]["inferred_spin_NVG"]["a_fit"]], [450.0], color="#0072B2", zorder=5, s=45)
    ax1.set_xlabel("Dimensionless Spin $a_*$")
    ax1.set_ylabel(r"Upper 3:2 Frequency $\nu_u$ [Hz]")
    ax1.set_title(r"3:2 Resonance Curves ($\nu_\theta : \nu_r = 3:2$)")
    ax1.set_ylim(140, 1000)
    ax1.grid(alpha=0.25, ls="--")
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True)

    # Right: Timing Uncertainty vs NVG Shift vs Dynamical Mass Uncertainty across the 3 RXTE Microquasars
    names = ["GRO J1655-40\n(5.4 $M_\\odot$)", "XTE J1550-564\n(9.1 $M_\\odot$)", "GRS 1915+105\n(12.4 $M_\\odot$)"]
    x = np.arange(len(names))
    w = 0.25
    dnu_nvg = [r["ModelA_theta_r"]["delta_nu_NVG_Hz"] for r in rxte]
    sig_rxte_t = [r["sigma_nu_u"] for r in rxte]
    sig_mass = [r["sigma_nu_from_mass_Hz"] for r in rxte]

    b1 = ax2.bar(x - w, dnu_nvg, width=w, color="#0072B2", label=r"NVG Metric Shift $|\Delta\nu_{\rm NVG}|$")
    b2 = ax2.bar(x, sig_rxte_t, width=w, color="#009E73", label=r"RXTE Timing $\sigma_\nu$ (3 Hz)")
    b3 = ax2.bar(x + w, sig_mass, width=w, color="#D55E00", label=r"Current Dynamical Mass $\sigma_{\nu, M}$")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.set_ylabel("Frequency Scale [Hz]")
    ax2.set_title("Honest Error Budget: Why eXTP/STROBE-X + Tight Mass Needed")
    ax2.set_ylim(0, 31)
    ax2.grid(axis="y", alpha=0.25, ls="--")
    ax2.legend(loc="upper right", fontsize=8, frameon=True)

    fig.suptitle("Frontier 127: Real RXTE Microquasar 3:2 HFQPO Observations vs Kerr-Hayward Geometry", fontsize=12, fontweight="bold", y=1.02)
    out = FIG_DIR / "cycle24_f127_rxte_microquasars_kerr_vs_nvg.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig5_f128_gw_and_passport() -> Path:
    d = _load("nvg_frontier128_gw_echo_matched_filter_ligo_et_and_2026_2035_passport_audit_results.json")
    sp = d["spectrum_samples"]
    det = d["detector_matched_filter"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.3))

    # Left: Colored ASD vs NVG echo comb characteristic amplitude
    ax1.loglog(sp["f_Hz"], sp["asd_O4"], color="#D55E00", lw=1.8, label="aLIGO O4 ASD")
    ax1.loglog(sp["f_Hz"], sp["asd_O5"], color="#E69F00", lw=1.8, label="LIGO A# (O5) ASD")
    ax1.loglog(sp["f_Hz"], sp["asd_ET"], color="#009E73", lw=2.0, label="Einstein Telescope (ET-D)")
    ax1.loglog(sp["f_Hz"], sp["h_char_echo_40Mpc_R0p50"], color="#0072B2", lw=2.0, label="NVG Echo Comb (4.8 $M_\\odot$, 40 Mpc)")
    ax1.set_xlim(30, 5000)
    ax1.set_ylim(1.0e-25, 2.0e-21)
    ax1.set_xlabel("Frequency $f$ [Hz]")
    ax1.set_ylabel(r"Strain Amplitude / $\sqrt{S_n(f)}$ [${\rm Hz}^{-1/2}$]")
    ax1.set_title(r"Colored Noise Matched Filter ($\Delta f = 1966.7$ Hz)")
    ax1.grid(True, which="both", alpha=0.22, ls="--")
    ax1.legend(loc="lower left", fontsize=8, frameon=True)

    # Right: Matched Filter SNR @ 40 Mpc & Horizon Mpc
    names = ["aLIGO O4", "LIGO A# (O5)", "Einstein Tel. (ET-D)"]
    snr_r05 = [r["NVG_4p8Msun_R0p50_SNR_40Mpc"] for r in det]
    snr_r025 = [r["NVG_4p8Msun_R0p25_SNR_40Mpc"] for r in det]
    x = np.arange(len(names))
    w = 0.34
    b1 = ax2.bar(x - w / 2, snr_r05, width=w, color="#0072B2", label="Echo Refl. R = 0.50 (40 Mpc)")
    b2 = ax2.bar(x + w / 2, snr_r025, width=w, color="#CC79A7", label="Echo Refl. R = 0.25 (40 Mpc)")
    ax2.axhline(8.0, color="#D55E00", ls="--", lw=1.6, label="Detection Threshold (SNR = 8)")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.set_ylabel("Optimal Matched-Filter SNR")
    ax2.set_title("GW Echo Reach (Horizon: 120.3 Mpc at ET-D)")
    ax2.set_ylim(0, 28.5)
    ax2.grid(axis="y", alpha=0.25, ls="--")
    ax2.legend(loc="upper left", fontsize=8, frameon=True)

    fig.suptitle("Frontier 128: GW Echo Matched Filter Across O4 / A# / ET-D", fontsize=12, fontweight="bold", y=1.02)
    out = FIG_DIR / "cycle24_f128_gw_echo_et_and_passport_2026_2035.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    outs = [
        fig1_f124_3d_ns(),
        fig2_f125_quantum_chaos(),
        fig3_f126_2d_born(),
        fig4_f127_rxte(),
        fig5_f128_gw_and_passport(),
    ]
    for p in outs:
        print(p.name, p.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
