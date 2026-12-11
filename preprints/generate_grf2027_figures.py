#!/usr/bin/env python3
"""Generate publication-quality vector PDF figures for the GRF Essay from verified JSON & GWTC CSV."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/oleg/Documents/NVG-Research")
VER = ROOT / "verification"
OUT_DIR = ROOT / "preprints" / "figures_grf2027"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ELL_NVG_KM = 2.2016728785467903
G_M_SUN_KM = 1.476625038

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _to_float(s: Optional[str]) -> Optional[float]:
    if s is None or s.strip() == "":
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _load_282_events() -> list[dict[str, float]]:
    csv_path = VER / "data" / "gwtc_events.csv"
    latest: dict[str, dict[str, float]] = {}
    with csv_path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            name = (row.get("commonName") or row.get("id") or "").strip()
            if not name:
                continue
            ver = int(_to_float(row.get("version")) or 0)
            mf = _to_float(row.get("final_mass_source"))
            mtot = _to_float(row.get("total_mass_source"))
            m1 = _to_float(row.get("mass_1_source"))
            m2 = _to_float(row.get("mass_2_source"))
            if mf is None and mtot is not None:
                mf = 0.95 * mtot
            elif mf is None and m1 is not None and m2 is not None:
                mf = 0.95 * (m1 + m2)
            dl = _to_float(row.get("luminosity_distance"))
            if mf is None or mf <= 0.0 or dl is None or dl <= 0.0:
                continue
            prev = latest.get(name)
            if prev is None or ver >= prev["version"]:
                latest[name] = {
                    "name": name,
                    "version": ver,
                    "M_final_Msun": mf,
                    "D_L_Mpc": dl,
                    "ell_over_M": ELL_NVG_KM / (G_M_SUN_KM * mf),
                }
    return list(latest.values())


def make_fig1() -> None:
    events = _load_282_events()
    f132 = json.loads((VER / "nvg_frontier132_real_gwtc_full_catalog_horizonless_echo_census_audit_results.json").read_text())
    f128 = json.loads((VER / "nvg_frontier128_gw_echo_matched_filter_ligo_et_and_2026_2035_passport_audit_results.json").read_text())

    assert len(events) == f132["catalog_summary"]["total_unique_events"] == 282
    horizonless_names = {
        r["name"] for r in f132["low_mass_and_mass_gap_events"] if not r["has_horizon_a0p88"]
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.15), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Exact spin-lifted horizonless threshold: ell/M threshold for a_* = 0.88 is ~0.273 (computed directly)
    r_grid = np.linspace(0.05, 2.5, 2000)
    # Find threshold where min_r (r^2 - 2 r^4/(r^3+2 ell_m^2) + 0.88^2) = 0 -> scan ell_m
    ell_scan = np.linspace(0.15, 0.45, 500)
    a88_thresh = None
    for em in ell_scan:
        m_r = (r_grid ** 3) / (r_grid ** 3 + 2.0 * em * em)
        if np.min(r_grid * r_grid - 2.0 * r_grid * m_r + 0.88 ** 2) > 0.0:
            a88_thresh = float(em)
            break
    assert a88_thresh is not None

    heavy_m, heavy_ell = [], []
    low_horiz_m, low_horiz_ell = [], []
    hl_events = []
    gw150914 = None
    for ev in events:
        mf = ev["M_final_Msun"]
        em = ev["ell_over_M"]
        if ev["name"] == "GW150914":
            gw150914 = ev
        if ev["name"] in horizonless_names:
            hl_events.append(ev)
        elif mf <= 10.0:
            low_horiz_m.append(mf)
            low_horiz_ell.append(em)
        else:
            heavy_m.append(mf)
            heavy_ell.append(em)

    ax1.axhspan(a88_thresh, 0.85, color="#fde8e8", alpha=0.75, zorder=0, label=r"Horizonless core ($a_*=0.88$)")
    ax1.axhspan(0.004, a88_thresh, color="#eef4fa", alpha=0.65, zorder=0, label=r"Classical horizon ($277/277$ BBH)")
    ax1.axhline(a88_thresh, color="#b91c1c", ls="--", lw=1.1, zorder=1)

    m_line = np.logspace(np.log10(2.1), np.log10(220.0), 200)
    ax1.plot(m_line, (ELL_NVG_KM / G_M_SUN_KM) / m_line, color="#94a3b8", lw=0.9, ls=":", zorder=1)

    ax1.scatter(heavy_m, heavy_ell, s=18, color="#1d4ed8", alpha=0.72, edgecolors="none", zorder=3, label="Heavy BBH (277)")
    ax1.scatter(low_horiz_m, low_horiz_ell, s=36, marker="s", color="#0f766e", zorder=4, label="Low-mass w/ horizon (2)")
    hl_m = [e["M_final_Msun"] for e in hl_events]
    hl_ell = [e["ell_over_M"] for e in hl_events]
    ax1.scatter(hl_m, hl_ell, s=54, marker="D", color="#dc2626", edgecolors="#7f1d1d", linewidths=0.7, zorder=5, label="Horizonless echo window (3)")

    if gw150914 is not None:
        ax1.scatter([gw150914["M_final_Msun"]], [gw150914["ell_over_M"]], s=56, marker="*", color="#1e3a8a", zorder=6)
        ax1.annotate("GW150914\n(61.5 $M_\\odot$)", xy=(gw150914["M_final_Msun"], gw150914["ell_over_M"]), xytext=(78, 0.065),
                     fontsize=7.8, arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=0.8), color="#1e3a8a")

    offsets = {"GW170817": (3.9, 0.64), "GW190425": (6.8, 0.45), "GW230529_181500": (9.2, 0.26)}
    for ev in hl_events:
        lbl = ev["name"].replace("_181500", "")
        tx, ty = offsets[ev["name"]]
        ax1.annotate(f"{lbl}\n({ev['M_final_Msun']:.2f} $M_\\odot$)", xy=(ev["M_final_Msun"], ev["ell_over_M"]),
                     xytext=(tx, ty), fontsize=7.5, color="#991b1b",
                     arrowprops=dict(arrowstyle="->", color="#dc2626", lw=0.8))

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(2.0, 230.0)
    ax1.set_ylim(0.0055, 0.85)
    ax1.set_xlabel(r"Remnant Mass $M_f$ [$M_\odot$]")
    ax1.set_ylabel(r"Regularity Ratio $\ell / (G M_f / c^2)$")
    ax1.set_title("(a) 282 Real LVK Mergers: Horizon vs. Core Window")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)
    ax1.grid(True, which="major", ls=":", alpha=0.35)

    # Panel (b): Matched-filter echo SNR at 40 Mpc for 4.8 M_sun (a_*=0.88, R=0.50)
    det_rows = f128["detector_matched_filter"]
    labels = ["Kerr / Heavy BBH\n($M_f > 10 M_\\odot$)", "aLIGO O4", "LIGO A\\# (O5)", "Einstein Tel.\n(ET-D)"]
    snrs = [0.0] + [r["NVG_4p8Msun_R0p50_SNR_40Mpc"] for r in det_rows]
    colors = ["#64748b", "#94a3b8", "#3b82f6", "#b91c1c"]
    x_pos = np.arange(len(labels))
    bars = ax2.bar(x_pos, snrs, width=0.56, color=colors, edgecolor="#1e293b", linewidth=0.7, zorder=3)
    ax2.axhline(8.0, color="#0f766e", ls="--", lw=1.2, zorder=4, label=r"Detection threshold ($\mathrm{SNR}=8$)")
    for bar, val in zip(bars, snrs):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val + 0.7, f"{val:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontsize=8.2)
    ax2.set_ylim(0.0, 28.5)
    ax2.set_ylabel("Matched-Filter Echo SNR (at 40 Mpc)")
    ax2.set_title(r"(b) Echo SNR ($4.8\,M_\odot$, $\Delta f = 1966.7$ Hz)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax2.grid(True, axis="y", ls=":", alpha=0.35, zorder=0)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(OUT_DIR / "fig1_grf_282_gwtc_horizon_census.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2() -> None:
    f133 = json.loads((VER / "nvg_frontier133_hayward_hawking_temperature_page_curve_remnant_audit_results.json").read_text())
    t_rows = f133["hawking_T_curve"]
    m_vals = np.array([r["M_over_ell"] for r in t_rows])
    th_hay = np.array([r["T_H_Hayward"] for r in t_rows])
    th_schw = np.array([r["T_H_Schwarzschild"] for r in t_rows])

    m_crit = f133["extremal_remnant"]["M_crit_over_ell"]
    m_rem_msun = f133["extremal_remnant"]["M_remnant_NVG_Msun"]
    t_max = f133["extremal_remnant"]["T_H_peak_over_inv_ell"]
    m_peak = f133["extremal_remnant"]["M_peak_over_ell"]

    ts = f133["evaporation_and_page_curve"]["time_series"]
    t_arr = np.array([r["t"] for r in ts])
    s_th = np.array([r["S_rad_thermal"] for r in ts])
    s_page = np.array([r["S_Page_unitary"] for r in ts])
    t_page = f133["evaporation_and_page_curve"]["t_Page"]
    s_peak = f133["evaporation_and_page_curve"]["S_Page_peak"]
    s_end = f133["evaporation_and_page_curve"]["S_Page_final"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.15))

    ax1.plot(m_vals, th_schw, ls="--", lw=1.4, color="#64748b", label=r"Schwarzschild $1/(8\pi M)$ (divergent)")
    ax1.plot(m_vals, th_hay, lw=2.1, color="#1d4ed8", label="Regular Hayward $T_H(M)$")
    ax1.axvline(m_crit, color="#b91c1c", ls=":", lw=1.2)
    ax1.scatter([m_crit], [0.0], s=48, color="#b91c1c", zorder=5)
    ax1.scatter([m_peak], [t_max], s=40, color="#1d4ed8", zorder=5)

    ax1.annotate(
        f"$T_{{\\max}} = {t_max:.5f}\\,\\ell^{{-1}}$\n($M \\approx {m_peak:.2f}\\,\\ell$)",
        xy=(m_peak, t_max),
        xytext=(2.6, 0.0235),
        fontsize=8.0,
        color="#1e3a8a",
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=0.85),
    )
    ax1.annotate(
        f"Extremal Remnant\n$M_{{\\mathrm{{crit}}}} = {m_crit:.4f}\\,\\ell = {m_rem_msun:.4f}\\,M_\\odot$\n$T_H(M_{{\\mathrm{{crit}}}}) = 0$",
        xy=(m_crit, 0.0005),
        xytext=(2.55, 0.009),
        fontsize=8.0,
        color="#991b1b",
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=0.85),
    )
    ax1.set_xlim(1.1, 8.0)
    ax1.set_ylim(-0.001, 0.033)
    ax1.set_xlabel(r"Black Hole Mass $M / \ell$")
    ax1.set_ylabel(r"Hawking Temperature $\ell\, T_H$")
    ax1.set_title("(a) Regularized Hawking Temperature and Freeze")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax1.grid(True, ls=":", alpha=0.35)

    ax2.plot(t_arr, s_th, ls="--", lw=1.6, color="#64748b", label=rf"Thermal Hawking ($S_{{\mathrm{{end}}}} = {s_th[-1]:.1f}$)")
    ax2.plot(t_arr, s_page, lw=2.2, color="#0f766e", label=rf"Unitary Page Curve ($S_{{\mathrm{{end}}}} = {s_end:.2f}$)")
    ax2.axvline(t_page, color="#b91c1c", ls=":", lw=1.2)
    ax2.annotate(
        f"Page time $t_{{\\mathrm{{Page}}}} = {t_page:.2f}$\nPeak $S_{{\\mathrm{{Page}}}} = {s_peak:.2f}$",
        xy=(0.5, s_peak),
        xytext=(3.2, 108.0),
        fontsize=8.0,
        color="#0f766e",
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=0.85),
    )
    ax2.set_xlim(0.0, 20.0)
    ax2.set_ylim(-5.0, 235.0)
    ax2.set_xlabel(r"Evaporation Time $t$ (dimensionless $\sigma_0$ units)")
    ax2.set_ylabel(r"Radiation Entropy $S(t)$")
    ax2.set_title(r"(b) Unitary Page Curve Turnover ($M_0 = 3.5\,\ell \to 1.2993\,\ell$)")
    ax2.legend(loc="center right", frameon=True, framealpha=0.92)
    ax2.grid(True, ls=":", alpha=0.35)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(OUT_DIR / "fig2_grf_hayward_hawking_and_page_curve.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    print("Generated GRF figures cleanly in", OUT_DIR)
