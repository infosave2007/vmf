#!/usr/bin/env python3
"""Generate 4 publication-grade vector PDF + 300-DPI PNG figures for Paper 6 (Frontiers 2 + 6).

Reads verified ``verification/nvg_frontier2_superheavy_island_results.json`` and
``verification/nvg_frontier6_bench_scorecard_results.json`` and writes outputs
to ``preprints/figures_paper6_superheavy_nvgbench/``.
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
from matplotlib.patches import Rectangle
import numpy as np

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_DIR = ROOT / "preprints" / "figures_paper6_superheavy_nvgbench"
F2_PATH = HERE / "nvg_frontier2_superheavy_island_results.json"
F6_PATH = HERE / "nvg_frontier6_bench_scorecard_results.json"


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


def make_fig1(f2: dict[str, Any]) -> None:
    n184 = f2["proton_scan_N184"]
    n172 = f2["proton_scan_N172"]
    nz = f2["neutron_scan_Z120"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), constrained_layout=True)

    # (a) delta_2p across Z at N=184 and N=172
    ax = axes[0]
    ax.plot([r["Z"] for r in n184], [r["delta_2p_MeV"] for r in n184], "o-", color="#0072B2", lw=2.3, ms=5.5,
            label=r"$N = 184$ isotone chain ($Z=120$ peak: $4.613\,\mathrm{MeV}$)")
    ax.plot([r["Z"] for r in n172], [r["delta_2p_MeV"] for r in n172], "s--", color="#D55E00", lw=2.1, ms=5.2,
            label=r"$N = 172$ isotone chain ($Z=120$ peak: $6.975\,\mathrm{MeV}$)")
    ax.axvline(120, color="#009E73", ls=":", lw=1.5, label=r"Predicted magic closure $Z = 120$")
    ax.set_xticks([r["Z"] for r in n184])
    ax.set_xlabel(r"Proton number $Z$")
    ax.set_ylabel(r"Two-proton shell gap $\delta_{2p}(Z, N)$ (MeV)")
    ax.set_title(r"(a) Zero-Refit Proton Shell Gap ($k_{\mathrm{fin,nuc}} = 0$)")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.2, framealpha=0.93)

    # (b) Neutron + proton shell closures at Z=120
    ax = axes[1]
    labels = [r"$Z=120, N=172$" + "\n(Doubly magic)", r"$Z=120, N=184$" + "\n(Canonical island)"]
    d2p_vals = [
        next(r["delta_2p_MeV"] for r in n172 if r["Z"] == 120),
        next(r["delta_2p_MeV"] for r in n184 if r["Z"] == 120),
    ]
    d2n_vals = [
        next(r["delta_2n_MeV"] for r in nz if r["N"] == 172),
        next(r["delta_2n_MeV"] for r in nz if r["N"] == 184),
    ]
    sp_p = [
        next(r["proton_sp_gap_MeV"] for r in n172 if r["Z"] == 120),
        next(r["proton_sp_gap_MeV"] for r in n184 if r["Z"] == 120),
    ]
    sp_n = [
        next(r["neutron_sp_gap_MeV"] for r in nz if r["N"] == 172),
        next(r["neutron_sp_gap_MeV"] for r in nz if r["N"] == 184),
    ]
    x = np.arange(2)
    w = 0.19
    b1 = ax.bar(x - 1.5 * w, d2p_vals, width=w, color="#0072B2", edgecolor="black", lw=0.7, label=r"$\delta_{2p}$")
    b2 = ax.bar(x - 0.5 * w, d2n_vals, width=w, color="#D55E00", edgecolor="black", lw=0.7, label=r"$\delta_{2n}$")
    b3 = ax.bar(x + 0.5 * w, sp_p, width=w, color="#56B4E9", edgecolor="black", lw=0.7, label=r"$\Delta\varepsilon_p^{\mathrm{sp}}$")
    b4 = ax.bar(x + 1.5 * w, sp_n, width=w, color="#009E73", edgecolor="black", lw=0.7, label=r"$\Delta\varepsilon_n^{\mathrm{sp}}$")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=7.1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.set_ylim(0.0, 8.2)
    ax.set_ylabel(r"Shell closure gap (MeV)")
    ax.set_title(r"(b) Simultaneous Proton & Neutron Closures at $Z=120$")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", ncol=2, fontsize=7.3, framealpha=0.93)

    _save_fig(fig, "fig1_superheavy_proton_neutron_shell_gaps")


def make_fig2(f2: dict[str, Any]) -> None:
    og = f2["alpha_chain_Og294"]
    z120 = f2["alpha_chain_304_120"]
    rmf = f2["rmf_superheavy_comparison"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), constrained_layout=True)

    # (a) alpha-decay Q_alpha chains
    ax = axes[0]
    steps = np.arange(len(og))
    ax.plot(steps, [r["Q_alpha_NVG_MeV"] for r in og], "o-", color="#0072B2", lw=2.2, ms=5.5,
            label=r"NVG-Bridge8 $^{294}\mathrm{Og}$ chain")
    ax.plot(steps, [r["Q_alpha_exp_MeV"] for r in og], "s--", color="black", lw=1.8, ms=5.0,
            label=r"Experimental Dubna $^{294}\mathrm{Og}$ data")
    ax.plot(steps, [r["Q_alpha_NVG_MeV"] for r in z120], "^-", color="#009E73", lw=2.2, ms=5.5,
            label=r"Predicted $^{304}120 \to ^{300}\mathrm{Og} \to ^{296}\mathrm{Lv} \to ^{292}\mathrm{Fl}$")
    ax.set_xticks(steps)
    ax.set_xticklabels(["Step 1\n(Z to Z-2)", "Step 2\n(Z-2 to Z-4)", "Step 3\n(Z-4 to Z-6)"])
    ax.set_ylabel(r"$\alpha$-decay energy $Q_\alpha$ (MeV)")
    ax.set_title(r"(a) Spherical Zero-Refit $\alpha$-Decay Chains")
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=7.2, framealpha=0.93)

    # (b) 6-model RMF comparison at N=184
    ax = axes[1]
    models = [r["model"] for r in rmf]
    g114 = [r["Z114"]["proton_sp_gap_MeV"] for r in rmf]
    g120 = [r["Z120"]["proton_sp_gap_MeV"] for r in rmf]
    g126 = [r["Z126"]["proton_sp_gap_MeV"] for r in rmf]
    x = np.arange(len(models))
    w = 0.24
    ax.bar(x - w, g114, width=w, color="#E69F00", edgecolor="black", lw=0.65, label=r"$Z=114$ ($2f_{7/2}\text{--}2f_{5/2}$)")
    ax.bar(x, g120, width=w, color="#0072B2", edgecolor="black", lw=0.65, label=r"$Z=120$ ($2f_{5/2}\text{--}3p_{3/2}$)")
    ax.bar(x + w, g126, width=w, color="#CC79A7", edgecolor="black", lw=0.65, label=r"$Z=126$ ($3p_{1/2}\text{--}1i_{11/2}$)")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=18, ha="right", fontsize=8.0)
    ax.set_ylabel(r"Proton single-particle gap at $N=184$ (MeV)")
    ax.set_title(r"(b) All 6 Covariant Models Select $Z=120$ Over $Z=114, 126$")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=7.2, framealpha=0.93)

    _save_fig(fig, "fig2_superheavy_alpha_chains_and_rmf_comparison")


def make_fig3(f6: dict[str, Any]) -> None:
    gate_names = f6["gate_names"]
    scorecard = f6["scorecard"]
    short_gates = [
        "G1 Vac.\nBound",
        "G2 Sat.\nWindow",
        "G3 Caus.\n10n0",
        "G4 Mmax\n>=2.08",
        "G5 Tidal\n& R1.4",
        "G6 Zero\nNuc Refit",
        "G7 Pb208\n& Ca48",
        "G8 Trace\nDelta>0",
        "G9 BNS\nGamma_th",
        "G10 BES\nKurtosis",
    ]

    fig, ax = plt.subplots(figsize=(10.8, 4.4), constrained_layout=True)
    n_models = len(scorecard)
    n_gates = len(gate_names)

    for i, row in enumerate(scorecard):
        for j, gname in enumerate(gate_names):
            passed = bool(row["gates"][gname])
            face = "#DDF3E4" if passed else "#FADBD8"
            edge = "#009E73" if passed else "#D55E00"
            ax.add_patch(Rectangle((j + 0.06, i + 0.10), 0.88, 0.80, facecolor=face, edgecolor=edge, lw=1.0))
            txt = "PASS" if passed else "FAIL"
            col = "#006B4E" if passed else "#A93226"
            ax.text(j + 0.5, i + 0.50, txt, ha="center", va="center", fontsize=8.0, fontweight="bold", color=col)
        score_txt = f"{row['gates_passed']}/{row['gates_total']}"
        ax.text(n_gates + 0.45, i + 0.50, score_txt, ha="center", va="center", fontsize=9.0,
                fontweight="bold", color="#0072B2" if row["gates_passed"] == 10 else "0.25")

    ax.set_xlim(0.0, n_gates + 0.95)
    ax.set_ylim(0.0, n_models)
    ax.invert_yaxis()
    ax.set_xticks(list(np.arange(n_gates) + 0.5) + [n_gates + 0.45])
    ax.set_xticklabels(short_gates + ["Total\nScore"], fontsize=7.8)
    ax.set_yticks(np.arange(n_models) + 0.5)
    ax.set_yticklabels([f"{r['model']} ($k_{{\\mathrm{{fin}}}}={r['k_fin_nuc']}$)" for r in scorecard], fontsize=8.4)
    ax.set_title(r"NVG-Bench Cross-Scale 10-Gate Scorecard (Frozen NVG-Bridge8 vs. 5 Covariant RMFs)")
    for spine in ax.spines.values():
        spine.set_visible(False)

    _save_fig(fig, "fig3_nvg_bench_10gate_matrix")


def make_fig4(f6: dict[str, Any]) -> None:
    scorecard = f6["scorecard"]
    rt = f6["runtime_seconds_by_model"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), constrained_layout=True)

    # (a) M_max vs Lambda_1.4
    ax = axes[0]
    ax.axhspan(2.08, 2.95, color="#009E73", alpha=0.07)
    ax.axvspan(70.0, 580.0, color="#0072B2", alpha=0.07)
    ax.axhline(2.08, color="#009E73", ls="--", lw=1.3, label=r"J0740+6620 floor ($2.08\,M_\odot$)")
    ax.axvline(580.0, color="#0072B2", ls=":", lw=1.4, label=r"GW170817 $\Lambda_{1.4} \leq 580$")

    markers = ["o", "s", "^", "D", "v", "P"]
    colors = ["#0072B2", "#D55E00", "#E69F00", "#009E73", "#CC79A7", "#56B4E9"]
    offsets = {
        "NVG-Bridge8": (18, 0.03),
        "NL3": (-180, -0.09),
        "FSUGold": (20, 0.03),
        "IU-FSU": (20, 0.03),
        "FSUGold2": (20, 0.03),
        "FSUGarnet": (20, -0.07),
    }
    for row, mk, col in zip(scorecard, markers, colors):
        lam = row["neutron_star"]["Lambda_1_4"]
        mmax = row["neutron_star"]["M_max_Msun"]
        ax.scatter([lam], [mmax], s=70 if row["model"] == "NVG-Bridge8" else 48,
                   marker=mk, color=col, edgecolor="black", lw=0.8, zorder=6)
        dx, dy = offsets.get(row["model"], (15, 0.03))
        ax.text(lam + dx, mmax + dy, f"{row['model']} ({row['gates_passed']}/10)", fontsize=7.6,
                fontweight="bold" if row["model"] == "NVG-Bridge8" else "normal", color=col)

    ax.set_xlim(250, 1400)
    ax.set_ylim(1.62, 2.90)
    ax.set_xlabel(r"Tidal deformability $\Lambda_{1.4}$")
    ax.set_ylabel(r"Maximum neutron-star mass $M_{\max}\,(M_\odot)$")
    ax.set_title(r"(a) Combined Astrophysics Acceptance Region")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=7.2, framealpha=0.93)

    # (b) Wall-clock runtime per full 10-gate model passport
    ax = axes[1]
    models = [r["model"] for r in scorecard]
    times = [rt[m] for m in models]
    bar_cols = ["#0072B2" if m == "NVG-Bridge8" else "0.65" for m in models]
    bars = ax.barh(np.arange(len(models)), times, color=bar_cols, edgecolor="black", lw=0.75, height=0.56)
    ax.invert_yaxis()
    for bar, t, r in zip(bars, times, scorecard):
        ax.text(t + 0.35, bar.get_y() + bar.get_height() / 2.0,
                f"{t:.2f} s  ({r['gates_passed']}/10)", va="center", fontsize=8.0,
                fontweight="bold" if r["model"] == "NVG-Bridge8" else "normal")
    ax.set_xlim(0.0, 25.5)
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels(models, fontsize=8.4)
    ax.set_xlabel(r"Full 10-gate evaluation wall-clock time (s)")
    ax.set_title(r"(b) End-to-End Runtime per Full Covariant Passport")
    ax.grid(True, axis="x")

    _save_fig(fig, "fig4_nvg_bench_cross_scale_observables_and_runtime")


def main() -> None:
    _configure_style()
    f2 = json.loads(F2_PATH.read_text(encoding="utf-8"))
    f6 = json.loads(F6_PATH.read_text(encoding="utf-8"))
    make_fig1(f2)
    make_fig2(f2)
    make_fig3(f6)
    make_fig4(f6)
    print(f"Generated 4 Paper-6 figure pairs in {OUT_DIR}")


if __name__ == "__main__":
    main()
