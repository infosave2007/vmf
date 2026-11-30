# Null-Vector Gravity (NVG) & Vacuum Mass Fraction (VMF) Framework

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-green.svg)](https://python.org)
[![CI Build & Verification](https://github.com/infosave2007/vmf/actions/workflows/verify.yml/badge.svg)](https://github.com/infosave2007/vmf/actions/workflows/verify.yml)

**Русская версия:** [README_RU.md](README_RU.md) · **Publication Status & Provenance Policy:** [PUBLICATION_STATUS.md](docs/reports/PUBLICATION_STATUS.md)

**NVG / VMF** is a single covariant effective field theory linking microscopic nuclear physics (protons, magic nuclei, superheavy elements) and macroscopic gravity (neutron stars, black holes, cosmology) through one shared QCD vacuum scale with **zero parameter refitting between sectors** (`zero-refit`, $k_{\rm fin,nuc}=0$).

> [!IMPORTANT]
> **Scientific Boundary (`evidence_weight = 0.0`):** Every computational audit and cross-sector bridge carries zero independent empirical evidence weight (`observed_likelihood = None`). This README cleanly separates: (1) mathematically closed zero-refit bridges, (2) conditional benchmarks, (3) forward falsifiable forecasts, and (4) honest nulls, open tensions, and retired hypotheses. See [PUBLICATION_STATUS.md](docs/reports/PUBLICATION_STATUS.md) and [verification/registry.json](verification/registry.json).

### Contents
1. [The Core Idea in 60 Seconds: 3 Simple Formulas](#1-the-core-idea-in-60-seconds-3-simple-formulas)
2. [Published Preprint Series (`Papers 1–13`, Zenodo)](#2-published-preprint-series-papers-113-zenodo)
3. [Reworked Master Ledger: Matches, Honest Boundaries & Full Index](#3-reworked-master-ledger-matches-honest-boundaries--full-index)
4. [Top Falsifiable Predictions (How to Prove or Falsify NVG)](#4-top-falsifiable-predictions-how-to-prove-or-falsify-nvg)
5. [Model Architecture & Technical Audits](#5-model-architecture--technical-audits)
6. [Quick Start & Reproducible Verification](#6-quick-start--reproducible-verification)
7. [Repository Structure](#7-repository-structure)
8. [Historical Preprints (Zenodo)](#8-historical-preprints-zenodo)

---

## 1. The Core Idea in 60 Seconds: 3 Simple Formulas

If you want the essence of all **13 papers (`Papers 1–13`)** without wading through pages of Lagrangians, everything in NVG/VMF grows out of **three compact equations**:

### Formula 1 — Where Mass Comes From & Why Collapse Stops ("Vacuum Spring")

$$m_{\rm eff} = M_N \frac{W}{W_0} - g_s s, \qquad U_W(W) = \frac{\lambda_W}{4}\left(W^2 - W_0^2\right)^2$$

* **In plain English:** Roughly **91% of proton/neutron mass** comes from the QCD vacuum condensate fixed at $W_0 = 859\,\mathrm{MeV}$ ($\lambda_W = 1.05$). Because the vacuum potential has a finite energy ceiling $\rho_c = \frac{\lambda_W}{4}W_0^4 = 1.429 \times 10^{11}\,\mathrm{MeV}^4$, neither black holes nor the bouncing universe can collapse to an infinite singularity.

### Formula 2 — Ghost-Free Gravity Lock (Cuscuton Identity)

$$\mathcal{L}_X + 2 X \mathcal{L}_{XX} \equiv 0$$

* **In plain English:** One single identity removes unstable "ghost" instabilities, locks gravitational-wave speed strictly to $c_T = c$, permits a nonsingular cosmological bounce, allows ghost-free `DESI DR2` dark-energy dynamics $(w_0, w_a)$, and keeps quantum entanglement alive in tabletop `BMV` experiments.

### Formula 3 — The Proton-to-Black-Hole Bridge (Chandrasekhar–Hayward Vacuum Mass Law)

$$\boxed{\; M_{\rm vac} \equiv \frac{M_{\rm Pl}^3}{W_0^2} = 2.211\,M_\odot \quad \Longrightarrow \quad M_{\rm crit} = \frac{9}{4\sqrt{2\pi\lambda_W}}\,\frac{M_{\rm Pl}^3}{W_0^2} = 1.9369\,M_\odot \;}$$

* **In plain English:** In natural units ($\hbar = c = 1$), this exact QCD analog of the Chandrasekhar mass $M_{\rm Pl}^3/m_p^2$ simultaneously predicts all four cosmic mass thresholds without tuning a single extra parameter:

| Cosmic Mass Threshold | Exact Formula via $M_{\rm vac} = M_{\rm Pl}^3 / W_0^2$ | Value | Physical Meaning |
|---|---|---|---|
| **Baby-universe pinch threshold** (`Frontier 15`) | $\dfrac{\sqrt{3}}{2\sqrt{2\pi\lambda_W}}\,M_{\rm vac}$ | **$0.7455\,M_\odot$** | Minimum BH mass for Israel thin-wall baby-universe pinching inside the core |
| **BH horizon & Page-remnant floor** (`Frontiers 4, 16, 22`) | $\dfrac{9}{4\sqrt{2\pi\lambda_W}}\,M_{\rm vac}$ | **$1.9369\,M_\odot$** | Horizon/ergosphere onset and final cold remnant mass at evaporation freeze-out ($T_H \to 0$) |
| **Max cold neutron-star mass** (`Paper 1 / Bridge 8`) | $\approx 0.948\,M_{\rm vac}$ | **$2.097\,M_\odot$** | TOV upper mass limit ($R_{1.4} = 12.96\,\mathrm{km}$, $\Lambda_{1.4} = 577.6$) |
| **Hawking peak / Davies flip** (`Frontier 22`) | $\dfrac{27\sqrt{3}}{16\sqrt{2\pi\lambda_W}}\,M_{\rm vac}$ | **$2.5161\,M_\odot$** | Maximum Hawking temperature $T_H(M)$; below it, black holes cool instead of exploding |

> That is why the heaviest neutron stars ($\sim 2.1\,M_\odot$) and the lightest black holes ($\sim 1.94\,M_\odot$) sit right next to each other — both are governed by the exact same vacuum scale $M_{\rm Pl}^3 / W_0^2$.

---

## 2. Published Preprint Series (`Papers 1–13`, Zenodo)

All thirteen REVTeX 4.2 manuscripts (52 vector/PNG figures) evaluate the **exact same frozen two-condensate Lagrangian** (`NVG-Bridge8`, $k_{\rm fin,nuc} = 0$, zero parameter refitting between sectors) under strict `evidence_weight = 0.0` (`observed_likelihood = None`).

| # | Manuscript & Scope | Core Highlight (Zero-Refit) | Preprint / Figures | Zenodo DOI |
|---|---|---|---|---|
| **Paper 1** | *Zero-Refit Nuclear Structure, Finite-$T$ Ward Identities & Compact Stars* (`Bridges 1–9B`) | Bounded-below EOS (`M_max = 2.097 M_sun`, `R_1.4 = 12.96 km`, `Lambda_1.4 = 577.6`), 6 doubly-magic nuclei at $k_{\rm fin,nuc}=0$, `Sn100..Sn134` chain, `I-Love-Q` & thermal Ward closure ($4.4\times 10^{-15}$) | [PDF](preprints/NVG_Zero_Refit_Nuclear_NS_Paper.pdf) · [TeX](preprints/NVG_Zero_Refit_Nuclear_NS_Paper.tex) · [Figs](preprints/figures_unified_paper) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24569907-blue.svg)](https://doi.org/10.5281/zenodo.24569907) |
| **Paper 2** | *Near-Conformal Neutron-Star Cores Without Deconfinement* (`Bridge 10`) | Positive trace anomaly ($\Delta = +0.0108$), $d_c = 0.1138 < 0.20$, $\gamma = 1.351 < 1.75$ in hadronic matter, Stueckelberg $W$-lock (0.14% vs. 83% chiral drop), 1-loop YM dilaton (`6/6` sole winner) | [PDF](preprints/NVG_Near_Conformal_Cores_Without_Deconfinement_Paper2.pdf) · [TeX](preprints/NVG_Near_Conformal_Cores_Without_Deconfinement_Paper2.tex) · [Figs](preprints/figures_paper2_trace_anomaly) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24628701-blue.svg)](https://doi.org/10.5281/zenodo.24628701) |
| **Paper 3** | *Heavy-Ion Cumulants, Lattice-QCD HRG & Hot BNS Mergers* (`Bridge 11`) | RHIC BES $\kappa\sigma^2: 0.904 \to 0.087$ & $S\sigma = 0.786$; HotQCD $\mu_B=0$ (`1.3%–6.7%`, $T \le 140$ MeV); CPL $\Gamma_{\rm th}$ (`0.36%`) & $T=60$ MeV Stueckelberg survival ($M_{\max}=2.155\,M_\odot$) | [PDF](preprints/NVG_HIC_Cumulants_Lattice_BNS_Merger_Paper3.pdf) · [TeX](preprints/NVG_HIC_Cumulants_Lattice_BNS_Merger_Paper3.tex) · [Figs](preprints/figures_paper3_hic_bns) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24630004-blue.svg)](https://doi.org/10.5281/zenodo.24630004) |
| **Paper 4** | *Nonsingular Bounce Cosmology & Regular Hayward Black Holes* (`Frontiers 1 + 4`) | Horndeski no-go bypass ($\mathcal{L}_X + 2X\mathcal{L}_{XX} \equiv 0$, $Q_{S,\min}=1.505$, Wronskian $<1.9\times 10^{-9}$), LiteBIRD $\ell < 10$; Hayward $\ell_{\rm NVG}=2.202$ km ($M_{\rm crit}=1.937\,M_\odot$), $-5.03\%$ shadow shift, QNMs & LISA null | [PDF](preprints/NVG_Nonsingular_Bounce_Hayward_QNM_Paper4.pdf) · [TeX](preprints/NVG_Nonsingular_Bounce_Hayward_QNM_Paper4.tex) · [Figs](preprints/figures_paper4_nonsingular_gravity) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24633046-blue.svg)](https://doi.org/10.5281/zenodo.24633046) |
| **Paper 5** | *Full-GR Neutron-Star $f$-Modes, Hyperon $g_1$ Jump & HADES Dileptons* (`Frontiers 3 + 5`) | Outgoing-wave GR $f$-modes ($1.598\text{–}1.993$ kHz, `0.01%–0.10%` $f$-Love); $SU(6)$ hyperons + $+206.2$ Hz $g_1$ jump; $5\times 5$ Schur–Ward ($<6\times 10^{-14}$), Architecture A (`81.54×` Brown–Rho at $820$ MeV) & $\zeta/\eta = 1.522$ | [PDF](preprints/NVG_Realtime_GR_Fmodes_HADES_Dileptons_Paper5.pdf) · [TeX](preprints/NVG_Realtime_GR_Fmodes_HADES_Dileptons_Paper5.tex) · [Figs](preprints/figures_paper5_realtime_fmodes_hades) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24633051-blue.svg)](https://doi.org/10.5281/zenodo.24633051) |
| **Paper 6** | *Zero-Refit Superheavy Island ($Z=120$) & `NVG-Bench` 10-Gate Suite* (`Frontiers 2 + 6`) | Unfitted Dirac–Hartree–BCS peaks at $Z=120$ ($N=184$ $\delta_{2p}=4.613$ MeV, doubly-magic $N=172$ $\delta_{2p}=6.975$ MeV) + $^{304}120$ chains; `nvg_bench`: **`NVG-Bridge8` `10/10` (`4.02 s`)** vs. 5 RMFs (`5–8/10`) | [PDF](preprints/NVG_Superheavy_Z120_NVGBench_Paper6.pdf) · [TeX](preprints/NVG_Superheavy_Z120_NVGBench_Paper6.tex) · [Figs](preprints/figures_paper6_superheavy_nvgbench) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24633053-blue.svg)](https://doi.org/10.5281/zenodo.24633053) |
| **Paper 7** | *Gravitational-Wave Combs: $1+1$D Echoes, 240-Event O1–O4b Stack & $448\,\mu\mathrm{Hz}$ Comb* (`Frontiers 7 + 8`) | Emergent $R_{\rm eff}=0.35\text{–}0.59$ echoes & Kerr–Hayward $M_{\rm crit}(0.9)=6.10\,M_\odot$ (`O1–O4b` $N=240$, $p_{\rm KS}=0.955$); $O(3)$ dilaton bounce $\beta/H=12{,}663$ peaking at $447.7\,\mu\mathrm{Hz}$ for $\mu\mathrm{Ares}$ & LISA | [PDF](preprints/NVG_GW_Combs_Echoes_O4Stack_muAres_LISA_Paper7.pdf) · [TeX](preprints/NVG_GW_Combs_Echoes_O4Stack_muAres_LISA_Paper7.tex) · [Figs](preprints/figures_paper7_gw_combs_echo_o4) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24635513-blue.svg)](https://doi.org/10.5281/zenodo.24635513) |
| **Paper 8** | *Polyakov--HotQCD ($9/9$), Critical Endpoint, $\mathrm{SU}(3)$ Hyperons, Cas~A Cooling & Glitches* (`Frontiers 9, 11–13`) | `9/9` HotQCD + CEP $(145, 600)$ MeV; $\mathrm{SU}(3)$ trade-off ($1.966\,M_\odot$ vs. $2.080\,M_\odot$); Cas~A $3.78\%$/dec + $M_{\rm dUrca}=1.917\,M_\odot$; Kepler $\ge 779.5$ Hz & Vela entrainment $m_n^*/m_n \le 3.081$ | [PDF](preprints/NVG_Polyakov_QCD_CEP_NS_Cooling_Hyperons_Paper8.pdf) · [TeX](preprints/NVG_Polyakov_QCD_CEP_NS_Cooling_Hyperons_Paper8.tex) · [Figs](preprints/figures_paper8_qcd_cep_ns_dynamics) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24635516-blue.svg)](https://doi.org/10.5281/zenodo.24635516) |
| **Paper 9** | *Quadrupole-Deformed $Z=120$ Fission Barriers & Cornered $\nu$–$\theta$ Light Sector* (`Frontiers 10 + 14`) | $\beta_2$-relaxed $^{294}\mathrm{Og}$ ($1.874$ MeV RMS), $^{304}120$ $B_f=8.365$ MeV ($+40.3$ dec. SF margin); $\Sigma m_\nu=58.68$ meV ($2.62\sigma$ DESI DR2 pull), $12.802$ GHz haloscope & PBH superradiance ($10^{-6}\,M_\odot$) | [PDF](preprints/NVG_Deformed_Z120_Fission_Light_Sector_Paper9.pdf) · [TeX](preprints/NVG_Deformed_Z120_Fission_Light_Sector_Paper9.tex) · [Figs](preprints/figures_paper9_deformed_z120_light_sector) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24635518-blue.svg)](https://doi.org/10.5281/zenodo.24635518) |
| **Paper 10** | *Baby-Universe Israel Junctions, Large-$D$ Collapse, Kerr--Hayward Ergoregion & DESI DR2 Cuscuton* (`Frontiers 15, 16, 19`) | BGG $M_{\rm baby}=0.7455\,M_\odot < 1.937\,M_\odot$, branching reset, $V_{50}=1.73\times 10^{-13}$, $d_s: 4\to 2$; ergoregion onset $1.937\,M_\odot$ & $\tau_{\rm ergo}=10.4\,\mathrm{s}\text{–}1.47\times 10^5\,\mathrm{s}$; cuscuton cuts DESI $\Sigma m_\nu$ pull `2.62σ -> 0.71σ` + PBH drag $S_8=0.7850$ | [PDF](preprints/NVG_Baby_Universes_Ergoregion_DESI_Cuscuton_Paper10.pdf) · [TeX](preprints/NVG_Baby_Universes_Ergoregion_DESI_Cuscuton_Paper10.tex) · [Figs](preprints/figures_paper10_baby_universe_ergoregion_desi) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24677246-blue.svg)](https://doi.org/10.5281/zenodo.24677246) |
| **Paper 11** | *Hot Protoneutron Stars (`SN 1987A`), BNS $f_{\rm peak}$ (`ET/CE`) & Element $Z=120$ Cross Sections* (`Frontiers 17, 18, 20`) | Isentropic PNS $M_{G,\max}(s=4)=2.302\,M_\odot$ & `SN 1987A` $2.07\text{–}2.94\times 10^{53}$ erg (no 2nd burst); `GW170817` survival ($M_{\rm thres}=3.190\,M_\odot$), `GW190425` collapse, $f_{\rm peak}=2.478$ kHz; $^{50}\mathrm{Ti}+{}^{249}\mathrm{Cf}$ $138.5$ fb (`3.1 d/event`) | [PDF](preprints/NVG_PNS_Supernovae_BNS_PostMerger_Z120_Synthesis_Paper11.pdf) · [TeX](preprints/NVG_PNS_Supernovae_BNS_PostMerger_Z120_Synthesis_Paper11.tex) · [Figs](preprints/figures_paper11_pns_bns_z120_synthesis) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24677256-blue.svg)](https://doi.org/10.5281/zenodo.24677256) |
| **Paper 12** | *Hayward Hawking Plateaus, $^{229}\mathrm{Th}$ Vacuum Drift & Tabletop BMV Quantum Gravity* (`Frontiers 22, 23, 24`) | Exact Davies point $2.516\,M_\odot$, freezing at $1.937\,M_\odot$ ($S_{\rm Page}$ plateau $6.88\%$), horizonless PBHs; $^{229}\mathrm{Th}$ $3\times 10^5\times$ DE reach vs. $\theta$-DM null (`3.74e-36`); BMV Bell $S_{\rm CHSH}=2.016\text{–}2.828$ vs. LOCC & `LNGS` | [PDF](preprints/NVG_Hawking_Remnants_Th229_BMV_Quantum_Gravity_Paper12.pdf) · [TeX](preprints/NVG_Hawking_Remnants_Th229_BMV_Quantum_Gravity_Paper12.tex) · [Figs](preprints/figures_paper12_hawking_th229_bmv) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24680170-blue.svg)](https://doi.org/10.5281/zenodo.24680170) |
| **Paper 13** | *Optimal $Z=120$ Routes, Superheavy Coulomb Cliff to $Z=130$, $r$-Process Cutoff & Magnetar QPOs* (`Frontiers 21, 25, 26`) | $^{48}\mathrm{Ca}+{}^{257}\mathrm{Fm}$ $103.4$ pb vs. $^{50}\mathrm{Ti}+{}^{249}\mathrm{Cf}$ $3.07$ d/event, $^{249}\mathrm{Cf}$ tip-vs-belly crossover, MNT Pb deficit; cliff $138.5\text{ fb}\to 30.2\text{ ab}\to 0.71\text{ ab}$ ($Z=124$) & $Z_{\rm wall}=116$; magnetar QPOs ($25.0$ / $446.2$ Hz), $B_{\rm break}=2.14\times 10^{15}$ G & `LVK/ET` | [PDF](preprints/NVG_Z120_Optimal_Beyond_Periodic_Table_Magnetar_QPOs_Paper13.pdf) · [TeX](preprints/NVG_Z120_Optimal_Beyond_Periodic_Table_Magnetar_QPOs_Paper13.tex) · [Figs](preprints/figures_paper13_z120_beyond_magnetar) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24680173-blue.svg)](https://doi.org/10.5281/zenodo.24680173) |

---

## 3. Reworked Master Ledger: Matches, Honest Boundaries & Full Index

**Status legend:** ✅ consistent with data/lattice · 📐 exact mathematical identity · 📏 forward forecast · ⚙️ conditional/in-sample check · ⚪ honest null · ⚠️ open tension · ❌ retired hypothesis.

### 3.1 Frozen Cross-Scale Scorecard (`NVG-Bridge8`, $k_{\rm fin,nuc}=0$)

| Domain | Observable (Plain Summary) | Zero-Refit NVG Output | Benchmark / Data | Status & Source |
|---|---|---|---|---|
| **Nuclear & QCD** | QCD vacuum anchor scale $W_0$ | $W_0 = 859 \pm 8$ MeV (~91% of nucleon mass) | Subtracted $\sigma_{\pi N}, \sigma_{sN}$ from $M_N$ | ⚙️ Declared input anchor |
| **Nuclear & QCD** | Scalar glueball mass ($0^{++}$) | $M_{\rm glueball} = 2 W_0 \approx 1.72$ GeV | Lattice QCD: $1.7 \pm 0.1$ GeV | ✅ [nvg_glueball_mass.py](verification/nvg_glueball_mass.py) |
| **Nuclear & QCD** | 6 doubly-magic nuclei (`O16..Pb208`) | $\text{RMS}\,\Delta(B/A) = 0.236$ MeV, $\text{RMS}\,R_{\rm ch} = 1.44\%$ | Fitted RMFs beat RMS using $k_{\rm fin,nuc}=4\text{–}5$ | 📐 [Bridge 4](verification/nvg_unified_dirac_hartree_probe.py) |
| **Nuclear & QCD** | Full Tin chain `Sn100..Sn134` | BCS collapse at $N=50,82$, `Sn134` radius kink $+0.0173$ fm | 77% of empirical $+0.0224$ fm jump | ✅ [Bridge 9B](verification/nvg_unified_nuclear_benchmarks_bridge.py) |
| **Nuclear & QCD** | Head-to-head `NVG-Bench` scorecard | **`NVG-Bridge8`: `10/10`** (sole simultaneous winner) | 5 standard RMFs pass `5–8/10` | ✅ [nvg_bench](nvg_bench/__init__.py) |
| **Nuclear & QCD** | `HotQCD` ($\mu_B=0$) + Critical Point | `9/9` ($130\text{–}400$ MeV); CEP `(145, 600) MeV` | Inside lattice QCD band (`T_c ~ 156 MeV`) | ✅ [Frontier 13](verification/nvg_frontier13_polyakov_lattice_crossover.py) |
| **Nuclear & QCD** | Element $Z=120$ & Coulomb cliff (`Z=124`) | $^{50}\mathrm{Ti}+{}^{249}\mathrm{Cf}$: **`138.5 fb` (`3.07 d/event`)**; drops to `0.71 ab` at $Z=124$ | Single $P_{\rm CN}$ calibrated on $^{294}\mathrm{Og}$ (`500 fb`) | 📏 [Frontiers 20, 21, 25](verification/nvg_frontier21_z120_optimal_synthesis_routes.py) |
| **NS & Magnetars** | Cold neutron stars + `I-Love-Q` | $M_{\max}=2.097\,M_\odot$, $R_{1.4}=12.96$ km, $\Lambda_{1.4}=577.6$ | `PSR J0740`, `NICER`, `GW170817` ($\le 580$), Yagi–Yunes `0.2%` | ✅ [Bridges 3, 7](verification/nvg_unified_primary_gate_pairing_bridge.py) |
| **NS & Magnetars** | `Cas A` cooling & Vela glitch crust | `3.78%`/dec drop, $M_{\rm dUrca}=1.917\,M_\odot$; $I_{\rm crust}/I = 4.93\%$ | `Cas A` (`~2–4%`), Vela glitch (`>1.4%`) | ✅ [Frontiers 11, 12](verification/nvg_frontier11_ns_cooling_cas_a.py) |
| **NS & Magnetars** | Hot supernova PNS (`SN 1987A`) | $\Delta E_{\rm bind} = 2.07\text{–}2.94\times 10^{53}$ erg, $M_{G,\max}=2.302\,M_\odot$ | `SN 1987A` neutrino energy (`2–4e53 erg`) | ✅ [Frontier 17](verification/nvg_frontier17_pns_supernova_neutrino_burst.py) |
| **NS & Magnetars** | Binary NS mergers (`GW170817` vs `GW190425`) | $M_{\rm thres}=3.190\,M_\odot$; ejecta `0.031–0.076 M_sun`, $f_{\rm peak}=2.478$ kHz | `GW170817` survives (`AT2017gfo`), `GW190425` collapses | ✅ [Frontier 18](verification/nvg_frontier18_bns_postmerger_gw170817.py) |
| **NS & Magnetars** | Magnetar crust QPOs & mountain ceiling | $\nu_{0,2}=25.0$ Hz, $\nu_{1,2}=446.2$ Hz; $B_{\rm break}=2.14\times 10^{15}$ G | `SGR 1806-20` (`18..30` & `625 Hz`), `LVK O3/O4` | ✅ [Frontier 26](verification/nvg_frontier26_magnetar_qpos_crust_mountains_cw.py) |
| **BHs & Cosmos** | Weak-field GR (PPN) & GW speed | $\gamma_{\rm PPN} = \beta_{\rm PPN} = 1.0$, $c_T = c$ | `Cassini`, `LLR`, `GW170817` ($|c_T/c-1|<10^{-15}$) | ✅ [nvg_weak_field_ppn.py](verification/nvg_weak_field_ppn.py) |
| **BHs & Cosmos** | Hayward evaporation & Page plateau | $M_{\rm crit}=1.937\,M_\odot$, $M_{\rm D}=2.516\,M_\odot$, $S_{\rm Page}=6.88\%$ plateau | No final explosion; PBHs $<1.94\,M_\odot$ have $T_H=0$ | 📐 [Frontiers 4, 15, 22](verification/nvg_frontier22_hayward_hawking_page_remnants.py) |
| **BHs & Cosmos** | 240-event `LIGO O1–O4b` stack & ergoregion | $M_{\rm crit}(0.9)=6.10\,M_\odot$; $p_{\rm KS}=0.955$; $\tau_{\rm ergo}=10.4\,\mathrm{s}\text{–}1.5\times 10^5\,\mathrm{s}$ | Null echo stack above $M_f \ge 7.20\,M_\odot$ | ✅ [Frontiers 7, 16](verification/nvg_frontier7_echo_comb_1p1d.py) |
| **BHs & Cosmos** | `DESI DR2` neutrino pull & $S_8$ growth | Cuscuton $(w_0=-0.747, w_a=-0.915)$: **`2.62σ → 0.71σ`** + PBH $S_8=0.7850$ | `DESI DR2` + `CMB` + weak lensing (`0.00σ`) | ✅ [Frontier 19](verification/nvg_frontier19_desi_w0wa_s8_cuscuton.py) |
| **Quantum Gravity** | Tabletop `BMV` entanglement & `LNGS` bound | $S_{\rm CHSH} = 2.016\text{–}2.828 > 2$ (LOCC control $\le 2$); passes `LNGS` | Upcoming `BMV` (2030s), Gran Sasso `LNGS` | 📐 [Frontier 24](verification/nvg_frontier24_bmv_entanglement_penrose_diosi.py) |

### 3.2 Honest Boundaries: Null Results, Open Tensions & Retired Claims

| Category | Observable / Topic | Honest Result & Exact Constraint | Status & Link |
|---|---|---|---|
| **Honest Null** | 2nd QCD supernova neutrino burst | Peak core temperature $T_{\max} = 132.6\text{ MeV} < T_{\rm CEP} = 145\text{ MeV}$ — **no 2nd burst predicted** | ⚪ [Frontier 17](verification/nvg_frontier17_pns_supernova_neutrino_burst.py) |
| **Honest Null** | $^{229}\mathrm{Th}$ clock for $53\,\mu\mathrm{eV}$ $\theta$-DM | Quadratic shift $3.74\times 10^{-36}$ sits `14.4` decades below `1e-21` — `12.802 GHz` haloscopes win | ⚪ [Frontier 23](verification/nvg_frontier23_th229_nuclear_clock_vacuum_drift.py) |
| **Honest Null** | Natural BNS $r$-process synthesis of $Z=120$ | Neutron-induced fission ($B_f < S_n$) hits wall at **$Z_{\rm wall} = 116$** — mergers cannot make $Z=120$ | ⚪ [Frontier 25](verification/nvg_frontier25_beyond_z120_end_periodic_table_rprocess.py) |
| **Honest Null** | Canonical vacuum drift & WD cooling | Clock drift $\sim 2.7\times 10^{-52}\,\mathrm{yr}^{-1}$, WD age shift $-1.8\times 10^{-6}$ (unobservably small) | ⚪ [Frontier 23](verification/nvg_frontier23_th229_nuclear_clock_vacuum_drift.py) |
| **Conditional / Runtime** | Canonical runtime NS chain & legacy `I-Love-Q` | Conditional / in-sample TOV chain: $M_{\max}=2.048\,M_\odot$, $R_{1.4}=12.550$ km, $\Lambda_{1.4}=519.4$, $\chi_\nu^2=0.684$; legacy [nvg_iloveq_plot.py](verification/nvg_iloveq_plot.py) is **transform-only** | ⚙️ [run_nvg_suite.py](verification/run_nvg_suite.py) · [nvg_joint_ns_inference.py](verification/nvg_joint_ns_inference.py) |
| **Tension / Open** | `PREX-2 / CREX`, $S_8$ growth & Genesis $H_0$ | Skin band `0.17–0.20 fm` ($\chi^2=4.8\text{–}5.3$); canonical runtime gives $S_8 \approx 0.851$ (without PBH drag); low-$\ell$ CMB lite check is **not the Planck likelihood** | ⚠️ [Bridge 9B](verification/nvg_unified_nuclear_benchmarks_bridge.py) · [nvg_s8_tension_check.py](verification/nvg_s8_tension_check.py) · [nvg_cmb_lowl_refit.py](verification/nvg_cmb_lowl_refit.py) |
| **Conditional / Gap** | `LZ 248 keV` & SN1987A dark-photon scan | $0.78 / 1.25\text{ GeV}$ modes fail `248 keV` (needs $\ge 70.7\text{ GeV}$); SN1987A scan is conditional sensitivity only and establishes **no evidence** without transport/likelihood | ⚙️ [LZ audit](docs/reports/NVG_LZ_248KEV_AUDIT_RU.md) |
| **Retired** | `PTA / NANOGrav` & `JWST 4^N` SMBH claims | Retired: bounce signal lies in $\mu\mathrm{Hz}$ (`~3e5` PTA deficit); **Object-level JWST seeding is retired** (**no machine-readable** catalogue or likelihood) | ❌ [P1-S3](verification/P1-S3-pbh-nanograv-audit.json) · [nvg_prospective_falsification_reach.py](verification/nvg_prospective_falsification_reach.py) |
| **Retired** | Legacy melting $(w_0,w_a)$, barotropic $g$-modes, `FRB / DNA` | Retired: former claims withdrawn; quantum foundations (Madelung/Bell) are a QM representation, not a derivation | ❌ [nvg_cooling_gmode_dependency_audit.py](verification/nvg_cooling_gmode_dependency_audit.py) · [nvg_bell_from_action.py](verification/nvg_bell_from_action.py) |

### 3.3 Full Index: 12 Bridges & 26 Frontiers (`Cycles 1–10`)

<details>
<summary>Expand detailed ledger of all Bridges (1–11) and Frontiers (1–26)</summary>

Detailed cycle reports: [Cycle 1 (Bridges 1–4)](docs/unified/NVG_UNIFIED_SYSTEM_BRIDGE_2026_11_26_RU.md), [Cycle 2 (Bridges 5–7)](docs/unified/NVG_UNIFIED_SYSTEM_CYCLE2_2026_11_26_RU.md), [Cycle 3 (Bridge 8)](docs/unified/NVG_UNIFIED_SYSTEM_CYCLE3_2026_11_26_RU.md), [Cycle 4 (Bridges 9A–9B)](docs/unified/NVG_UNIFIED_SYSTEM_CYCLE4_2026_11_26_RU.md), [Cycle 5 / Paper 2 (Bridge 10)](docs/unified/NVG_PAPER2_TRACE_ANOMALY_DILATON_2026_11_28_RU.md), [Cycle 6 / Paper 3 (Bridge 11)](docs/unified/NVG_PAPER3_HIC_BNS_THERMAL_2026_11_28_RU.md), [Cycle 7 / Papers 4–6 (`Frontiers 1–6`)](docs/unified/NVG_SIX_FRONTIERS_CALCULATIONS_2026_11_28_RU.md), [Cycle 8 / Papers 7–9 (`Frontiers 7–14`)](docs/unified/NVG_CYCLE8_EIGHT_FRONTIERS_2026_11_28_RU.md), [Cycle 9 / Papers 10–11 (`Frontiers 15–20`)](docs/unified/NVG_CYCLE9_SIX_FRONTIERS_2026_11_30_RU.md), [Frontier 21 (`Z=120`)](docs/unified/NVG_FRONTIER21_Z120_OPTIMAL_ROUTES_2026_11_30_RU.md), [Cycle 10 / Papers 12–13 (`Frontiers 22–26`)](docs/unified/NVG_CYCLE10_FIVE_FRONTIERS_2026_11_30_RU.md).

| Block | Physics Scope | Key Verified Highlight | Producer / Test Suite |
|---|---|---|---|
| **Bridges 1–3** | Vector melting, bounded EOS & 8 `Bridge 8` survivors | $b_6 > 0$, $\zeta_{\rm RMF}=0.0165$, $M_{\max}=2.097\,M_\odot$, $\Lambda_{1.4}=577.6$, $c_s^2 \le 0.437$ | [nvg_unified_primary_gate_pairing_bridge.py](verification/nvg_unified_primary_gate_pairing_bridge.py) |
| **Bridges 4–5, 9B** | Magic nuclei, `Sn100..Sn134` & 5-RMF benchmark | `O16..Pb208` at $k_{\rm fin,nuc}=0$; BCS collapse $N=50,82$; sole `Vac+NS` winner | [nvg_unified_dirac_hartree_probe.py](verification/nvg_unified_dirac_hartree_probe.py) · [nvg_unified_nuclear_benchmarks_bridge.py](verification/nvg_unified_nuclear_benchmarks_bridge.py) |
| **Bridges 6–8, 9A** | Thermal Schur–Ward, Hartle, BH core & NS crust | Ward $4.4\times 10^{-15}$; `I-Love-Q` `0.07%–0.21%`; $n_t^{\rm dyn}=0.0785$, Cowling $f/g_1/g_2$ | [nvg_unified_thermal_response_bridge.py](verification/nvg_unified_thermal_response_bridge.py) · [nvg_unified_ns_microphysics_bridge.py](verification/nvg_unified_ns_microphysics_bridge.py) |
| **Bridges 10–11** | Trace anomaly, YM dilaton, `RHIC BES`, `HotQCD`, hot BNS | $\Delta=+0.0108$, $d_c=0.1138 < 0.20$; $\kappa\sigma^2 \to 0.087$; $M_{\max}(40\,\mathrm{MeV})=2.155\,M_\odot$ | [nvg_unified_trace_anomaly_dilaton_bridge.py](verification/nvg_unified_trace_anomaly_dilaton_bridge.py) · [nvg_unified_hic_bns_thermal_bridge.py](verification/nvg_unified_hic_bns_thermal_bridge.py) |
| **Frontiers 1–6** | Bounce no-go, $Z=120$, GR $f$-modes, Hayward QNMs, `HADES`, `NVG-Bench` | No-go bypass; $Z=120$ peak; GR $f$-modes `1.6–2.0 kHz`; $\ell_{\rm NVG}=2.202$ km; `10/10` | [test_nvg_six_frontiers.py](verification/test_nvg_six_frontiers.py) |
| **Frontiers 7–14** | `O1–O4b` echoes, `448 uHz`, `SU(3)`, $Z=120$ fission, `Cas A`, `CEP`, $\nu$–$\theta$ | `240`-event $p_{\rm KS}=0.955$; `447.7 uHz` comb; $^{304}120$ $+40.3$ dec.; $\Sigma m_\nu=58.68$ meV | [test_nvg_cycle8_frontiers.py](verification/test_nvg_cycle8_frontiers.py) |
| **Frontiers 15–20** | Israel/Large-$D$, ergoregion, `SN 1987A`, `ET/CE`, `DESI`, $Z=120$ fb | $M_{\rm baby}=0.7455\,M_\odot$; `GW170817` vs `GW190425`; `DESI` `2.62σ -> 0.71σ`; `138.5 fb` | [test_nvg_cycle9_frontiers.py](verification/test_nvg_cycle9_frontiers.py) |
| **Frontiers 21–26** | $Z=120$ routes, Page plateau, $^{229}\mathrm{Th}$, `BMV/LNGS`, $Z=122\text{–}130$, QPOs | `3.07 d/ev` (`50Ti+249Cf`); Page `6.88%`; $S_{\rm CHSH}\to 2.828$; $Z_{\rm wall}=116$; QPO `25 / 446 Hz` | [test_nvg_frontier21_z120_optimal_routes.py](verification/test_nvg_frontier21_z120_optimal_routes.py) · [test_nvg_cycle10_frontiers.py](verification/test_nvg_cycle10_frontiers.py) |

</details>

---

## 4. Top Falsifiable Predictions (How to Prove or Falsify NVG)

All items below are **quantitative forward forecasts** with zero current observational confirmation:

| # | Experiment / Facility | Sharp NVG Forecast | Falsification Criterion | Script |
|---|---|---|---|---|
| 1 | **Dubna / LBNL ($Z=120$ synthesis)** | $^{50}\mathrm{Ti}+{}^{249}\mathrm{Cf}\to{}^{299}120^*+4n$: **`138.5 fb`** (`3.07 d/event` at `6 pmuA`), cliff at $Z=122$ (`<= 30 ab`) | Persistent non-detection below `~20 fb` under design luminosity | [nvg_frontier20](verification/nvg_frontier20_z120_synthesis_cross_sections.py) · [nvg_frontier21](verification/nvg_frontier21_z120_optimal_synthesis_routes.py) · [nvg_frontier25](verification/nvg_frontier25_beyond_z120_end_periodic_table_rprocess.py) |
| 2 | **Einstein Telescope / CE (BNS)** | Post-merger peak **`f_peak = 2.478 kHz`** (`ET` 27.8 Mpc / `CE` 32.2 Mpc), ejecta `0.031–0.076 M_sun` | Direct $f_{\rm peak}$ outside the $2.3\text{–}2.7$ kHz window | [nvg_frontier18](verification/nvg_frontier18_bns_postmerger_gw170817.py) |
| 3 | **Haloscopes (`ORGAN` / dielectric)** | Narrow axion line **$m_\theta = 52.95\,\mu\mathrm{eV}$**, **$f_\theta = 12.802\text{ GHz}$** ($f_{\rm DM}=0.24$, KSVZ/DFSZ) | Targeted `12.8 GHz` scan ruling out KSVZ benchmark | [nvg_frontier14](verification/nvg_frontier14_neutrino_axion_light_sector.py) · [nvg_theta_haloscope_design.py](verification/nvg_theta_haloscope_design.py) |
| 4 | **`CMB-S4` · `Project 8` · $0\nu\beta\beta$** | Neutrino triangle: **$\Sigma m_\nu = 58.68$ meV**, $m_\beta = 8.82$ meV, $m_{\beta\beta} = 1.44\text{–}3.66$ meV | Robust $\Sigma m_\nu < 45$ meV (even with $w_0 w_a$) or inverted ordering | [nvg_frontier14](verification/nvg_frontier14_neutrino_axion_light_sector.py) · [nvg_frontier19](verification/nvg_frontier19_desi_w0wa_s8_cuscuton.py) |
| 5 | **`μAres` / `LISA` & `LiteBIRD`** | Bounce GW comb at **`447.7 uHz`**; suppressed primordial tensor ratio **`r(l < 10) < 0.001`** | `LiteBIRD` $r > 0.001$ or excluded $\beta/H$ bounce comb | [nvg_frontier8](verification/nvg_frontier8_cosmological_gw_comb_muares.py) · [nvg_litebird_prediction.py](verification/nvg_litebird_prediction.py) |
| 6 | **Tabletop `BMV` Quantum Gravity** | Micro-diamond entanglement **$S_{\rm CHSH} = 2.016\text{–}2.828 > 2$**, zero $U(1)_B$ force, zero `LNGS` heating | Classical separability ($S_{\rm CHSH} \le 2$) under clean isolation | [nvg_frontier24](verification/nvg_frontier24_bmv_entanglement_penrose_diosi.py) |
| 7 | **$^{229}\mathrm{Th}$ Nuclear Clock ($10^{-19}\text{ yr}^{-1}$)** | Canonical null (`2.7e-52`), while reaching DE-mixing **$|\zeta_{W,\rm DE}| \ge 6.4\times 10^{-14}$** (`3e5×` gain) | Anomalous drift without $\zeta_{W,\rm DE}$ or broken K-calibration | [nvg_frontier23](verification/nvg_frontier23_th229_nuclear_clock_vacuum_drift.py) |
| 8 | **Magnetars & `ET` Continuous GWs** | Torsional QPOs **`25.0 Hz` / `446.2 Hz`** (`17.7–30.0 Hz`), $B_{\rm break}=2.14\times 10^{15}$ G; `Crab/Vela` $h_0 \le 2.2\times 10^{-26}$ | Crustal QPO mismatch or CW exceeding `UCB` ceiling | [nvg_frontier26](verification/nvg_frontier26_magnetar_qpos_crust_mountains_cw.py) |
| 9 | **`HADES` / `CBM` / `NICA` & `RHIC BES-II`** | $\rho$-meson pole $\ge 755$ MeV (Arch. A, `81.5×` Brown–Rho); $S_{\rm CHSH} \to 0$ above $T_c=157$ MeV | Pole $< 715$ MeV (unshifted) or persistent $S > 2$ above $T_c$ | [HADES_PREREGISTRATION.md](verification/HADES_PREREGISTRATION.md) · [nvg_rhic_bell_test.py](verification/nvg_rhic_bell_test.py) |
| 10 | **`LISA EMRI`, `O4+` Stack & `SKA`** | `0` tidal-heating cycles (vs. ~32 Kerr); mass-gap ergoregion $2.6\text{–}6.1\,M_\odot$; `I-Love-Q` `PSR J0737-3039A` | Kerr ~32-cycle lag on a horizonless mass-gap candidate | [nvg_frontier4](verification/nvg_frontier4_hayward_qnm_shadow_lisa.py) · [nvg_frontier16](verification/nvg_frontier16_kerr_hayward_ergoregion_stability.py) |

---

## 5. Model Architecture & Technical Audits

Built around the QCD vacuum mass budget $W_0 = 859 \pm 8$ MeV, the maintained repository partitions into three sectors with explicit mathematical boundaries:

1. **Dense Nuclear Matter (VMF) & Finite Nuclei:** The unmodified one-component `source_complete` action does not saturate or bind finite Thomas–Fermi droplets ([Q4 audit](docs/reports/NVG_SOURCE_COMPLETE_Q4_DROPLET_AUDIT_RU.md), [NN audit](docs/reports/NVG_SOURCE_COMPLETE_NN_STATIC_AUDIT_RU.md), [S-wave threshold](docs/reports/NVG_SOURCE_COMPLETE_FORMAL_SWAVE_THRESHOLD_AUDIT_RU.md)). Extending the scalar potential to sixth order ($b_6 > 0$) with quartic vector melting (**Bridges 1–5**) resolves this gap and predicts 6 doubly-magic nuclei + `Sn100..Sn134` at $k_{\rm fin,nuc} = 0$.
2. **Density-Tail Universality & Finite-Temperature Response:** For regular potentials $U \sim a W^p$, the asymptotic limit satisfies $\lim(P/\varepsilon) = \lim(dP/d\varepsilon) = \max(1/3, (p-2)/(p+2))$ ([report](docs/reports/NVG_DENSITY_UNIVERSALITY_RU.md)). At $T > 0$, **160 + 32** complex thermal response rows and **32** composition-Hessian rows satisfy full 5×5 Schur-Hessian Ward identities to $10^{-15}$ ([thermal master response](docs/reports/NVG_THERMAL_MASTER_RESPONSE_RU.md), [composition Hessian](docs/reports/NVG_THERMAL_COMPOSITION_HESSIAN_RU.md)).
3. **Cosmology, Regular Core & Practical Engineering Audit:** Includes the conditional type-II vortex sector ($\beta = 2.53 > 1$, [report](docs/reports/NVG_SOURCE_COMPLETE_CONDITIONAL_VORTEX_SECTOR_AUDIT_RU.md)), minimal vacuum kinematic closure ([report](docs/reports/NVG_SOURCE_COMPLETE_MINIMAL_VACUUM_CLOSURE_AUDIT_RU.md)), and the zero-weight [practical energy audit](verification/nvg_generator_practical_audit.py) ([Russian report](verification/NVG_GENERATOR_PRACTICAL_AUDIT_RU.md)), which rejects unsupported vacuum/over-unity claims and retains only a configurable waste-heat Seebeck thermoelectric model.

---

## 6. Quick Start & Reproducible Verification

The canonical scientific contour runs on **Python 3.12** using [requirements.txt](requirements.txt) and [constraints-python312.txt](constraints-python312.txt) (`NumPy 1.26.4`, `SciPy 1.13.1`, `mpmath 1.3.0`, `PyCBC`).

```bash
# 1. Create a Python 3.12 environment and install pinned dependencies
python3.12 -m venv .venv-research
.venv-research/bin/python -m pip install -r requirements.txt -c constraints-python312.txt
.venv-research/bin/python -m pip check

# 2. Run the standalone 10-gate NVG-Bench cross-scale scorecard (~4 s for NVG-Bridge8)
python3 -B -m nvg_bench

# 3. Run the canonical scientific verification front door (identical to GitHub Actions)
.venv-research/bin/python verification/run_verification.py
```

### What [`verification/run_verification.py`](verification/run_verification.py) Verifies
1. **Registry & Manifest Provenance:** Validates [`verification/registry.json`](verification/registry.json), [`verification/data/provenance.json`](verification/data/provenance.json), and [`verification/artifact_manifest.json`](verification/artifact_manifest.json).
2. **Predictive Integration Ledger (`P4-S1`):** Runs [`nvg_predictive_research_ledger.py`](verification/nvg_predictive_research_ledger.py) to authenticate live producers and artifacts fail-closed.
3. **Canonical Runtime Ledger:** Executes [`verification/run_nvg_suite.py`](verification/run_nvg_suite.py) and writes [NVG_FINAL_REPORT.md](docs/reports/NVG_FINAL_REPORT.md).
4. **Full Semantic Pytest Suite:** Runs `python -m pytest -q verification` across all test suites.

*(The separate [`verification/run_all_checks.py`](verification/run_all_checks.py) script is a process-only smoke harness and does not constitute scientific evidence.)*

<details>
<summary>Focused commands for Cycles 7–10 (Frontiers 1–26) and Paper 4–13 Figure Generation</summary>

```bash
# Cycles 7–10: Frontiers 1–26 & NVG-Bench regression suites
python3 -B -m pytest -q verification/test_nvg_six_frontiers.py verification/test_nvg_cycle8_frontiers.py verification/test_nvg_cycle9_frontiers.py verification/test_nvg_frontier21_z120_optimal_routes.py verification/test_nvg_cycle10_frontiers.py
python3 -B -m nvg_bench --models NVG-Bridge8 FSUGold IU-FSU FSUGarnet NL3 FSUGold2

# Regenerate vector PDF + 300-DPI PNG figures for Papers 4–13
python3 -B verification/nvg_paper4_nonsingular_gravity_figures.py
python3 -B verification/nvg_paper5_realtime_fmodes_hades_figures.py
python3 -B verification/nvg_paper6_superheavy_nvgbench_figures.py
python3 -B verification/nvg_paper7_gw_combs_echo_o4_figures.py
python3 -B verification/nvg_paper8_qcd_cep_ns_dynamics_figures.py
python3 -B verification/nvg_paper9_deformed_z120_light_sector_figures.py
python3 -B verification/nvg_paper10_baby_universe_ergoregion_desi_figures.py
python3 -B verification/nvg_paper11_pns_bns_z120_synthesis_figures.py
python3 -B verification/nvg_paper12_hawking_th229_bmv_figures.py
python3 -B verification/nvg_paper13_z120_beyond_magnetar_figures.py
```

</details>

---

## 7. Repository Structure

```text
NVG-Research/
├── README.md                              # English overview (this file)
├── README_RU.md                           # Russian overview
├── nvg_bench/                             # Standalone 10-gate cross-scale benchmark package (python -m nvg_bench)
├── docs/
│   ├── unified/                           # Unified cycle reports (Cycles 1–10: Bridges 1–11 & Frontiers 1–26)
│   └── reports/                           # Standalone audits, PUBLICATION_STATUS.md, NVG_FINAL_REPORT.md
├── verification/                          # Executable physics, Bridges 1–11, Frontiers 1–26, figure scripts, tests
│   ├── run_verification.py                # Canonical CI scientific front door
│   ├── run_nvg_suite.py                   # Canonical runtime ledger (TOV + Hinderer)
│   ├── nvg_predictive_research_ledger.py  # P4-S1 fail-closed integration ledger
│   ├── registry.json                      # Script, test & artifact role index
│   ├── artifact_manifest.json             # SHA-256 digests of generated artifacts
│   ├── data/                              # Input catalogues and provenance.json
│   └── nvg_*.py / test_*.py               # Physics modules, bridges, frontiers & pytest suites
├── preprints/                             # Papers 1–13 (REVTeX 4.2 TeX/PDF + 52 vector/PNG figures)
├── article/                               # Published papers and supporting documents
├── visualization/                         # Interactive 3D HTML dashboards
├── requirements.txt                       # Python dependencies
└── constraints-python312.txt              # Pinned package versions (NumPy 1.26.4, SciPy 1.13.1, etc.)
```

---

## 8. Historical Preprints (Zenodo)

<details>
<summary>Archived preprint bibliography (not current runtime evidence)</summary>

Published titles and links are retained as a historical bibliography (not current runtime evidence). Their conclusions are not automatically results of the current executable model.

- [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20214457-blue.svg)](https://doi.org/10.5281/zenodo.20214457) *Lattice Sigma Terms as an Anchor for the Dense Nuclear Matter Equation of State*
- [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20269567-blue.svg)](https://doi.org/10.5281/zenodo.20269567) *Analytic Derivation of the Dense Matter Equation of State and Maximum Neutron Star Mass via QCD Vacuum Condensate Phase Transitions*
- [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20269725-blue.svg)](https://doi.org/10.5281/zenodo.20269725) *Geometric Truncation of Low-Multipole CMB Power and Null B-Mode Prediction from a QCD-Scale Euclidean Instanton Bounce*
- [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20269816-blue.svg)](https://doi.org/10.5281/zenodo.20269816) *A Discrete Cyclic Mass Hierarchy 4^N for Primordial Black Holes: Bridging Asteroid-Mass Dark Matter to Early JWST Heavy Seeds*
- [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20270025-blue.svg)](https://doi.org/10.5281/zenodo.20270025) *Resolution of the Slow-Rotating Magnetar Paradox via QCD Vacuum Permeability Phase Transitions*
- [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20270202-blue.svg)](https://doi.org/10.5281/zenodo.20270202) *Eliminating the Observer Effect: Wave Function Collapse as Deterministic Topological Reconnection in a Condensate Vacuum*
- [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20463836-blue.svg)](https://doi.org/10.5281/zenodo.20463836) *Neutron Star Structure from a Single QCD Parameter: Equation of State, Tidal Deformability, and Cooling Threshold in the Null-Vector Gravity Framework*
- [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20473318-blue.svg)](https://doi.org/10.5281/zenodo.20473318) *Dynamics of the QCD Vacuum Condensate Amplitude in Dense Matter and Cosmology* (historical proposal; vector energy diverges as $W^{-2}$ in the maintained `source_complete` action, so $2.05\,n_0$ density melting/bounce is unsupported)
- [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20476890-blue.svg)](https://doi.org/10.5281/zenodo.20476890) *Seven Results of the Vacuum Condensate: From Nuclear Matter to Quantum Mechanics* (Madelung & Einstein–Cartan illustrations; no torsion sector exists in the maintained action)
- [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20485836-blue.svg)](https://doi.org/10.5281/zenodo.20485836) *Resolution of the Hyperon Puzzle via QCD Vacuum Condensate Melting in the NVG/VMF Framework* (no complete beta-equilibrated EOS or likelihood is implemented in the maintained repo)
- [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21812161-blue.svg)](https://doi.org/10.5281/zenodo.21812161) *A Point-Like Dark-Matter Target at 12.8 GHz from a QCD-Anchored Vacuum Condensate: Theory and Haloscope Test Protocol* (conditional target parameterized by $c_\nu$; reproduced in [nvg_theta_haloscope_design.py](verification/nvg_theta_haloscope_design.py))

</details>

---

## Author

**Oleg Kirichenko** — Independent Researcher — urevich55@gmail.com

## License

MIT License — see [LICENSE](LICENSE) for details.
