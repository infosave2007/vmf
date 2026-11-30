# Null-Vector Gravity (NVG) & Vacuum Mass Fraction (VMF) Framework

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-green.svg)](https://python.org)
[![CI Build & Verification](https://github.com/infosave2007/vmf/actions/workflows/verify.yml/badge.svg)](https://github.com/infosave2007/vmf/actions/workflows/verify.yml)

**Русская версия:** [README_RU.md](README_RU.md) · **Publication Status & Provenance Policy:** [PUBLICATION_STATUS.md](docs/reports/PUBLICATION_STATUS.md)

**NVG / VMF** is a covariant vacuum-condensate effective field theory (featuring a $U(1)_B$ vector field and a scalar/cuscuton condensate) bridging dense nuclear matter, finite nuclei, finite-temperature Ward identities, neutron-star structure (TOV + 1st/2nd-order Hartle), and nonsingular QCD-scale bounce cosmology with **zero parameter refitting between sectors**.

> [!IMPORTANT]
> **Scientific Boundary (`evidence_weight = 0.0`):** Every computational audit and cross-sector bridge carries zero independent empirical evidence weight. This README strictly separates: (1) mathematically closed zero-refit bridges, (2) conditional/in-sample comparisons with data, (3) forward falsifiable forecasts, and (4) explicit tensions, blocked mechanisms, and retired hypotheses. See [PUBLICATION_STATUS.md](docs/reports/PUBLICATION_STATUS.md) and [verification/registry.json](verification/registry.json).

### Contents
1. [Published Preprint Series (Papers 1–13, Zenodo)](#1-published-preprint-series-papers-113-zenodo)
2. [Key Results: Matches, Tensions & Status Ledger](#2-key-results-matches-tensions--status-ledger)
3. [Key Falsifiable Predictions (Forward Forecasts)](#3-key-falsifiable-predictions-forward-forecasts)
4. [Model Architecture & Technical Audits](#4-model-architecture--technical-audits)
5. [Quick Start & Reproducible Verification](#5-quick-start--reproducible-verification)
6. [Repository Structure](#6-repository-structure)
7. [Historical Preprints (Zenodo)](#7-historical-preprints-zenodo)

---

## 1. Published Preprint Series (Papers 1–13, Zenodo)

All thirteen REVTeX 4.2 manuscripts test the **exact same frozen two-condensate Lagrangian** (`NVG-Bridge8`, $k_{\rm fin,nuc} = 0$, zero refitting between sectors) with reproducible figure scripts and vector figures archived under `preprints/`. Every quantitative claim carries `evidence_weight = 0.0` (`observed_likelihood = None`).

| # | Manuscript & Scope | Core Highlight (Zero-Refit) | Preprint / Figures | Zenodo DOI |
|---|---|---|---|---|
| **Paper 1** | *Zero-Refit Nuclear Structure, Finite-$T$ Ward Identities & Compact Stars* (`Bridges 1–9B`) | Bounded-below two-condensate EOS (`M_max = 2.093 M_sun`, `R_1.4 = 12.95 km`, `Lambda_1.4 = 575.3`), 6 doubly-magic nuclei at $k_{\rm fin,nuc}=0$, `Sn100..Sn134` chain, exact $10^{-15}$ Hartle `I-Love-Q` & thermal Ward closure | [PDF](preprints/NVG_Zero_Refit_Nuclear_NS_Paper.pdf) · [TeX](preprints/NVG_Zero_Refit_Nuclear_NS_Paper.tex) · [Figs](preprints/figures_unified_paper) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24569907-blue.svg)](https://doi.org/10.5281/zenodo.24569907) |
| **Paper 2** | *Near-Conformal Neutron-Star Cores Without Deconfinement* (`Bridge 10`) | Positive central trace anomaly ($\Delta = +0.0108$), near-conformal cores ($d_c = 0.1138 < 0.20$, $\gamma = 1.351 < 1.75$) without quark deconfinement, Stueckelberg $W$-lock vs. 83% chiral drop, 1-loop YM dilaton (`6/6` sole winner) | [PDF](preprints/NVG_Near_Conformal_Cores_Without_Deconfinement_Paper2.pdf) · [TeX](preprints/NVG_Near_Conformal_Cores_Without_Deconfinement_Paper2.tex) · [Figs](preprints/figures_paper2_trace_anomaly) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24628701-blue.svg)](https://doi.org/10.5281/zenodo.24628701) |
| **Paper 3** | *Heavy-Ion Cumulants, Lattice-QCD HRG & Hot BNS Mergers* (`Bridge 11`) | RHIC BES $\kappa\sigma^2: 0.904 \to 0.087$ & $S\sigma = 0.786$ peak; HotQCD $\mu_B=0$ match ($1.3\%\text{–}6.7\%$, $T \le 140$ MeV) + tricritical $x_s^{\rm crit}\approx 0.68$; CPL $\Gamma_{\rm th}$ (`0.36%`) & $T=60$ MeV Stueckelberg survival ($M_{\max}=2.155\,M_\odot$) | [PDF](preprints/NVG_HIC_Cumulants_Lattice_BNS_Merger_Paper3.pdf) · [TeX](preprints/NVG_HIC_Cumulants_Lattice_BNS_Merger_Paper3.tex) · [Figs](preprints/figures_paper3_hic_bns) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24630004-blue.svg)](https://doi.org/10.5281/zenodo.24630004) |
| **Paper 4** | *Nonsingular Bounce Cosmology & Regular Hayward Black Holes* (`Frontiers 1 + 4`) | Symbolic Horndeski no-go bypass ($\mathcal{L}_X + 2X\mathcal{L}_{XX} \equiv 0$, $Q_{S,\min}=1.505$, Wronskian $<1.9\times 10^{-9}$) + LiteBIRD $\ell < 10$ cutoff; Hayward $\ell_{\rm NVG}=2.202$ km ($M_{\rm crit}=1.937\,M_\odot$), $-5.03\%$ shadow shift, WKB3 vs. `1+1D` TD QNMs (`0.11%–1.13%`) & LISA EMRI null | [PDF](preprints/NVG_Nonsingular_Bounce_Hayward_QNM_Paper4.pdf) · [TeX](preprints/NVG_Nonsingular_Bounce_Hayward_QNM_Paper4.tex) · [Figs](preprints/figures_paper4_nonsingular_gravity) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24633046-blue.svg)](https://doi.org/10.5281/zenodo.24633046) |
| **Paper 5** | *Full-GR Neutron-Star $f$-Modes, Hyperon $g_1$ Jump & HADES Dileptons* (`Frontiers 3 + 5`) | Outgoing-wave GR $f$-modes ($1.598\text{–}1.993$ kHz, `0.01%–0.10%` $f$-Love, exact Cowling shift); $SU(6)$ hyperons + $+206.2$ Hz $g_1$ jump; $5\times 5$ Schur–Ward ($<6\times 10^{-14}$), Architecture A (`81.54×` Brown–Rho at $820$ MeV) & $\zeta/\eta = 1.522$ near $T_c$ | [PDF](preprints/NVG_Realtime_GR_Fmodes_HADES_Dileptons_Paper5.pdf) · [TeX](preprints/NVG_Realtime_GR_Fmodes_HADES_Dileptons_Paper5.tex) · [Figs](preprints/figures_paper5_realtime_fmodes_hades) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24633051-blue.svg)](https://doi.org/10.5281/zenodo.24633051) |
| **Paper 6** | *Zero-Refit Superheavy Island ($Z=120$) & `NVG-Bench` 10-Gate Suite* (`Frontiers 2 + 6`) | Unfitted Dirac–Hartree–BCS peaks at $Z=120$ ($N=184$ $\delta_{2p}=4.613$ MeV, doubly-magic $N=172$ $\delta_{2p}=6.975$ MeV) + $^{304}120$ $\alpha$-chains; open `nvg_bench` scorecard: **`NVG-Bridge8` `10/10` (`4.02 s`)** vs. 5 standard RMFs (`5–8/10`) | [PDF](preprints/NVG_Superheavy_Z120_NVGBench_Paper6.pdf) · [TeX](preprints/NVG_Superheavy_Z120_NVGBench_Paper6.tex) · [Figs](preprints/figures_paper6_superheavy_nvgbench) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24633053-blue.svg)](https://doi.org/10.5281/zenodo.24633053) |
| **Paper 7** | *Gravitational-Wave Combs: $1+1$D Echoes, 240-Event O1–O4b Stack & $448\,\mu\mathrm{Hz}$ Cosmological Comb* (`Frontiers 7 + 8`) | Emergent $R_{\rm eff}=0.35\text{–}0.59$ echoes ($\Delta f=423\text{–}837$ Hz) & Kerr–Hayward $M_{\rm crit}(0.9)=6.10\,M_\odot$ reconciling the 240-event O1–O4b null ($M_f \ge 7.20\,M_\odot$, $p_{\rm KS}=0.955$, P2-S3 $A_{90}=0.0333$); exact $O(3)$ dilaton bounce $\beta/H=12{,}663$ peaking at $447.7\,\mu\mathrm{Hz}$ for $\mu\mathrm{Ares}$ & LISA | [PDF](preprints/NVG_GW_Combs_Echoes_O4Stack_muAres_LISA_Paper7.pdf) · [TeX](preprints/NVG_GW_Combs_Echoes_O4Stack_muAres_LISA_Paper7.tex) · [Figs](preprints/figures_paper7_gw_combs_echo_o4) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24635513-blue.svg)](https://doi.org/10.5281/zenodo.24635513) |
| **Paper 8** | *Polyakov--HotQCD ($9/9$), Critical Endpoint, $\mathrm{SU}(3)$ Hyperons, Cas~A Cooling & Glitches* (`Frontiers 9, 11, 12, 13`) | Unchanged $T=0$ matter ($\Phi(30)=10^{-4}$), $9/9$ HotQCD match ($130\text{–}400$ MeV) + CEP $(145, 600)$ MeV; $\mathrm{SU}(3)$ trade-off ($1.966\,M_\odot$ $g_1=467$ Hz vs. $2.080\,M_\odot$); Cas~A $3.78\%$/dec + $M_{\rm dUrca}=1.917\,M_\odot$; Kepler $\ge 779.5$ Hz & Vela entrainment $m_n^*/m_n \le 3.081$ | [PDF](preprints/NVG_Polyakov_QCD_CEP_NS_Cooling_Hyperons_Paper8.pdf) · [TeX](preprints/NVG_Polyakov_QCD_CEP_NS_Cooling_Hyperons_Paper8.tex) · [Figs](preprints/figures_paper8_qcd_cep_ns_dynamics) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24635516-blue.svg)](https://doi.org/10.5281/zenodo.24635516) |
| **Paper 9** | *Quadrupole-Deformed $Z=120$ Fission Barriers & Cornered $\nu$--$\theta$ Light Sector* (`Frontiers 10 + 14`) | $\beta_2$-relaxed $^{294}\mathrm{Og}$ ($1.874$ MeV RMS), nearly spherical $^{304}120$ $B_f=8.365$ MeV ($+40.3$ dec. SF margin); $\Sigma m_\nu=58.68$ meV ($2.62\sigma$ DESI DR2 pull, CMB-S4), $12.802$ GHz haloscope & planetary PBH superradiance ($10^{-6}\,M_\odot$) | [PDF](preprints/NVG_Deformed_Z120_Fission_Light_Sector_Paper9.pdf) · [TeX](preprints/NVG_Deformed_Z120_Fission_Light_Sector_Paper9.tex) · [Figs](preprints/figures_paper9_deformed_z120_light_sector) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24635518-blue.svg)](https://doi.org/10.5281/zenodo.24635518) |
| **Paper 10** | *Baby-Universe Israel Junctions, Large-$D$ Collapse, Kerr--Hayward Ergoregion & DESI DR2 Cuscuton* (`Frontiers 15, 16, 19`) | BGG $M_{\rm baby}=0.7455\,M_\odot < 1.937\,M_\odot$, branching reset vs. $S_{20}/S_0=2115$, $V_{50}=1.73\times 10^{-13}$, $d_s: 4\to 2$; Kerr--Hayward ergoregion onset $1.937\,M_\odot$ & $\tau_{\rm ergo}=10.4\,\mathrm{s}\text{–}1.47\times 10^5\,\mathrm{s}$; ghost-free cuscuton ($w_0=-0.747, w_a=-0.915$) cutting DESI $\Sigma m_\nu$ pull `2.62σ -> 0.71σ` + PBH drag $S_8=0.7850$ | [PDF](preprints/NVG_Baby_Universes_Ergoregion_DESI_Cuscuton_Paper10.pdf) · [TeX](preprints/NVG_Baby_Universes_Ergoregion_DESI_Cuscuton_Paper10.tex) · [Figs](preprints/figures_paper10_baby_universe_ergoregion_desi) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24677246-blue.svg)](https://doi.org/10.5281/zenodo.24677246) |
| **Paper 11** | *Hot Protoneutron Stars (`SN 1987A`), BNS $f_{\rm peak}$ (`ET/CE`) & Element $Z=120$ Cross Sections* (`Frontiers 17, 18, 20`) | Isentropic PNS $M_{G,\max}(s=4)=2.302\,M_\odot$ & `SN 1987A` $\Delta E_{\rm bind}=2.07\text{–}2.94\times 10^{53}$ erg (no 2nd QCD burst); `GW170817` survival ($M_{\rm thres}=3.190\,M_\odot$), `GW190425` collapse, $f_{\rm peak}=2.478$ kHz (`ET` 27.8 Mpc / `CE` 32.2 Mpc); $^{50}\mathrm{Ti}+{}^{249}\mathrm{Cf}$ $138.5$ fb (`3.1 d/event` at $6\,\mathrm{p}\mu\mathrm{A}$) | [PDF](preprints/NVG_PNS_Supernovae_BNS_PostMerger_Z120_Synthesis_Paper11.pdf) · [TeX](preprints/NVG_PNS_Supernovae_BNS_PostMerger_Z120_Synthesis_Paper11.tex) · [Figs](preprints/figures_paper11_pns_bns_z120_synthesis) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24677256-blue.svg)](https://doi.org/10.5281/zenodo.24677256) |
| **Paper 12** | *Hayward Hawking Plateaus, $^{229}\mathrm{Th}$ Vacuum Drift & Tabletop BMV Quantum Gravity* (`Frontiers 22, 23, 24`) | Exact Davies point $M_{\rm D}=2.516\,M_\odot$, third-law freezing onto $1.937\,M_\odot$ ($S_{\rm Page}$ plateau $6.88\%$), horizonless PBHs ($M<1.937\,M_\odot$); $^{229}\mathrm{Th}$ $3\times 10^5\times$ DE-drift reach vs. $53\,\mu\mathrm{eV}$ $\theta$-DM null (`3.74e-36`); BMV Bell $S_{\rm CHSH}=2.016\text{–}2.828$ vs. LOCC control & `LNGS` Penrose--Di\'osi | [PDF](preprints/NVG_Hawking_Remnants_Th229_BMV_Quantum_Gravity_Paper12.pdf) · [TeX](preprints/NVG_Hawking_Remnants_Th229_BMV_Quantum_Gravity_Paper12.tex) · [Figs](preprints/figures_paper12_hawking_th229_bmv) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24680170-blue.svg)](https://doi.org/10.5281/zenodo.24680170) |
| **Paper 13** | *Optimal $Z=120$ Routes, Superheavy Coulomb Cliff to $Z=130$, $r$-Process Cutoff & Magnetar QPOs* (`Frontiers 21, 25, 26`) | $^{48}\mathrm{Ca}+{}^{257}\mathrm{Fm}$ $103.4$ pb vs. $^{50}\mathrm{Ti}+{}^{249}\mathrm{Cf}$ $0.325$ ev/day (`3.07 d`), 2D $^{249}\mathrm{Cf}$ tip-vs-belly crossover, MNT Pb deficit; Coulomb cliff $138.5\text{ fb}\to 30.2\text{ ab}\to 0.71\text{ ab}$ ($Z=124$) & $r$-process wall $Z_{\rm wall}=116$; `Bridge-9A` QPOs ($\nu_{0,2}=25.0$ Hz, $\nu_{1,2}=446.2$ Hz), $B_{\rm break}=2.14\times 10^{15}$ G & LVK/ET CW bounds | [PDF](preprints/NVG_Z120_Optimal_Beyond_Periodic_Table_Magnetar_QPOs_Paper13.pdf) · [TeX](preprints/NVG_Z120_Optimal_Beyond_Periodic_Table_Magnetar_QPOs_Paper13.tex) · [Figs](preprints/figures_paper13_z120_beyond_magnetar) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24680173-blue.svg)](https://doi.org/10.5281/zenodo.24680173) |

---

## 2. Key Results: Matches, Tensions & Status Ledger

### 2.1 Unified 12-Bridge Covariant System & 26 Computational Frontiers (`zero-refit`, Cycles 1–10)

An auditable cross-sector closure across **12 validated bridges** plus **26 computational frontiers** (Cycles 7–10, `evidence_weight = 0.0`, zero parameter refitting between sectors, **$k_{\rm fin,nuc} = 0$**). Detailed reports: [Cycle 1 (Bridges 1–4)](docs/unified/NVG_UNIFIED_SYSTEM_BRIDGE_2026_11_26_RU.md), [Cycle 2 (Bridges 5–7)](docs/unified/NVG_UNIFIED_SYSTEM_CYCLE2_2026_11_26_RU.md), [Cycle 3 (Bridge 8)](docs/unified/NVG_UNIFIED_SYSTEM_CYCLE3_2026_11_26_RU.md), [Cycle 4 (Bridges 9A–9B)](docs/unified/NVG_UNIFIED_SYSTEM_CYCLE4_2026_11_26_RU.md), [Cycle 5 / Paper 2 (Bridge 10)](docs/unified/NVG_PAPER2_TRACE_ANOMALY_DILATON_2026_11_28_RU.md), [Cycle 6 / Paper 3 (Bridge 11)](docs/unified/NVG_PAPER3_HIC_BNS_THERMAL_2026_11_28_RU.md), [Cycle 7 / Papers 4–6 (`Frontiers 1–6`)](docs/unified/NVG_SIX_FRONTIERS_CALCULATIONS_2026_11_28_RU.md), [Cycle 8 / Papers 7–9 (`Frontiers 7–14`)](docs/unified/NVG_CYCLE8_EIGHT_FRONTIERS_2026_11_28_RU.md), [Cycle 9 / Papers 10–11 (`Frontiers 15–20`)](docs/unified/NVG_CYCLE9_SIX_FRONTIERS_2026_11_30_RU.md), [Frontier 21 (`Z=120` Routes)](docs/unified/NVG_FRONTIER21_Z120_OPTIMAL_ROUTES_2026_11_30_RU.md), [Cycle 10 / Papers 12–13 (`Frontiers 22–26`)](docs/unified/NVG_CYCLE10_FIVE_FRONTIERS_2026_11_30_RU.md).

| Bridge | Sector | Key Numerical Result | Producer / Validator |
|---|---|---|---|
| **Bridge 1** | Quartic vector melting in dense matter (Law 1) | Stabilizes branch without $W \to 0$ collapse at nonzero $n_B > 0$ | [nvg_quartic_vector_melting_audit.py](verification/nvg_quartic_vector_melting_audit.py) |
| **Bridge 2** | Globally bounded two-condensate EOS (Law 2) | Bounded-below scalar sector; $M_{\max} = 2.093\,M_\odot$, $R_{1.4} = 12.95$ km | [nvg_two_condensate_unified_audit.py](verification/nvg_two_condensate_unified_audit.py) |
| **Bridge 3** | Widened $\zeta_{\rm RMF}$ saturation gate (Cycle 3: Bridge 8) | $\zeta_{\rm RMF} \in \{0.0165, 0.0175, 0.0185\}$ yields **8 primary-gate survivors**, winner $\Lambda_{1.4} = 575.3$ | [nvg_unified_primary_gate_pairing_bridge.py](verification/nvg_unified_primary_gate_pairing_bridge.py) |
| **Bridge 4** | Spherical Dirac–Hartree finite nuclei (`zero-refit`, Law 3A) | `O16..Pb208` with zero nuclear refitting: $\text{RMS}(B/A) = 0.236$ MeV, $\text{RMS}(R_{\rm ch}) = 1.44\%$, positive `Ca48/Pb208` skins | [nvg_unified_dirac_hartree_probe.py](verification/nvg_unified_dirac_hartree_probe.py) |
| **Bridge 5** | Tin isotopic chain RH-BCS pairing (Bridge 8) | $C_n = 21.0$ MeV gives exact $\Delta_n = 0$ collapse on doubly-magic `Sn132` and physical gaps on `Sn116/120/124` | [nvg_unified_primary_gate_pairing_bridge.py](verification/nvg_unified_primary_gate_pairing_bridge.py) |
| **Bridge 6** | Finite-$T$ Ward & 5×5 Schur-Hessian thermal response | Exact Ward closure to `4.4e-15` (vs `1.44` failure on inconsistent `ph-only` control) | [nvg_unified_thermal_response_bridge.py](verification/nvg_unified_thermal_response_bridge.py) |
| **Bridge 7** | Independent 1st + 2nd-order Hartle `I-Love-Q` | Direct ODE on `PSR J0737-3039A`: $\bar{I} = 14.69$, $\bar{Q} = 6.74$, `0.07%–0.21%` Yagi–Yunes agreement | [nvg_unified_astrophysics_stability_bridge.py](verification/nvg_unified_astrophysics_stability_bridge.py) |
| **Bridge 8** | Covariant gravity, Hayward BH core & bounce (Laws 3B, 4) | Proves $U(1)_B$ decoupling, anisotropic $P_r = -\varepsilon \neq P_t$ BH interior, and 6-variable cuscuton bounce | [nvg_unified_gravity_bridge_audit.py](verification/nvg_unified_gravity_bridge_audit.py) |
| **Bridge 9A** | Core–crust spinodal, DUrca & Cowling $f/g_1/g_2$-modes | All 8 survivors: $n_t^{\rm dyn} = 0.0785\text{–}0.0901 < n_t^{\rm ther}$, $I_{\rm crust}/I = 3.84\%\text{–}5.16\%$ ($>1.4\%$ Vela), $M_{\rm DUrca} = 1.926\,M_\odot$, $\nu_f = 2.06\text{–}2.36$ kHz, $\nu_{g_1} \approx 200$ Hz, $\nu_{g_2} \approx 126\text{–}128$ Hz (Kelvin & $N^2 \equiv 0$ controls passed) | [nvg_unified_ns_microphysics_bridge.py](verification/nvg_unified_ns_microphysics_bridge.py) |
| **Bridge 9B** | Full `Sn100..Sn134` chain, PREX-2/CREX & live RMF benchmark | 11 Sn isotopes: $N=50, 82$ pairing collapse, $\delta R_{\rm ch}(^{134}\text{Sn}-^{132}\text{Sn}) = +0.0173$ fm (77% of Gorges 2019); sole model among 6 covariant sets passing vacuum boundedness/uniqueness and $M_{\max}\ge 2.08\,M_\odot$, $\Lambda_{1.4}\le 580$ at $k_{\rm fin,nuc}=0$ | [nvg_unified_nuclear_benchmarks_bridge.py](verification/nvg_unified_nuclear_benchmarks_bridge.py) |
| **Bridge 10** | QCD trace anomaly, conformality & 1-loop YM dilaton (Paper 2) | Near-conformality without deconfinement across all 8 survivors: $\Delta(M_{\max}) = +0.0108 > 0$, $d_c = 0.1138 < 0.20$, $\gamma = 1.351 < 1.75$, peak $c_s^2 = 0.437$, exact traceless quartic vector identity ($\le 1.1\times 10^{-15}$), 83% chiral vs 0.14% Stueckelberg-locked $W$, Migdal–Shifman stability ($250\text{–}517$ MeV) & $(T,\mu_B)$ separatrix ($6/6$ sole winner vs 5 RMFs) | [nvg_unified_trace_anomaly_dilaton_bridge.py](verification/nvg_unified_trace_anomaly_dilaton_bridge.py) |
| **Bridge 11** | Heavy-ion cumulants, HotQCD ($\mu_B=0$) & BNS merger thermal EOS (Paper 3) | RHIC BES freeze-out $\kappa\sigma^2: 0.904 \to 0.087$ & $S\sigma$ peak $+0.786$ ($11.5$ GeV); HotQCD $P/T^4, I/T^4$ within $1.3\%\text{–}6.7\%$ below $145$ MeV + resonance tricritical threshold $x_s^{\rm crit}\approx 0.68$; post-merger $\Gamma_{\rm th}$ matches CPL limit to $0.36\%$, Stueckelberg $W/W_0 > 1$ survives $T=60$ MeV, hot TOV $M_{\max}(40\,\mathrm{MeV})=2.155\,M_\odot$ | [nvg_unified_hic_bns_thermal_bridge.py](verification/nvg_unified_hic_bns_thermal_bridge.py) |
| **Frontiers 1–6** | Bounce no-go, superheavy $Z=120$, hyperons + GR $f$-modes, Hayward QNMs, HADES RPA, `NVG-Bench` (Cycle 7) | Cuscuton evades Horndeski no-go ($Q_{S,\min}=1.505$, Wronskian $<1.1\times 10^{-9}$); $Z=120$ dominant at $N=172,184$; full GR complex $f$-modes ($\nu_f=1.598\text{–}1.993$ kHz, $0.01\%\text{–}0.10\%$ $f$-Love) + $+206$ Hz hyperon $g_1$ jump; $\ell_{\rm NVG}=2.202$ km ($M_{\rm crit}=1.937\,M_\odot$); HADES Architecture A ($81.5\times$ Brown–Rho); `NVG-Bench` `10/10` (`4.02 s`) | [test_nvg_six_frontiers.py](verification/test_nvg_six_frontiers.py) · [nvg_bench](nvg_bench/__init__.py) |
| **Frontiers 7–14** | `1+1D` echoes & O1–O4b stack, $O(3)$ GW comb, $\mathrm{SU}(3)$ hyperons, $Z=120$ fission, Cas~A cooling, glitches, HotQCD CEP, light sector (Cycle 8) | Emergent $R_{\rm eff}=0.35\text{–}0.59$ echoes & Kerr–Hayward $M_{\rm crit}(0.9)=6.10\,M_\odot$ ($240$-event O1–O4b null $p_{\rm KS}=0.955$); $447.7\,\mu\mathrm{Hz}$ $\mu\mathrm{Ares}$/LISA comb; $9/9$ HotQCD + CEP $(145, 600)$ MeV; $^{304}120$ $+40.3$ dec. SF margin; Cas~A $3.78\%$/dec; $\Sigma m_\nu=58.68$ meV & $12.80$ GHz haloscope | [test_nvg_cycle8_frontiers.py](verification/test_nvg_cycle8_frontiers.py) · [Cycle 8 report](docs/unified/NVG_CYCLE8_EIGHT_FRONTIERS_2026_11_28_RU.md) |
| **Frontiers 15–20** | Baby-universe Israel junctions & Large-$D$, Kerr–Hayward ergoregion stability, hot PNS `SN 1987A`, BNS post-merger `ET/CE`, `DESI DR2` cuscuton + $S_8$, $Z=120$ cross sections (Cycle 9) | $M_{\rm baby}=0.7455\,M_\odot$, branching reset ($S_{\rm dS}/S_{\rm BH}\ll 1$) & $d_s: 4\to 2$; ergoregion onset $1.937\,M_\odot$ & mass-gap $\tau_{\rm ergo}=10.4\,\mathrm{s}\text{–}1.47\times 10^5\,\mathrm{s}$; `SN 1987A` $2.07\text{–}2.94\times 10^{53}$ erg; `GW170817` survival vs. `GW190425` collapse ($f_{\rm peak}=2.478$ kHz); DESI $\Sigma m_\nu$ `2.62σ -> 0.71σ` + PBH drag $S_8=0.7850$; $^{50}\mathrm{Ti}+{}^{249}\mathrm{Cf}$ $138.5$ fb (`3.1 d/event` at $6\,\mathrm{p}\mu\mathrm{A}$) | [test_nvg_cycle9_frontiers.py](verification/test_nvg_cycle9_frontiers.py) · [Cycle 9 report](docs/unified/NVG_CYCLE9_SIX_FRONTIERS_2026_11_30_RU.md) |
| **Frontiers 21–26** | $Z=120$ optimal routes & oriented $^{249}\mathrm{Cf}$, Hayward Hawking/Page remnants, $^{229}\mathrm{Th}$ vacuum drift, BMV & Penrose--Di\'osi, $Z=122\text{–}130$ & $r$-process wall, magnetar QPOs & CW GWs (Cycle 10) | $^{48}\mathrm{Ca}+{}^{257}\mathrm{Fm}$ $103.4$ pb vs. $^{50}\mathrm{Ti}+{}^{249}\mathrm{Cf}$ $3.07$ d/event; Hayward $M_{\rm Davies}=2.516\,M_\odot$ & $6.88\%$ $S_{\rm Page}$ plateau; $^{229}\mathrm{Th}$ $3\times 10^5\times$ DE reach; BMV $S_{\rm CHSH}\to 2.828$ vs. LOCC & `LNGS`; cliff to $0.71$ ab ($Z=124$) & $Z_{\rm wall}=116$; magnetar QPOs ($25.0$ / $446.2$ Hz vs. `SGR 1806-20`), $B_{\rm break}=2.14\times 10^{15}$ G & LVK/ET CW | [test_nvg_frontier21_z120_optimal_routes.py](verification/test_nvg_frontier21_z120_optimal_routes.py) · [test_nvg_cycle10_frontiers.py](verification/test_nvg_cycle10_frontiers.py) · [Cycle 10 report](docs/unified/NVG_CYCLE10_FIVE_FRONTIERS_2026_11_30_RU.md) |

### 2.2 Runtime Comparisons, Null Checks, Tensions & Retired Claims

**Status legend:** ✅ consistent with benchmark / lattice · ⚙️ conditional or calibration check · 📏 interval forecast · 📐 mathematical / kinematic result · ⚪ null test · ⚠️ tension flagged · ❌ open problem / retired.

| # | Observable / Sector | NVG Runtime Output | Data / Benchmark | Status & Scope |
|---|---|---|---|---|
| 1 | QCD anchor scale ($M_{\Omega,0}$) | $M_{\Omega,0} = 859 \pm 8$ MeV (~91% of nucleon mass budget) | Subtracted $\sigma_{\pi N} \approx 44$ MeV, $\sigma_{sN} \approx 30$ MeV from $M_N$ | ⚙️ Declared input convention (not a prediction) |
| 2 | Neutron star $M_{\max}$ (canonical) | $M_{\max} = 2.048\,M_\odot$ (runtime canonical TOV chain) | PSR J0740+6620: $2.14 \pm 0.10\,M_\odot$ ($-0.92\sigma$) | ⚙️ Conditional / in-sample ([run_nvg_suite.py](verification/run_nvg_suite.py)) |
| 3 | Neutron star radius $R_{1.4}$ (canonical) | $R_{1.4} = 12.550$ km (runtime canonical TOV chain) | NICER J0030: $12.2 \pm 0.5$ km ($+0.70\sigma$); J0437: $11.36 \pm 0.8$ km | ⚙️ Conditional / in-sample ([run_nvg_suite.py](verification/run_nvg_suite.py)) |
| 4 | Tidal deformability $\Lambda_{1.4}$ | $\Lambda_{1.4} = 519.4$ (TOV + Hinderer $y$-equation) | GW170817: $190^{+390}_{-120}$ ($+0.84\sigma$ pull) | ⚙️ Conditional / in-sample ([nvg_tidal_deformability.py](verification/nvg_tidal_deformability.py)) |
| 5 | Joint NS inference ($\chi_\nu^2$) | Reduced $\chi_\nu^2 = 0.684$ over 3 runtime rows | Transition selected on J0740 / GW170817 / NICER | ⚙️ Conditional / in-sample ([nvg_joint_ns_inference.py](verification/nvg_joint_ns_inference.py)) |
| 6 | `I-Love-Q` (2nd-order vs legacy) | Direct 2nd-order Hartle gives $\tilde{q} = 6.508$ (`0.61%` Yagi–Yunes dev.); legacy [nvg_iloveq_plot.py](verification/nvg_iloveq_plot.py) is **transform-only** | Yagi–Yunes universal relations | ⚙️ Conditional single-EOS probe; legacy is transform-only |
| 7 | Blind isovector symmetry energy ($j$) | Extracted $j = 11.136$ MeV, $J_{\rm design} = 23.780$ MeV, $g_\rho = 6.60$ | Residual collapse `202.7 -> -3.4 MeV` (~60×); published RMF `4.1–6.8` | 📐 Pre-registered blind identification ([report](docs/reports/NVG_J_IDENTIFICATION_RU.md)) |
| 8 | Scalar glueball mass ($0^{++}$) | $M_{\rm glueball} = 2 M_\Omega \approx 1.72$ GeV | Lattice QCD: $1.7 \pm 0.1$ GeV (experimental ID unsettled) | ✅ Lattice-consistent ([nvg_glueball_mass.py](verification/nvg_glueball_mass.py)) |
| 9 | Weak-field PPN & GW speed | $\gamma_{\rm PPN} = 1.0$, $\beta_{\rm PPN} = 1.0$, $c_T = c$, periastron shift $\sim 1.6 \times 10^{-10}$ | Cassini, LLR, GW170817 ($|c_T/c - 1| < 10^{-15}$) | ✅ Within measurement precision ([nvg_weak_field_ppn.py](verification/nvg_weak_field_ppn.py)) |
| 10 | Genesis e-folds & $H_0$ ($n=77$) | $N_e \in [52.68, 53.38]$, turnaround horizon $H_0 \in [54.3, 108.5]$ km/s/Mpc (midpoint $\approx 76.8$) | SH0ES $73.04 \pm 1.04$, Planck $67.4$; low-$\ell$ CMB lite check is **not the Planck likelihood** | 📏 Interval forecast ([nvg_cmb_lowl_refit.py](verification/nvg_cmb_lowl_refit.py)) |
| 11 | Structure growth $S_8$ & DESI DE | $S_8 \approx 0.851$ ($4.4\sigma$ away from lensing); melting $(w_0,w_a)$ mechanism retired | Melting shift worsens $S_8$; no parameter region satisfies DESI DR2 and lensing simultaneously | ⚠️ Worsens tension; open problem ([nvg_s8_tension_check.py](verification/nvg_s8_tension_check.py)) |
| 12 | White dwarf cooling & LZ 248 keV | WD age shift $\Delta t/t \approx -1.8\times 10^{-6}$; LZ kinematics excludes $0.783 / 1.245$ GeV elastic modes | Gaia/SDSS age error $\sim 5\%$; 248 keV requires DM $\ge 70.66$ GeV | ⚪ / 📐 Unobservably small for WDs; LZ unexplained ([audit](docs/reports/NVG_LZ_248KEV_AUDIT_RU.md)) |
| 13 | SN1987A dark-photon scan | Conditional sensitivity scan only; establishes no evidence or Raffelt limit without a transport solver and likelihood | Full proto-NS transport and spectral likelihood absent | ⚙️ Conditional (no evidence; physical claim blocked) |
| 14 | Physical NS cooling & $g$-modes | Exact barotropic null $N^2 = 0$; physical cooling/hyperon/g-mode claims blocked without $\Gamma_1(Y_i)$ and matrix elements | Legacy Cas A, hyperon, and static frequency tables withheld | ❌ Blocked ([nvg_cooling_gmode_dependency_audit.py](verification/nvg_cooling_gmode_dependency_audit.py)) |
| 15 | NANOGrav stochastic GW background | **Retired.** Live PBH audit shows $\sim 3\times 10^5$ amplitude deficit; bounce signal sits in the $\mu$Hz band | No mechanism claimed for the PTA signal | ❌ Retired ([P1-S3-pbh-nanograv-audit.json](verification/P1-S3-pbh-nanograv-audit.json)) |
| 16 | JWST early SMBH seeding ($z=6\text{–}15$) | **Object-level JWST seeding is retired:** no machine-readable catalogue, occupation model, or selection likelihood | $0.38 \times 4^N\,M_\odot$ ladder is an unnormalized sensitivity template only | ❌ Retired ([nvg_prospective_falsification_reach.py](verification/nvg_prospective_falsification_reach.py)) |
| 17 | FRB DM, DNA chirality & baryogenesis | Linked repeater DM/mass catalogues, molecular PVED coupling, and CP/washout likelihoods are absent | Previous empirical claims withdrawn | ❌ Retired ([nvg_chime_frb_check.py](verification/nvg_chime_frb_check.py), [nvg_dna_chirality.py](verification/nvg_dna_chirality.py)) |
| 18 | Quantum foundations (Bell / Madelung) | Madelung reproduces $|\psi|^2$; contextual quantized $\theta$ yields $S=2\sqrt{2}$; classical spacetime $\theta$ obeys $S \le 2$ | Quantum mechanics is an input representation, not derived from the classical action | 📐 Representation, not derivation ([nvg_bell_from_action.py](verification/nvg_bell_from_action.py)) |

---

## 3. Key Falsifiable Predictions (Forward Forecasts)

All items below are **forward forecasts** or **extension-conditional tests** with zero current observational confirmation.

| Channel / Observable | Model Forecast | Experiment | Falsification Criterion | Script |
|---|---|---|---|---|
| `PSR J0737-3039A` inertia & quadrupole | $\tilde{q} = 6.508$ (2nd-order Hartle, canonical EOS); conditional $I_A$ band | Radio timing (SKA / MeerKAT) | Measured $(I_A, \Lambda_A, R_A)$ outside the conditional forecast band | [nvg_ns_frozen_forecasts.py](verification/nvg_ns_frozen_forecasts.py) |
| Surface redshift & post-merger $f_{\rm peak}$ | $z_{\rm surf} \approx 0.222$ ($1.4\,M_\odot$); $f_{\rm peak} \approx 2.42$ kHz ($R_{1.6} \approx 12.65$ km) | STROBE-X / eXTP; LIGO O5 / ET | Direct $z_{\rm surf}$ or $f_{\rm peak}$ measurement outside forecast | [nvg_ns_redshift.py](verification/nvg_ns_redshift.py) |
| In-medium $\rho$-meson lineshape | Architecture selector: pole $\ge 755$ MeV (arch. A) or $715\text{–}755$ MeV (arch. B) | HADES / CBM (FAIR) / NICA | Fitted pole $< 715$ MeV or no spectral shift/broadening | [HADES_PREREGISTRATION.md](verification/HADES_PREREGISTRATION.md) |
| Neutrino mass triangle ($\theta$-seesaw) | $\Sigma m_\nu = 59.0$ meV; $m_\beta = 8.9$ meV (corrected from 29 meV); $m_{\beta\beta} \le 6.4$ meV | CMB-S4 · Project 8 · $0\nu\beta\beta$ | Robust $\Sigma m_\nu < 45$ meV, $m_\beta > 20$ meV, or $m_{\beta\beta} > 10$ meV | [nvg_sigma_mnu_corner.py](verification/nvg_sigma_mnu_corner.py), [nvg_katrin_mbeta.py](verification/nvg_katrin_mbeta.py) |
| O4 GW echo observer card | For $M_{\rm tot} = 61.8\text{–}70.2\,M_\odot$: $\Delta t_{\rm echo} = 20.0\text{–}23.9$ ms, $f_{\rm QNM} = 245\text{–}278$ Hz | Deep coherent stack of O4+ | Null deep stack on tabulated delays drives $R_{\rm eff} \to 0$ | [nvg_echo_o4_observers.py](verification/nvg_echo_o4_observers.py) |
| Tensor-to-scalar ratio & cosmic birefringence | $r(\ell < 10) < 0.001$; static branch $\beta_{\rm biref} = 0$ | LiteBIRD | Detection of $r > 0.001$ or confirmed $\beta \neq 0$ (pins $\gamma_{\rm topo}\Delta\theta$) | [nvg_litebird_prediction.py](verification/nvg_litebird_prediction.py), [nvg_cmb_birefringence.py](verification/nvg_cmb_birefringence.py) |
| RHIC Bell test (entanglement death above $T_c$) | $S_{\rm CHSH}(T > T_c = 157\text{ MeV}) \to 0$ (future protocol) | RHIC BES-II / heavy ions | Persistent $S > 2$ above deconfinement | [nvg_rhic_bell_test.py](verification/nvg_rhic_bell_test.py) |
| Horizonless tidal heating & superradiance | Zero EMRI absorption phase lag (vs ~32 cycles Kerr); Kerr PBH band $M \sim 10^{-6}\,M_\odot$ | LISA / astrophysics | Kerr-like ~32-cycle absorption lag or confirmed horizon in band | [nvg_tidal_heating_null.py](verification/nvg_tidal_heating_null.py), [nvg_theta_superradiance.py](verification/nvg_theta_superradiance.py) |
| $\theta$-DM haloscope line (`c_nu = 1`) | $m_\theta = 53.2\,\mu\text{eV}$, $f_\theta = 12.86$ GHz, $g_{\theta\gamma\gamma}^{\rm KSVZ} = 2.08\times 10^{-14}\text{ GeV}^{-1}$; $\sim 18$ h @ $\beta^2 = 10^4$ | ORGAN gap / fixed dielectric stack | Null targeted run excluding KSVZ benchmark (rescaled by $f_{\rm DM} = 0.24$) | [nvg_theta_haloscope_design.py](verification/nvg_theta_haloscope_design.py) |

---

## 4. Model Architecture & Technical Audits

Built around the QCD vacuum mass budget $M_{\Omega,0} = 859 \pm 8$ MeV, the maintained repository partitions into three sectors with explicit mathematical boundaries:

1. **Dense Nuclear Matter (VMF) & Finite Nuclei:** The unmodified one-component `source_complete` action does not saturate or bind finite Thomas–Fermi droplets ($C = 2.72164 > 1/4$, $\lambda_c^{\rm formal} \approx 0.0011$ vs $1.05$; see [Q4 audit](docs/reports/NVG_SOURCE_COMPLETE_Q4_DROPLET_AUDIT_RU.md), [NN audit](docs/reports/NVG_SOURCE_COMPLETE_NN_STATIC_AUDIT_RU.md), [S-wave threshold](docs/reports/NVG_SOURCE_COMPLETE_FORMAL_SWAVE_THRESHOLD_AUDIT_RU.md)). Extending the scalar potential to sixth order with quartic vector melting (**Bridges 1–5**) resolves this gap: calibrating strictly on infinite nuclear matter predicts 6 doubly-magic nuclei in spherical Dirac–Hartree without nuclear refitting.
2. **Density-Tail Universality & Finite-Temperature Response:** For regular potentials $U \sim a W^p$, the asymptotic limit satisfies $\lim(P/\varepsilon) = \lim(dP/d\varepsilon) = \max(1/3, (p-2)/(p+2))$ ([report](docs/reports/NVG_DENSITY_UNIVERSALITY_RU.md)). At $T > 0$, **160 + 32** complex thermal response rows and **32** composition-Hessian rows satisfy full 5×5 Schur-Hessian Ward identities to $10^{-15}$ ([thermal master response](docs/reports/NVG_THERMAL_MASTER_RESPONSE_RU.md), [composition Hessian](docs/reports/NVG_THERMAL_COMPOSITION_HESSIAN_RU.md)).
3. **Cosmology, Regular Core & Practical Engineering Audit:** Includes the conditional type-II vortex sector ($\beta = 2.53 > 1$, [report](docs/reports/NVG_SOURCE_COMPLETE_CONDITIONAL_VORTEX_SECTOR_AUDIT_RU.md)), minimal vacuum kinematic closure ([report](docs/reports/NVG_SOURCE_COMPLETE_MINIMAL_VACUUM_CLOSURE_AUDIT_RU.md)), and the zero-weight [practical energy audit](verification/nvg_generator_practical_audit.py) ([Russian report](verification/NVG_GENERATOR_PRACTICAL_AUDIT_RU.md)), which rejects unsupported vacuum/over-unity claims and retains only a configurable waste-heat Seebeck thermoelectric model.

---

## 5. Quick Start & Reproducible Verification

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
4. **Full Semantic Pytest Suite:** Runs `python -m pytest -q verification` across all 120+ test suites.

*(The separate [`verification/run_all_checks.py`](verification/run_all_checks.py) script is a process-only smoke harness and does not constitute scientific evidence.)*

<details>
<summary>Focused commands for Bridges 1–11, Frontiers 1–14, and Paper 4–9 Figure Generation</summary>

```bash
# Cycles 7–8: Frontiers 1–14 & NVG-Bench regression suites (6 + 8 passed)
python3 -B -m pytest -q verification/test_nvg_six_frontiers.py verification/test_nvg_cycle8_frontiers.py
python3 -B -m nvg_bench --models NVG-Bridge8 FSUGold IU-FSU FSUGarnet NL3 FSUGold2

# Regenerate vector PDF + 300-DPI PNG figures for Papers 4–9
python3 -B verification/nvg_paper4_nonsingular_gravity_figures.py
python3 -B verification/nvg_paper5_realtime_fmodes_hades_figures.py
python3 -B verification/nvg_paper6_superheavy_nvgbench_figures.py
python3 -B verification/nvg_paper7_gw_combs_echo_o4_figures.py
python3 -B verification/nvg_paper8_qcd_cep_ns_dynamics_figures.py
python3 -B verification/nvg_paper9_deformed_z120_light_sector_figures.py

# Validate canonical bridge JSON artifacts (zero refit)
.venv-research/bin/python verification/nvg_quartic_vector_melting_audit.py --validate verification/nvg_quartic_vector_melting_results.json
.venv-research/bin/python verification/nvg_two_condensate_unified_audit.py --validate verification/nvg_two_condensate_unified_results.json
.venv-research/bin/python verification/nvg_unified_dirac_hartree_probe.py --validate verification/nvg_unified_dirac_hartree_results.json
.venv-research/bin/python verification/nvg_unified_primary_gate_pairing_bridge.py --validate verification/nvg_unified_primary_gate_pairing_results.json
.venv-research/bin/python verification/nvg_unified_thermal_response_bridge.py --validate verification/nvg_unified_thermal_response_results.json
.venv-research/bin/python verification/nvg_unified_astrophysics_stability_bridge.py --validate verification/nvg_unified_astrophysics_stability_results.json
.venv-research/bin/python verification/nvg_unified_gravity_bridge_audit.py --validate verification/nvg_unified_gravity_bridge_results.json
.venv-research/bin/python verification/nvg_unified_trace_anomaly_dilaton_bridge.py --validate verification/nvg_unified_trace_anomaly_dilaton_results.json
.venv-research/bin/python verification/nvg_unified_hic_bns_thermal_bridge.py --validate verification/nvg_unified_hic_bns_thermal_results.json
```

</details>

---

## 6. Repository Structure

```text
NVG-Research/
├── README.md                              # English overview (this file)
├── README_RU.md                           # Russian overview
├── nvg_bench/                             # Standalone 10-gate cross-scale benchmark package (python -m nvg_bench)
├── docs/
│   ├── unified/                           # Unified cycle reports (Cycles 1–8: Bridges 1–11 & Frontiers 1–14)
│   └── reports/                           # Standalone audits, PUBLICATION_STATUS.md, NVG_FINAL_REPORT.md
├── verification/                          # Executable physics, Bridges 1–11, Frontiers 1–14, figure scripts, tests
│   ├── run_verification.py                # Canonical CI scientific front door
│   ├── run_nvg_suite.py                   # Canonical runtime ledger (TOV + Hinderer)
│   ├── nvg_predictive_research_ledger.py  # P4-S1 fail-closed integration ledger
│   ├── registry.json                      # Script, test & artifact role index
│   ├── artifact_manifest.json             # SHA-256 digests of generated artifacts
│   ├── data/                              # Input catalogues and provenance.json
│   └── nvg_*.py / test_*.py               # Physics modules, bridges, frontiers & pytest suites
├── preprints/                             # Papers 1–9 (REVTeX 4.2 TeX/PDF + 36 vector/PNG figures)
├── article/                               # Published papers and supporting documents
├── visualization/                         # Interactive 3D HTML dashboards
├── requirements.txt                       # Python dependencies
└── constraints-python312.txt              # Pinned package versions (NumPy 1.26.4, SciPy 1.13.1, etc.)
```

---

## 7. Historical Preprints (Zenodo)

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
