# Гравитация Нулевого Вектора (NVG) и Вакуумная Массовая Фракция (VMF)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-green.svg)](https://python.org)
[![CI Build & Verification](https://github.com/infosave2007/vmf/actions/workflows/verify.yml/badge.svg)](https://github.com/infosave2007/vmf/actions/workflows/verify.yml)

**English version:** [README.md](README.md) · **Политика публикаций и provenance:** [PUBLICATION_STATUS.md](docs/reports/PUBLICATION_STATUS.md)

**NVG / VMF** — ковариантная эффективная теория поля вакуумного конденсата (с $U(1)_B$-вектором и скаляром/кускутоном), связывающая уравнение состояния плотной ядерной материи, структуру магических ядер, тепловые тождества Уорда, нейтронные звёзды (TOV + 1-й/2-й порядок Хартла) и неосингулярный космологический отскок на масштабе КХД без переподгонки параметров между секторами (`zero-refit`).

> [!IMPORTANT]
> **Граница научной строгости (`evidence_weight = 0.0`):** все расчёты в репозитории имеют нулевой независимый эмпирический вес. Документ чётко разделяет: (1) математически и численно замкнутые мосты, (2) условные/внутривыборочные сравнения с наблюдениями, (3) проверяемые форвардные предсказания и (4) открытые проблемы и отозванные гипотезы (`Отозвано`). Подробнее см. [PUBLICATION_STATUS.md](docs/reports/PUBLICATION_STATUS.md) и [реестр доказательств](docs/reports/NVG_EVIDENCE_STATUS_RU.md).

### Навигация
1. [Опубликованная серия статей (`Papers 1–13`, Zenodo)](#1-опубликованная-серия-статей-papers-113-zenodo)
2. [Главное: таблица совпадений, расхождений и статусов](#2-главное-таблица-совпадений-расхождений-и-статусов)
3. [Ключевые проверяемые предсказания (фальсифицируемость)](#3-ключевые-проверяемые-предсказания-фальсифицируемость)
4. [Архитектура модели и профильные аудиты](#4-архитектура-модели-и-профильные-аудиты)
5. [Быстрый старт и воспроизводимость](#5-быстрый-старт-и-воспроизводимость)
6. [Структура репозитория](#6-структура-репозитория)
7. [Исторические препринты (Zenodo)](#7-исторические-препринты-zenodo)

---

## 1. Опубликованная серия статей (`Papers 1–13`, Zenodo)

Все тринадцать научных статей (`REVTeX 4.2`, двухколоночный формат) опираются на **один и тот же замороженный двухконденсатный лагранжиан** (`NVG-Bridge8`, $k_{\rm fin,nuc} = 0$, нулевая переподгонка параметров между секторами). Исходные файлы TeX, скомпилированные PDF и скрипты векторной графики находятся в `preprints/` и `verification/`. Все расчёты строго соблюдают контракт `evidence_weight = 0.0` (`observed_likelihood = None`).

| № | Статья и охват | Ключевой результат без переподгонки | Препринт / Графики | Zenodo DOI |
|---|---|---|---|---|
| **Paper 1** | *Конечные ядра, тождества Уорда и нейтронные звёзды* (`Мосты 1–9B`) | Ограниченная снизу EOS (`M_max = 2.093 M_sun`, `R_1.4 = 12.95 км`, `Lambda_1.4 = 575.3`), 6 дважды магических ядер при $k_{\rm fin,nuc}=0$, цепочка `Sn100..Sn134`, `I-Love-Q` и тепловые тождества Уорда ($10^{-15}$) | [PDF](preprints/NVG_Zero_Refit_Nuclear_NS_Paper.pdf) · [TeX](preprints/NVG_Zero_Refit_Nuclear_NS_Paper.tex) · [Графики](preprints/figures_unified_paper) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24569907-blue.svg)](https://doi.org/10.5281/zenodo.24569907) |
| **Paper 2** | *Почти-конформные ядра нейтронных звёзд без деконфайнмента* (`Мост 10`) | Положительная следовая аномалия ($\Delta = +0.0108$), почти-конформные ядра ($d_c = 0.1138 < 0.20$, $\gamma = 1.351 < 1.75$) в адронной фазе, запирание $W$ Штюкельберга (0.14% vs 83% кирального падения), дилатон Янга–Миллса (`6/6` против 5 RMF) | [PDF](preprints/NVG_Near_Conformal_Cores_Without_Deconfinement_Paper2.pdf) · [TeX](preprints/NVG_Near_Conformal_Cores_Without_Deconfinement_Paper2.tex) · [Графики](preprints/figures_paper2_trace_anomaly) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24628701-blue.svg)](https://doi.org/10.5281/zenodo.24628701) |
| **Paper 3** | *Кумулянты тяжёлых ионов, решётка HotQCD и горячие слияния НЗ* (`Мост 11`) | Подавление $\kappa\sigma^2: 0.904 \to 0.087$ и пик $S\sigma = 0.786$ на RHIC BES; согласие с HotQCD $\mu_B=0$ ($1.3\%\text{–}6.7\%$, $T \le 140$ МэВ) и трикритический предел $x_s^{\rm crit}\approx 0.68$; CPL $\Gamma_{\rm th}$ (`0.36%`), выживание $W/W_0>1$ при $T=60$ МэВ ($M_{\max}=2.155\,M_\odot$) | [PDF](preprints/NVG_HIC_Cumulants_Lattice_BNS_Merger_Paper3.pdf) · [TeX](preprints/NVG_HIC_Cumulants_Lattice_BNS_Merger_Paper3.tex) · [Графики](preprints/figures_paper3_hic_bns) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24630004-blue.svg)](https://doi.org/10.5281/zenodo.24630004) |
| **Paper 4** | *Космологический отскок без No-Go и регулярные ЧД Хейворда* (`Фронтиры 1 + 4`) | Символьный обход запрета Хорндески ($\mathcal{L}_X + 2X\mathcal{L}_{XX} \equiv 0$, $Q_{S,\min}=1.505$, Вронскиан $<1.9\times 10^{-9}$) и срез `LiteBIRD` при $\ell < 10$; Хейворд $\ell_{\rm NVG}=2.202$ км ($M_{\rm crit}=1.937\,M_\odot$), сжатие тени `-5.03%`, QNM WKB3 vs `1+1D` (`0.11%–1.13%`) и нуль-тест LISA | [PDF](preprints/NVG_Nonsingular_Bounce_Hayward_QNM_Paper4.pdf) · [TeX](preprints/NVG_Nonsingular_Bounce_Hayward_QNM_Paper4.tex) · [Графики](preprints/figures_paper4_nonsingular_gravity) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24633046-blue.svg)](https://doi.org/10.5281/zenodo.24633046) |
| **Paper 5** | *Полные ОТО $f$-моды, гиперонный скачок $g_1$ и дилептоны HADES* (`Фронтиры 3 + 5`) | Полные ОТО $f$-моды ($1.598\text{–}1.993$ кГц, `0.01%–0.10%` $f$-Love, точная ошибка Коулинга); аудит гиперонов $SU(6)$ + скачок $g_1$-мод `$+206.2 Гц$`; матрица `5×5 Schur–Ward` ($<6\times 10^{-14}$), Архитектура A (`81.54×` Браун–Ро при $820$ МэВ) и пик $\zeta/\eta = 1.522$ | [PDF](preprints/NVG_Realtime_GR_Fmodes_HADES_Dileptons_Paper5.pdf) · [TeX](preprints/NVG_Realtime_GR_Fmodes_HADES_Dileptons_Paper5.tex) · [Графики](preprints/figures_paper5_realtime_fmodes_hades) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24633051-blue.svg)](https://doi.org/10.5281/zenodo.24633051) |
| **Paper 6** | *Остров стабильности $Z=120$ (`zero-refit`) и пакет `NVG-Bench`* (`Фронтиры 2 + 6`) | Спектральный прогноз $Z=120$ на $N=184$ ($\delta_{2p}=4.613$ МэВ) и дважды магический $(120,172)$ ($\delta_{2p}=6.975$ МэВ) при $k_{\rm fin,nuc}=0$ + $\alpha$-цепочки $^{304}120$; открытый бенчмарк `nvg_bench`: **`NVG-Bridge8` `10/10` за `4.02 s`** против 5 классических RMF (`5–8/10`) | [PDF](preprints/NVG_Superheavy_Z120_NVGBench_Paper6.pdf) · [TeX](preprints/NVG_Superheavy_Z120_NVGBench_Paper6.tex) · [Графики](preprints/figures_paper6_superheavy_nvgbench) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24633053-blue.svg)](https://doi.org/10.5281/zenodo.24633053) |
| **Paper 7** | *Гребёнки ГВ: `1+1D` эхо, 240-событийный стек `O1–O4b` и космо-гребень `448 мкГц`* (`Фронтиры 7 + 8`) | Эмерджентное отражение $R_{\rm eff}=0.35\text{–}0.59$ ($\Delta f=423\text{–}837$ Гц) и порог спина Керра–Хейворда $M_{\rm crit}(0.9)=6.10\,M_\odot$, примиряющий нуль-стек `O1–O4b` ($N=240$, $p_{\rm KS}=0.955$, `P2-S3` $A_{90}=0.0333$); точный $O(3)$-отскок $\beta/H=12{,}663$ с пиком на $447.7\text{ мкГц}$ для `μAres` и `LISA` | [PDF](preprints/NVG_GW_Combs_Echoes_O4Stack_muAres_LISA_Paper7.pdf) · [TeX](preprints/NVG_GW_Combs_Echoes_O4Stack_muAres_LISA_Paper7.tex) · [Графики](preprints/figures_paper7_gw_combs_echo_o4) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24635513-blue.svg)](https://doi.org/10.5281/zenodo.24635513) |
| **Paper 8** | *Поляков-`HotQCD` (`9/9`), критическая точка КХД, гипероны `SU(3)`, `Cas A` и глитчи Велы* (`Фронтиры 9, 11, 12, 13`) | Инвариантность при $T=0$ ($\Phi(30)=10^{-4}$), `9/9` с `HotQCD` (`130–400 МэВ`) и CEP `(145, 600) МэВ`; теорема компромисса `SU(3)` ($1.966\,M_\odot$ $g_1=467$ Гц vs $2.080\,M_\odot$); спад `Cas A` $3.78\%$/10 л. + $M_{\rm dUrca}=1.917\,M_\odot$; Кеплер $\ge 779.5$ Гц и кора Велы ($m_n^*/m_n \le 3.081$) | [PDF](preprints/NVG_Polyakov_QCD_CEP_NS_Cooling_Hyperons_Paper8.pdf) · [TeX](preprints/NVG_Polyakov_QCD_CEP_NS_Cooling_Hyperons_Paper8.tex) · [Графики](preprints/figures_paper8_qcd_cep_ns_dynamics) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24635516-blue.svg)](https://doi.org/10.5281/zenodo.24635516) |
| **Paper 9** | *Деление деформированного $Z=120$ и лёгкий $\nu$–$\theta$ сектор* (`Фронтиры 10 + 14`) | Релаксация $\beta_2$ на $^{294}\text{Og}$ ($1.874$ МэВ RMS), почти сферический $^{304}120$ ($B_f=8.365$ МэВ, $+40.3$ порядка запаса от деления); $\Sigma m_\nu=58.68$ мэВ ($2.62\sigma$ тяга `DESI DR2`, `CMB-S4`), галоскоп `12.802 ГГц` и суперрадианс планетарных ПЧД ($10^{-6}\,M_\odot$) | [PDF](preprints/NVG_Deformed_Z120_Fission_Light_Sector_Paper9.pdf) · [TeX](preprints/NVG_Deformed_Z120_Fission_Light_Sector_Paper9.tex) · [Графики](preprints/figures_paper9_deformed_z120_light_sector) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24635518-blue.svg)](https://doi.org/10.5281/zenodo.24635518) |
| **Paper 10** | *Дочерние вселенные Израэля, предел $D\to\infty$, эргосфера Керра–Хейворда и каскутон `DESI DR2` + $S_8$* (`Фронтиры 15, 16, 19`) | $M_{\rm baby}=0.7455\,M_\odot < 1.937\,M_\odot$, древо энтропии vs $S_{20}/S_0=2115$, $V_{50}=1.73\times 10^{-13}$, $d_s: 4\to 2$; порог эргосферы $1.937\,M_\odot$ и $\tau_{\rm ergo}=10.4\text{ с}\text{–}1.47\times 10^5\text{ с}$; каскутон ($w_0=-0.747, w_a=-0.915$) снимает `DESI` $\Sigma m_\nu$ `2.62σ -> 0.71σ` + ПЧД-трение $S_8=0.7850$ | [PDF](preprints/NVG_Baby_Universes_Ergoregion_DESI_Cuscuton_Paper10.pdf) · [TeX](preprints/NVG_Baby_Universes_Ergoregion_DESI_Cuscuton_Paper10.tex) · [Графики](preprints/figures_paper10_baby_universe_ergoregion_desi) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24677246-blue.svg)](https://doi.org/10.5281/zenodo.24677246) |
| **Paper 11** | *Горячие протонейтронные звёзды (`SN 1987A`), пост-слияние `ET/CE` и сечения синтеза $Z=120$* (`Фронтиры 17, 18, 20`) | ПНЗ $M_{G,\max}(s=4)=2.302\,M_\odot$ и энергия связи `SN 1987A` $2.07\text{–}2.94\times 10^{53}$ эрг (без 2-го всплеска); `GW170817` выживает ($M_{\rm thres}=3.190\,M_\odot$), `GW190425` коллапсирует, $f_{\rm peak}=2.478$ кГц (`ET` 27.8 Мпк / `CE` 32.2 Мпк); $^{50}\text{Ti}+{}^{249}\text{Cf}$ `138.5 фб` (`3.1 д/событие` при `6 pμA`) | [PDF](preprints/NVG_PNS_Supernovae_BNS_PostMerger_Z120_Synthesis_Paper11.pdf) · [TeX](preprints/NVG_PNS_Supernovae_BNS_PostMerger_Z120_Synthesis_Paper11.tex) · [Графики](preprints/figures_paper11_pns_bns_z120_synthesis) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24677256-blue.svg)](https://doi.org/10.5281/zenodo.24677256) |
| **Paper 12** | *Испарение Хейворда (плато Пейджа), дрейф вакуума $^{229}\text{Th}$ и настольная КГ BMV / Пенроуз–Диоши* (`Фронтиры 22, 23, 24`) | Точка Дэвиса $M_{\rm D}=2.516\,M_\odot$, замерзание на $1.937\,M_\odot$ (плато Пейджа `6.88%`) и безгоризонтные ПЧД ($M<1.937\,M_\odot$); часы $^{229}\text{Th}$ (`3×10^5` по $\zeta_{W,\rm DE}$, но нуль `3.74e-36` для $\theta$-ТМ `53 мкэВ`); BMV Белл $S_{\rm CHSH}=2.016\text{–}2.828$ vs LOCC-контроль и `LNGS` | [PDF](preprints/NVG_Hawking_Remnants_Th229_BMV_Quantum_Gravity_Paper12.pdf) · [TeX](preprints/NVG_Hawking_Remnants_Th229_BMV_Quantum_Gravity_Paper12.tex) · [Графики](preprints/figures_paper12_hawking_th229_bmv) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24680170-blue.svg)](https://doi.org/10.5281/zenodo.24680170) |
| **Paper 13** | *Оптимальные маршруты `Z=120`, обрыв синтеза до `Z=130`, граница $r$-процесса и коры магнетаров* (`Фронтиры 21, 25, 26`) | $^{48}\text{Ca}+{}^{257}\text{Fm}$ `103.4 пб` vs $^{50}\text{Ti}+{}^{249}\text{Cf}$ `0.325 соб./день` (`3.07 д`), кроссовер $^{249}\text{Cf}$ и дефицит MNT `Pb`; обрыв `138.5 фб -> 30.2 аб -> 0.71 аб` ($Z=124$) и стена $r$-процесса $Z_{\rm wall}=116$; QPO магнетаров (`25.0 / 446.2 Гц` vs `SGR 1806-20`), $B_{\rm break}=2.14\times 10^{15}\text{ Гс}$ и пределы `LVK/ET` | [PDF](preprints/NVG_Z120_Optimal_Beyond_Periodic_Table_Magnetar_QPOs_Paper13.pdf) · [TeX](preprints/NVG_Z120_Optimal_Beyond_Periodic_Table_Magnetar_QPOs_Paper13.tex) · [Графики](preprints/figures_paper13_z120_beyond_magnetar) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24680173-blue.svg)](https://doi.org/10.5281/zenodo.24680173) |

---

## 2. Главное: таблица совпадений, расхождений и статусов

### 2.1 Единая 12-мостовая система и 26 расчётных направлений (`zero-refit`, Циклы 1–10)

Сквозная вычислительная цепочка из **12 валидированных мостов** и **26 просчитанных направлений Циклов 7–10** с нулевой переподгонкой параметров между масштабами ($k_{\rm fin,nuc} = 0$) и нулевым независимым весом доказательств (`evidence_weight = 0.0`). Подробные отчёты: [Цикл 1 (мосты 1–4)](docs/unified/NVG_UNIFIED_SYSTEM_BRIDGE_2026_11_26_RU.md), [Цикл 2 (мосты 5–7)](docs/unified/NVG_UNIFIED_SYSTEM_CYCLE2_2026_11_26_RU.md), [Цикл 3 (Мост 8)](docs/unified/NVG_UNIFIED_SYSTEM_CYCLE3_2026_11_26_RU.md), [Цикл 4 (Мосты 9A–9B)](docs/unified/NVG_UNIFIED_SYSTEM_CYCLE4_2026_11_26_RU.md), [Цикл 5 / Статья 2 (Мост 10)](docs/unified/NVG_PAPER2_TRACE_ANOMALY_DILATON_2026_11_28_RU.md), [Цикл 6 / Статья 3 (Мост 11)](docs/unified/NVG_PAPER3_HIC_BNS_THERMAL_2026_11_28_RU.md), [Цикл 7 / Статьи 4–6 (`Фронтиры 1–6`)](docs/unified/NVG_SIX_FRONTIERS_CALCULATIONS_2026_11_28_RU.md), [Цикл 8 / Статьи 7–9 (`Фронтиры 7–14`)](docs/unified/NVG_CYCLE8_EIGHT_FRONTIERS_2026_11_28_RU.md), [Цикл 9 / Статьи 10–11 (`Фронтиры 15–20`)](docs/unified/NVG_CYCLE9_SIX_FRONTIERS_2026_11_30_RU.md), [Фронтир 21 (Маршруты `Z=120`)](docs/unified/NVG_FRONTIER21_Z120_OPTIMAL_ROUTES_2026_11_30_RU.md), [Цикл 10 / Статьи 12–13 (`Фронтиры 22–26`)](docs/unified/NVG_CYCLE10_FIVE_FRONTIERS_2026_11_30_RU.md).

| Мост | Физический сектор | Ключевой численный результат | Скрипт / Артефакт |
|---|---|---|---|
| **Мост 1** | Плавление вектора в плотной материи (Закон 1) | Квартичный член $\lambda_v(\sigma, W)$ стабилизирует ветку; $W_0$ не коллапсирует при $n_B > 0$ | [nvg_quartic_vector_melting_audit.py](verification/nvg_quartic_vector_melting_audit.py) |
| **Мост 2** | Двухконденсатная EOS материи и НЗ (Закон 2) | Глобально ограниченная снизу EOS; $M_{\max} = 2.093\,M_\odot$, $R_{1.4} = 12.95$ км | [nvg_two_condensate_unified_audit.py](verification/nvg_two_condensate_unified_audit.py) |
| **Мост 3** | Первичные ворота насыщения (Цикл 3: Мост 8) | Скан $\zeta_{\rm RMF} \in \{0.0165, 0.0175, 0.0185\}$: **8 выживших точек**, победитель $\Lambda_{1.4} = 575.3$ | [nvg_unified_primary_gate_pairing_bridge.py](verification/nvg_unified_primary_gate_pairing_bridge.py) |
| **Мост 4** | Конечные ядра Дирака–Хартри (`zero-refit`, Закон 3A) | `O16..Pb208` без подгонки по ядрам: $\text{RMS}(B/A) = 0.236$ МэВ, $\text{RMS}(R_{\rm ch}) = 1.44\%$, положительные кожи `Ca48/Pb208` | [nvg_unified_dirac_hartree_probe.py](verification/nvg_unified_dirac_hartree_probe.py) |
| **Мост 5** | Спаривание RH-BCS в изотопах олова (Мост 8) | Самосогласованная связь $C_n = 21.0$ МэВ: точный коллапс $\Delta_n = 0$ на `Sn132` и щели $\Delta_n \in [0.6, 1.0]$ МэВ на `Sn116/120/124` | [nvg_unified_primary_gate_pairing_bridge.py](verification/nvg_unified_primary_gate_pairing_bridge.py) |
| **Мост 6** | Тепловой отклик и тождества Уорда (5×5 Schur) | Согласование с точностью `4.4e-15` (против провала `1.44` на несогласованном `ph-only` контроле) | [nvg_unified_thermal_response_bridge.py](verification/nvg_unified_thermal_response_bridge.py) |
| **Мост 7** | Независимый Хартл 1-го и 2-го порядка `I-Love-Q` | Для `PSR J0737-3039A` напрямую из ОДУ: $\bar{I} = 14.69$, $\bar{Q} = 6.74$, согласие с Yagi–Yunes `0.07%–0.21%` | [nvg_unified_astrophysics_stability_bridge.py](verification/nvg_unified_astrophysics_stability_bridge.py) |
| **Мост 8** | Ковариантная гравитация, регулярное ядро ЧД и отскок | Доказаны $U(1)_B$-отщепление, анизотропия Хейворда ($P_r = -\varepsilon \neq P_t$) и 6-переменный отскок кускутона (Законы 3B и 4) | [nvg_unified_gravity_bridge_audit.py](verification/nvg_unified_gravity_bridge_audit.py) |
| **Мост 9A** | Спинодаль кора–ядро, DUrca и моды Коулинга $f/g_1/g_2$ | Все 8 выживших: $n_t^{\rm dyn} = 0.0785\text{–}0.0901 < n_t^{\rm ther}$, $I_{\rm crust}/I = 3.84\%\text{–}5.16\%$ ($>1.4\%$ Вела), $M_{\rm DUrca} = 1.926\,M_\odot$, $\nu_f = 2.06\text{–}2.36$ кГц, $\nu_{g_1} \approx 200$ Гц, $\nu_{g_2} \approx 126\text{–}128$ Гц | [nvg_unified_ns_microphysics_bridge.py](verification/nvg_unified_ns_microphysics_bridge.py) |
| **Мост 9B** | Полная цепочка `Sn100..Sn134`, `PREX-2/CREX` и бенчмарк RMF | 11 изотопов Sn: двойной коллапс при $N=50, 82$, перегиб $\delta R_{\rm ch}(^{134}\text{Sn}-^{132}\text{Sn}) = +0.0173$ фм (77% от Gorges 2019); единственная из 6 моделей, проходящая вакуум и НЗ при $k_{\rm fin,nuc}=0$ | [nvg_unified_nuclear_benchmarks_bridge.py](verification/nvg_unified_nuclear_benchmarks_bridge.py) |
| **Мост 10** | Аномалия следа КХД, конформность и дилатон Янга–Миллса (Статья 2) | Почти-конформность без деконфайнмента на всех 8 выживших: $\Delta(M_{\max}) = +0.0108 > 0$, $d_c = 0.1138 < 0.20$, $\gamma = 1.351 < 1.75$, пик $c_s^2 = 0.437$, тождественно бесследовые квартичные связи ($\le 1.1\times 10^{-15}$), 83% кирального восстановления при 0.14% фиксации $W$, устойчивость при дилатоне Мигдала–Шифмана ($250\text{–}517$ МэВ) и сепаратриса на карте $(T,\mu_B)$ (единственный $6/6$ победитель против 5 RMF) | [nvg_unified_trace_anomaly_dilaton_bridge.py](verification/nvg_unified_trace_anomaly_dilaton_bridge.py) |
| **Мост 11** | Кумулянты RHIC BES, решётка HotQCD ($\mu_B=0$) и слияния НЗ (Статья 3) | Подавление $\kappa\sigma^2: 0.904 \to 0.087$ и пик $S\sigma = +0.786$ ($11.5$ ГэВ) на вымораживании BES; согласие с HotQCD $P/T^4, I/T^4$ ($1.3\%\text{–}6.7\%$) при $T \le 140$ МэВ + трикритический порог резонансов $x_s^{\rm crit}\approx 0.68$; $\Gamma_{\rm th}$ согласуется с CPL на $0.36\%$, запирание Штюкельберга $W/W_0 > 1$ выживает при $T=60$ МэВ, горячие TOV $M_{\max}(40\,\mathrm{МэВ})=2.155\,M_\odot$ | [nvg_unified_hic_bns_thermal_bridge.py](verification/nvg_unified_hic_bns_thermal_bridge.py) |
| **Фронтиры 1–6** | Отскок vs No-Go, сверхтяжёлый $Z=120$, гипероны + ОТО $f$-моды, Хейворд QNM, HADES RPA, `NVG-Bench` (Цикл 7) | Обход No-Go ($Q_{S,\min}=1.505$, Вронскиан $<1.1\times 10^{-9}$); $Z=120$ лидирует при $N=172,184$; ОТО $f$-моды ($\nu_f=1.598\text{–}1.993$ кГц, $0.01\%\text{–}0.10\%$ $f$-Love) + скачок $g_1$ $+206$ Гц; $\ell_{\rm NVG}=2.202$ км ($M_{\rm crit}=1.937\,M_\odot$); Архитектура A для HADES ($81.5\times$ Б–Р); `NVG-Bench` `10/10` за `4.02 s` | [test_nvg_six_frontiers.py](verification/test_nvg_six_frontiers.py) · [nvg_bench](nvg_bench/__init__.py) |
| **Фронтиры 7–14** | `1+1D` эхо и стек `O1–O4b`, гребень `O(3)`, гипероны `SU(3)`, деление $Z=120$, охлаждение `Cas A`, глитчи, `HotQCD` CEP, лёгкий сектор (Цикл 8) | Эмерджентное $R_{\rm eff}=0.35\text{–}0.59$ эхо и порог $M_{\rm crit}(0.9)=6.10\,M_\odot$ (нуль-стек `240` `O1–O4b` $p_{\rm KS}=0.955$); гребень `447.7 мкГц` (`μAres`/`LISA`); `9/9` `HotQCD` + CEP `(145, 600) МэВ`; $^{304}120$ $+40.3$ порядка от деления; `Cas A` $3.78\%$/10 л.; $\Sigma m_\nu=58.68$ мэВ и галоскоп `12.80 ГГц` | [test_nvg_cycle8_frontiers.py](verification/test_nvg_cycle8_frontiers.py) · [Отчёт Цикла 8](docs/unified/NVG_CYCLE8_EIGHT_FRONTIERS_2026_11_28_RU.md) |
| **Фронтиры 15–20** | Дочерние вселенные и $D\to\infty$, эргосфера Керра–Хейворда, горячие ПНЗ `SN 1987A`, слияния ДНЗ `ET/CE`, каскутон `DESI DR2` + $S_8$, синтез $Z=120$ (Цикл 9) | $M_{\rm baby}=0.7455\,M_\odot$, древо энтропии и $d_s: 4\to 2$; порог эргосферы $1.937\,M_\odot$ и $\tau_{\rm ergo}=10.4\text{ с}\text{–}1.47\times 10^5\text{ с}$; `SN 1987A` $2.07\text{–}2.94\times 10^{53}$ эрг; `GW170817` выживает vs `GW190425` коллапсирует ($f_{\rm peak}=2.478$ кГц); `DESI` $\Sigma m_\nu$ `2.62σ -> 0.71σ` + ПЧД-трение $S_8=0.7850$; $^{50}\text{Ti}+{}^{249}\text{Cf}$ `138.5 фб` (`3.1 д/соб.` при `6 pμA`) | [test_nvg_cycle9_frontiers.py](verification/test_nvg_cycle9_frontiers.py) · [Отчёт Цикла 9](docs/unified/NVG_CYCLE9_SIX_FRONTIERS_2026_11_30_RU.md) |
| **Фронтиры 21–26** | Маршруты `Z=120` и ориентированный $^{249}\text{Cf}$, плато Пейджа Хейворда, часы $^{229}\text{Th}$, КГ BMV/Диоши, `Z=122–130` и стена $r$-процесса, QPO и «горы» магнетаров (Цикл 10) | $^{48}\text{Ca}+{}^{257}\text{Fm}$ `103.4 пб` vs $^{50}\text{Ti}+{}^{249}\text{Cf}$ `3.07 д/соб.`; Хейворд $M_{\rm Davies}=2.516\,M_\odot$ и плато $6.88\%$; $^{229}\text{Th}$ `3e5×` по $\zeta_{W,\rm DE}$; BMV $S_{\rm CHSH}\to 2.828$ vs LOCC и `LNGS`; обрыв до `0.71 аб` ($Z=124$) и $Z_{\rm wall}=116$; QPO магнетаров (`25.0 / 446.2 Гц` vs `SGR 1806-20`), $B_{\rm break}=2.14\times 10^{15}\text{ Гс}$ и `LVK/ET` | [test_nvg_frontier21_z120_optimal_routes.py](verification/test_nvg_frontier21_z120_optimal_routes.py) · [test_nvg_cycle10_frontiers.py](verification/test_nvg_cycle10_frontiers.py) · [Отчёт Цикла 10](docs/unified/NVG_CYCLE10_FIVE_FRONTIERS_2026_11_30_RU.md) |

### 2.2 Сводная таблица runtime-сравнений с данными, расхождений и статусов

**Легенда:** ✅ согласовано с эталоном / решёткой · ⚙️ условный или калибровочный расчёт · 📏 интервальное предсказание · 📐 математическое тождество / кинематика · ⚪ нуль-тест · ⚠️ расхождение с данными · ❌ открытая проблема или отозванная гипотеза.

| # | Наблюдаемая / сектор | Результат NVG (runtime) | Эксперимент / эталон | Статус и научная граница |
|---|---|---|---|---|
| 1 | Якорь КХД ($M_{\Omega,0}$) | $M_{\Omega,0} = 859 \pm 8$ МэВ ($\approx 91\%$ массы нуклона) | Вычитание $\sigma_{\pi N} \approx 44$ МэВ, $\sigma_{sN} \approx 30$ МэВ из $M_N$ | ⚙️ Заданный входной масштаб (не предсказание) |
| 2 | $M_{\max}$ нейтронной звезды (канон) | $M_{\max} = 2.048\,M_\odot$ (каноническая TOV-цепочка) | PSR J0740+6620: $2.14 \pm 0.10\,M_\odot$ ($-0.92\sigma$) | ⚙️ Условно/внутривыборочно ([run_nvg_suite.py](verification/run_nvg_suite.py)) |
| 3 | Радиус $R_{1.4}$ НЗ (канон) | $R_{1.4} = 12.550$ км (каноническая TOV-цепочка) | NICER J0030: $12.2 \pm 0.5$ км ($+0.70\sigma$); J0437: $11.36 \pm 0.8$ км | ⚙️ Условно/внутривыборочно ([run_nvg_suite.py](verification/run_nvg_suite.py)) |
| 4 | Приливная деформируемость $\Lambda_{1.4}$ | $\Lambda_{1.4} = 519.4$ (TOV + уравнение Хиндерера) | GW170817: $190^{+390}_{-120}$ (пул $+0.84\sigma$) | ⚙️ Условно/внутривыборочно ([nvg_tidal_deformability.py](verification/nvg_tidal_deformability.py)) |
| 5 | Совместный пул НЗ ($\chi_\nu^2$) | Сокращённое $\chi_\nu^2 = 0.684$ по 3 runtime-строкам | Выбор CSS-перехода по J0740 / GW170817 / NICER | ⚙️ Описательная проверка внутри выборки ([nvg_joint_ns_inference.py](verification/nvg_joint_ns_inference.py)) |
| 6 | Соотношение `I-Love-Q` (legacy vs 2-й пор.) | В новом ОДУ 2-го порядка $\tilde{q} = 6.508$ (откл. Yagi–Yunes `0.61%`); старый [nvg_iloveq_plot.py](verification/nvg_iloveq_plot.py) работает **только как преобразование** | Универсальные соотношения Yagi–Yunes | ⚙️ Условно для одного EOS; legacy-график только как преобразование |
| 7 | Слепая энергия симметрии ($j$) | Константа $j = 11.136$ МэВ, $J_{\rm design} = 23.780$ МэВ, $g_\rho = 6.60$ | Остаток Бете–Вайцзеккера падает `202.7 → -3.4 МэВ` (~60×); RMF `4.1–6.8` | 📐 Пререгистрированная идентификация ([отчёт](docs/reports/NVG_J_IDENTIFICATION_RU.md)) |
| 8 | Масса скалярного глюбола ($0^{++}$) | $M_{\rm glueball} = 2 M_\Omega \approx 1.72$ ГэВ | Решёточная КХД: $1.7 \pm 0.1$ ГэВ (эксперимент $f_0(1710)$ не устоялся) | ✅ Совместимо с решёткой ([nvg_glueball_mass.py](verification/nvg_glueball_mass.py)) |
| 9 | PPN в слабом поле и скорость ГВ | $\gamma_{\rm PPN} = 1.0$, $\beta_{\rm PPN} = 1.0$, $c_T = c$, сдвиг периастра $\sim 1.6 \times 10^{-10}$ | Cassini, LLR, GW170817 ($|c_T/c - 1| < 10^{-15}$) | ✅ В пределах точности измерений ([nvg_weak_field_ppn.py](verification/nvg_weak_field_ppn.py)) |
| 10 | Инстантон Генезиса и $H_0$ (цикл $n=77$) | $N_e \in [52.68, 53.38]$, горизонт поворота даёт $H_0 \in [54.3, 108.5]$ км/с/Мпк (середина $\approx 76.8$) | SH0ES $73.04 \pm 1.04$, Planck $67.4$; lite-сравнение CMB низких $\ell$ — **не likelihood Planck** | 📏 Интервальное предсказание ([nvg_cmb_lowl_refit.py](verification/nvg_cmb_lowl_refit.py)) |
| 11 | Рост структур $S_8$ и ТЭ DESI | $S_8 \approx 0.851$ ($4.4\sigma$ от линзирования); прежний механизм $w_0\text{–}w_a$ в отставке | Плавление сдвигается в сторону *ухудшения* $S_8$; нет совместной области с DESI DR2 | ⚠️ Ухудшает напряжение; открытая проблема ([nvg_s8_tension_check.py](verification/nvg_s8_tension_check.py)) |
| 12 | Охлаждение белых карликов и LZ 248 кэВ | Сдвиг возраста БК $\Delta t/t \approx -1.8\times 10^{-6}$; кинематический экран LZ исключает упругое рассеяние мод $0.783 / 1.245$ ГэВ | Погрешность Gaia/SDSS $\sim 5\%$; для 248 кэВ нужен кандидат $\ge 70.66$ ГэВ | ⚪ / 📐 Ненаблюдаемо мал для БК; LZ не объяснён моделью ([разбор](docs/reports/NVG_LZ_248KEV_AUDIT_RU.md)) |
| 13 | Скан тёмного фотона SN1987A | Условный (conditional) sensitivity-скан без источникового likelihood и транспорта не устанавливает предел Раффельта | Тест требует полноценного расчёта переноса и спектрального likelihood SN1987A | ⚙️ Условный (без доказательств; физический вывод заблокирован) |
| 14 | Физические кривые охлаждения (Cas A / гипероны / $g$-моды) | В холодной баротропной EOS тождественно $N^2 = 0$; без $\Gamma_1(Y_i)$ и матричных элементов физический расчёт не замкнут | Наблюдательные утверждения по Cas A, гиперонной загадке и частотам $g$-мод сняты до появления микрофизики | ❌ Заблокировано ([nvg_cooling_gmode_dependency_audit.py](verification/nvg_cooling_gmode_dependency_audit.py)) |
| 15 | Стохастический фон ГВ (PTA / NANOGrav) | **Отозвано.** Аудит ПЧД фиксирует дефицит амплитуды $\sim 3\times 10^5$ в seed-окне, а космологический отскок лежит в мкГц-полосе | Сигнал PTA текущей моделью не объясняется и механизма не имеет | ❌ Отозвано ([P1-S3-pbh-nanograv-audit.json](verification/P1-S3-pbh-nanograv-audit.json)) |
| 16 | Сверхмассивные ЧД JWST ($z=6\text{–}15$) | **Объектное заявление JWST отозвано:** нет машиночитаемого каталога, модели заселённости и likelihood отбора | Шаблон ступеней ПЧД $0.38 \times 4^N\,M_\odot$ условен и не нормирован как доля ТМ | ❌ Отозвано ([nvg_prospective_falsification_reach.py](verification/nvg_prospective_falsification_reach.py)) |
| 17 | FRB-статистика, гомохиральность ДНК и бариогенезис | Отсутствуют связанные каталоги DM/масс магнетаров, молекулярный PVED и washout-сеть CP-нарушения | Прежние эмпирические сопоставления и проценты доверия сняты как неподтверждённые | ❌ Отозвано ([nvg_chime_frb_check.py](verification/nvg_chime_frb_check.py), [nvg_dna_chirality.py](verification/nvg_dna_chirality.py)) |
| 18 | Квантовые основания (Белл / Маделунг / $1/\alpha$) | Форма Маделунга воспроизводит $|\psi|^2$, а контекстуальная квантовая $\theta$ даёт $S=2\sqrt{2}$; классическая локальная $\theta$ даёт $S \le 2$ | Квантовая механика является *входом* представления, а не выводом из классического действия | 📐 Представление, не вывод ([nvg_bell_from_action.py](verification/nvg_bell_from_action.py)) |

---

## 3. Ключевые проверяемые предсказания (фальсифицируемость)

Все строки ниже являются **форвардными расчётами** или **условными тестами расширений**, ожидающими независимых данных (никакое текущее подтверждение не заявляется).

| Канал / Наблюдаемая | Предсказание модели | Эксперимент | Критерий фальсификации | Скрипт |
|---|---|---|---|---|
| Момент инерции и квадруполь `PSR J0737-3039A` | $\tilde{q} = 6.508$ (2-й пор. Хартл, канон EOS); $I_A$ из условной полосы | Радиотайминг (SKA / MeerKAT) | Выход измеренного $(I_A, \Lambda_A, R_A)$ за условную полосу прогноза | [nvg_ns_frozen_forecasts.py](verification/nvg_ns_frozen_forecasts.py) |
| Поверхностное красное смещение и пост-мержер НЗ | $z_{\rm surf} \approx 0.222$ ($1.4\,M_\odot$); $f_{\rm peak} \approx 2.42$ кГц ($R_{1.6} \approx 12.65$ км) | STROBE-X / eXTP; LIGO O5 / ET | Отклонение прямого измерения $z_{\rm surf}$ или пика $f_{\rm peak}$ | [nvg_ns_redshift.py](verification/nvg_ns_redshift.py) |
| Спектр $\rho$-мезона в ядерной материи | Селектор архитектур: полюс $\ge 755$ МэВ (арх. A) или $715\text{–}755$ МэВ (арх. B) | HADES / CBM (FAIR) / NICA | Надёжный полюс $< 715$ МэВ или отсутствие сдвига/уширения | [HADES_PREREGISTRATION.md](verification/HADES_PREREGISTRATION.md) |
| Треугольник масс нейтрино ($\theta$-seesaw) | $\Sigma m_\nu = 59.0$ мэВ; $m_\beta = 8.9$ мэВ (исправл. с прежних 29 мэВ); $m_{\beta\beta} \le 6.4$ мэВ | CMB-S4 · Project 8 · $0\nu\beta\beta$ | $\Sigma m_\nu < 45$ мэВ, $m_\beta > 20$ мэВ или $m_{\beta\beta} > 10$ мэВ исключают сектор | [nvg_sigma_mnu_corner.py](verification/nvg_sigma_mnu_corner.py), [nvg_katrin_mbeta.py](verification/nvg_katrin_mbeta.py) |
| Карточка эхо ГВ на кандидатах O4 | Для $M_{\rm tot} = 61.8\text{–}70.2\,M_\odot$: $\Delta t_{\rm echo} = 20.0\text{–}23.9$ мс, $f_{\rm QNM} = 245\text{–}278$ Гц | Полный когерентный стек LIGO O4+ | Нулевой глубокий стек O4 на табличных задержках гонит $R_{\rm eff} \to 0$ | [nvg_echo_o4_observers.py](verification/nvg_echo_o4_observers.py) |
| Тензорная мода и двупреломление CMB | $r(\ell < 10) < 0.001$; статическая ветвь $\beta_{\rm biref} = 0$ | LiteBIRD | Детекция $r > 0.001$ или подтверждение $\beta \neq 0$ (фиксирует $\gamma_{\rm topo}\Delta\theta$) | [nvg_litebird_prediction.py](verification/nvg_litebird_prediction.py), [nvg_cmb_birefringence.py](verification/nvg_cmb_birefringence.py) |
| RHIC Bell Test (смерть запутанности при $T_c$) | $S_{\rm CHSH}(T > T_c = 157\text{ МэВ}) \to 0$ (будущий протокол) | RHIC BES-II / тяжелые ионы | Сохранение квантовой Белл-корреляции $S > 2$ выше деконфайнмента | [nvg_rhic_bell_test.py](verification/nvg_rhic_bell_test.py) |
| Безгоризонтный приливный нагрев и сверхизлучение | Нулевой фазовый сдвиг поглощения в EMRI (против ~32 циклов Керра); полоса ПЧД $M \sim 10^{-6} M_\odot$ | LISA / наблюдательная астрофизика | Обнаружение стандартного керровского поглощения ~32 циклов или горизонта | [nvg_tidal_heating_null.py](verification/nvg_tidal_heating_null.py), [nvg_theta_superradiance.py](verification/nvg_theta_superradiance.py) |
| Галоскоп линии $\theta$-ТМ (`c_nu = 1`) | $m_\theta = 53.2$ мкэВ, $f_\theta = 12.86$ ГГц, $g_{\theta\gamma\gamma}^{\rm KSVZ} = 2.08\times 10^{-14}\text{ ГэВ}^{-1}$; $\sim 18$ ч при $\beta^2 = 10^4$ | Окно ORGAN / фиксированный диэл. стек | Нулевой целевой поиск исключает KSVZ-ориентир (с учётом доли $f_{\rm DM} = 0.24$) | [nvg_theta_haloscope_design.py](verification/nvg_theta_haloscope_design.py) |

---

## 4. Архитектура модели и профильные аудиты

Теоретический каркас строится вокруг единого калибровочного масштаба $M_{\Omega,0} = 859 \pm 8$ МэВ и делится на три сектора, разделённых по степени математической замкнутости:

1. **Плотная ядерная материя (VMF) и конечные ядра:** однокомпонентное `source_complete` действие строго не даёт насыщения и самосвязанных капель Томаса–Ферми ($C = 2.72164 > 1/4$, $\lambda_{c}^{\rm formal} \approx 0.0011$ против $1.05$; см. [аудит Q4](docs/reports/NVG_SOURCE_COMPLETE_Q4_DROPLET_AUDIT_RU.md), [NN-аудит](docs/reports/NVG_SOURCE_COMPLETE_NN_STATIC_AUDIT_RU.md), [S-wave порог](docs/reports/NVG_SOURCE_COMPLETE_FORMAL_SWAVE_THRESHOLD_AUDIT_RU.md)). Добавление скалярного потенциала с шестой степенью и квартичного векторного плавления (**Мосты 1–5**) устраняет этот разрыв: единая фиксация параметров из бесконечной материи воспроизводит 6 дважды магических ядер в схеме Дирака–Хартри без единой подгонки по ядрам.
2. **Универсальность плотностного предела и конечные температуры:** для потенциалов $U \sim a W^p$ доказан предел $\lim (P/\varepsilon) = \lim (dP/d\varepsilon) = \max(1/3, (p-2)/(p+2))$ ([отчёт](docs/reports/NVG_DENSITY_UNIVERSALITY_RU.md)); при $T > 0$ построены 160+32 строк комплексного отклика и 32 строки composition-Гессиана, удовлетворяющих тождеству Уорда на уровне $10^{-15}$ ([тепловой отклик](docs/reports/NVG_THERMAL_MASTER_RESPONSE_RU.md), [Hessian](docs/reports/NVG_THERMAL_COMPOSITION_HESSIAN_RU.md), [статический предел](docs/reports/NVG_THERMO_STATIC_ZERO_MODE_RU.md)).
3. **Космология, регулярное ядро и прикладная ветка:** проанализированы условный type-II вихревой сектор ($\beta = 2.53 > 1$, [отчёт](docs/reports/NVG_SOURCE_COMPLETE_CONDITIONAL_VORTEX_SECTOR_AUDIT_RU.md)), кинематическое замыкание минимального вакуума ([отчёт](docs/reports/NVG_SOURCE_COMPLETE_MINIMAL_VACUUM_CLOSURE_AUDIT_RU.md)) и **прикладной аудит генерации энергии** ([nvg_generator_practical_audit.py](verification/nvg_generator_practical_audit.py), [отчёт](verification/NVG_GENERATOR_PRACTICAL_AUDIT_RU.md)), который отбрасывает неподтверждённые вакуумные/over-unity схемы и оставляет расчётную инженерную модель термоэлектрического генератора (Seebeck) на отходящем тепле.

---

## 5. Быстрый старт и воспроизводимость

Обычный научный контур поддерживается на **Python 3.12** с зафиксированными версиями в [requirements.txt](requirements.txt) и [constraints-python312.txt](constraints-python312.txt) (`NumPy 1.26.4`, `SciPy 1.13.1`, `mpmath 1.3.0`, `PyCBC`).

```bash
# 1. Создать окружение Python 3.12 и установить зафиксированные зависимости
python3.12 -m venv .venv-research
.venv-research/bin/python -m pip install -r requirements.txt -c constraints-python312.txt
.venv-research/bin/python -m pip check

# 2. Быстрый 10-тестовый кросс-масштабный бенчмарк NVG-Bench (~4 с для NVG-Bridge8)
python3 -B -m nvg_bench

# 3. Запустить каноническую научную верификацию (единая точка входа, как в GitHub Actions)
.venv-research/bin/python verification/run_verification.py
```

### Что проверяет [`verification/run_verification.py`](verification/run_verification.py)
1. **Целостность реестра и артефактов:** валидирует [реестр скриптов и артефактов](verification/registry.json) и манифесты [`verification/data/provenance.json`](verification/data/provenance.json) и [`verification/artifact_manifest.json`](verification/artifact_manifest.json).
2. **Интеграционный реестр (`P4-S1`):** запускает [nvg_predictive_research_ledger.py](verification/nvg_predictive_research_ledger.py) с аутентификацией всех живых производителей и артефактов.
3. **Канонический runtime-отчёт:** пересчитывает `M_max`, `R_1.4`, `Lambda_1.4` и `chi2` через [`verification/run_nvg_suite.py`](verification/run_nvg_suite.py) в [NVG_FINAL_REPORT.md](docs/reports/NVG_FINAL_REPORT.md).
4. **Полный семантический `pytest`:** выполняет `python -m pytest -q verification` по всем 120+ тестовым наборам.

*(Отдельная команда [`verification/run_all_checks.py`](verification/run_all_checks.py) является лишь process-smoke проверкой запускаемости скриптов и не считается научным свидетельством.)*

<details>
<summary>Точечные команды для Мостов 1–11, Фронтиров 1–14 и графиков статей 4–9</summary>

```bash
# Циклы 7–8: Фронтиры 1–14 и 10-тестовый бенчмарк NVG-Bench (6 + 8 passed)
python3 -B -m pytest -q verification/test_nvg_six_frontiers.py verification/test_nvg_cycle8_frontiers.py
python3 -B -m nvg_bench --models NVG-Bridge8 FSUGold IU-FSU FSUGarnet NL3 FSUGold2

# Перегенерация векторных графиков (PDF + 300 DPI PNG) для Статей 4–9
python3 -B verification/nvg_paper4_nonsingular_gravity_figures.py
python3 -B verification/nvg_paper5_realtime_fmodes_hades_figures.py
python3 -B verification/nvg_paper6_superheavy_nvgbench_figures.py
python3 -B verification/nvg_paper7_gw_combs_echo_o4_figures.py
python3 -B verification/nvg_paper8_qcd_cep_ns_dynamics_figures.py
python3 -B verification/nvg_paper9_deformed_z120_light_sector_figures.py

# Валидация сохранённых артефактов мостов 1–11 (zero refit)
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

## 6. Структура репозитория

```text
NVG-Research/
├── README.md                              # Английская документация (зеркало)
├── README_RU.md                           # Русская документация (этот файл)
├── nvg_bench/                             # Открытый 10-тестовый пакет-бенчмарк (python -m nvg_bench)
├── docs/
│   ├── unified/                           # Отчёты сквозных циклов (Циклы 1–8: Мосты 1–11 и Фронтиры 1–14)
│   └── reports/                           # Профильные аудиты, PUBLIC_STATUS.md, NVG_FINAL_REPORT.md
├── verification/                          # Код физики, Мосты 1–11, Фронтиры 1–14, генераторы графиков, тесты
│   ├── run_verification.py                # Главная научная точка входа CI
│   ├── run_nvg_suite.py                   # Канонический runtime-отчёт (TOV + Hinderer)
│   ├── nvg_predictive_research_ledger.py  # Сводный fail-closed реестр P4-S1
│   ├── registry.json                      # Индекс ролей скриптов, тестов и артефактов
│   ├── artifact_manifest.json             # SHA-256 контрольные суммы сгенерированных артефактов
│   ├── data/                              # Входные каталоги и provenance.json
│   └── nvg_*.py / test_*.py               # Физические модули, мосты, фронтиры и pytest-наборы
├── preprints/                             # Статьи 1–9 (REVTeX 4.2 TeX/PDF + 36 векторных/PNG графиков)
├── article/                               # Опубликованные статьи и материалы
├── visualization/                         # Интерактивные 3D HTML-визуализации
├── requirements.txt                       # Зависимости Python
└── constraints-python312.txt              # Зафиксированные версии (NumPy 1.26.4, SciPy 1.13.1 и др.)
```

---

## 7. Исторические препринты (Zenodo)

<details>
<summary>Библиография опубликованных препринтов (не текущее runtime-свидетельство)</summary>

Опубликованные названия и ссылки сохранены как историческая библиография (не текущее runtime-свидетельство). Их выводы не становятся автоматически результатами текущей исполняемой модели.

- [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20214457-blue.svg)](https://doi.org/10.5281/zenodo.20214457) *Lattice Sigma Terms as an Anchor for the Dense Nuclear Matter Equation of State*
- [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20269567-blue.svg)](https://doi.org/10.5281/zenodo.20269567) *Analytic Derivation of the Dense Matter Equation of State and Maximum Neutron Star Mass via QCD Vacuum Condensate Phase Transitions*
- [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20269725-blue.svg)](https://doi.org/10.5281/zenodo.20269725) *Geometric Truncation of Low-Multipole CMB Power and Null B-Mode Prediction from a QCD-Scale Euclidean Instanton Bounce*
- [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20269816-blue.svg)](https://doi.org/10.5281/zenodo.20269816) *A Discrete Cyclic Mass Hierarchy 4^N for Primordial Black Holes: Bridging Asteroid-Mass Dark Matter to Early JWST Heavy Seeds*
- [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20270025-blue.svg)](https://doi.org/10.5281/zenodo.20270025) *Resolution of the Slow-Rotating Magnetar Paradox via QCD Vacuum Permeability Phase Transitions*
- [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20270202-blue.svg)](https://doi.org/10.5281/zenodo.20270202) *Eliminating the Observer Effect: Wave Function Collapse as Deterministic Topological Reconnection in a Condensate Vacuum*
- [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20463836-blue.svg)](https://doi.org/10.5281/zenodo.20463836) *Neutron Star Structure from a Single QCD Parameter: Equation of State, Tidal Deformability, and Cooling Threshold in the Null-Vector Gravity Framework*
- [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20473318-blue.svg)](https://doi.org/10.5281/zenodo.20473318) *Dynamics of the QCD Vacuum Condensate Amplitude in Dense Matter and Cosmology* (историческое предложение; в `source_complete` действии векторная энергия расходится как $W^{-2}$, плавление при $2.05\,n_0$ не поддерживается)
- [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20476890-blue.svg)](https://doi.org/10.5281/zenodo.20476890) *Seven Results of the Vacuum Condensate: From Nuclear Matter to Quantum Mechanics* (иллюстрации Маделунга и Эйнштейна–Картана; сектор кручения в поддерживаемом действии отсутствует)
- [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20485836-blue.svg)](https://doi.org/10.5281/zenodo.20485836) *Resolution of the Hyperon Puzzle via QCD Vacuum Condensate Melting in the NVG/VMF Framework* (полной $\beta$-равновесной EOS и likelihood в репозитории нет)
- [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21812161-blue.svg)](https://doi.org/10.5281/zenodo.21812161) *A Point-Like Dark-Matter Target at 12.8 GHz from a QCD-Anchored Vacuum Condensate: Theory and Haloscope Test Protocol* (условный целевой протокол с параметром $c_\nu$; воспроизведён в [nvg_theta_haloscope_design.py](verification/nvg_theta_haloscope_design.py))

</details>

---

**Автор:** Олег Кириченко (`Oleg Kirichenko`) — Независимый исследователь — urevich55@gmail.com  
**Лицензия:** MIT License — см. [LICENSE](LICENSE).
