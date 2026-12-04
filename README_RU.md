# Гравитация Нулевого Вектора (NVG) и Вакуумная Массовая Фракция (VMF)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-green.svg)](https://python.org)
[![CI Build & Verification](https://github.com/infosave2007/vmf/actions/workflows/verify.yml/badge.svg)](https://github.com/infosave2007/vmf/actions/workflows/verify.yml)

**English version:** [README.md](README.md) · **Политика публикаций и provenance:** [PUBLICATION_STATUS.md](docs/reports/PUBLICATION_STATUS.md)

**NVG / VMF** — единая теоретическая модель, которая связывает микромир (атомные ядра, протоны и сверхтяжёлые элементы) и макромир (нейтронные звёзды, чёрные дыры и эволюцию Вселенной) через один общий вакуумный масштаб **без переподгонки параметров между секторами** (`zero-refit`, $k_{\rm fin,nuc}=0$).

> [!IMPORTANT]
> **Граница научной строгости (`evidence_weight = 0.0`):** все расчёты и кросс-секторные мосты в репозитории имеют нулевой независимый эмпирический вес (`observed_likelihood = None`). Документ честно разделяет: (1) математически замкнутые мосты без переподгонки, (2) условные сопоставления с эталонами, (3) проверяемые прогнозы для будущих экспериментов и (4) честные нулевые результаты, напряжения и отозванные гипотезы. См. [PUBLICATION_STATUS.md](docs/reports/PUBLICATION_STATUS.md) и [реестр доказательств](docs/reports/NVG_EVIDENCE_STATUS_RU.md).

### Навигация
1. [Главная идея за 60 секунд: 3 простые формулы](#1-главная-идея-за-60-секунд-3-простые-формулы)
2. [Опубликованная серия статей (`Papers 1–18`, Zenodo)](#2-опубликованная-серия-статей-papers-118-zenodo)
3. [Сводная таблица результатов: совпадения, честные границы и полный индекс](#3-сводная-таблица-результатов-совпадения-честные-границы-и-полный-индекс)
4. [Главные проверяемые предсказания (как доказать или опровергнуть NVG)](#4-главные-проверяемые-предсказания-как-доказать-или-опровергнуть-nvg)
5. [Архитектура модели и профильные аудиты](#5-архитектура-модели-и-профильные-аудиты)
6. [Быстрый старт и воспроизводимость](#6-быстрый-старт-и-воспроизводимость)
7. [Структура репозитория](#7-структура-репозитория)
8. [Исторические препринты (Zenodo)](#8-исторические-препринты-zenodo)

---

## 1. Главная идея за 60 секунд: 3 простые формулы

Чтобы понять суть всей теории за минуту и не утонуть в длинных уравнениях — посмотрите на **три короткие формулы**, из которых вырастают все 18 статей (`Papers 1–18`):

### Формула 1 — Откуда берётся масса и почему звёзды не сжимаются в точку («пружина вакуума»)

$$m_{\rm eff} = M_N \frac{W}{W_0} - g_s s, \qquad U_W(W) = \frac{\lambda_W}{4}\left(W^2 - W_0^2\right)^2$$

* **Простыми словами:** Около **91% массы обычного вещества** (протонов и нейтронов) возникает из-за натяжения вакуумного конденсата КХД с масштабом $W_0 = 859\text{ МэВ}$ ($\lambda_W = 1.05$). У этого вакуума есть жёсткий предел плотности энергии $\rho_c = \frac{\lambda_W}{4} W_0^4 = 1.429 \times 10^{11}\text{ МэВ}^4$ — своеобразный «отбойник», который не даёт ни чёрным дырам, ни ранней Вселенной схлопнуться в бесконечную сингулярность.

### Формула 2 — Гравитация без «призраков» (замок каскутона)

$$\mathcal{L}_X + 2 X \mathcal{L}_{XX} \equiv 0$$

* **Простыми словами:** Одно тождество автоматически убирает неустойчивые «духовые» моды гравитации, жёстко фиксирует скорость гравитационных волн на скорости света ($c_T = c$), разрешает неосингулярный космологический отскок, позволяет описать динамическую тёмную энергию `DESI DR2` $(w_0, w_a)$ без призраков и сохраняет квантовую запутанность в настольных экспериментах типа `BMV`.

### Формула 3 — Мост «протон $\leftrightarrow$ чёрная дыра» (формула-визитка NVG)

$$\boxed{\; M_{\rm vac} \equiv \frac{M_{\rm Pl}^3}{W_0^2} = 2.211\,M_\odot \quad \Longrightarrow \quad M_{\rm crit} = \frac{9}{4\sqrt{2\pi\lambda_W}}\,\frac{M_{\rm Pl}^3}{W_0^2} = 1.9369\,M_\odot \;}$$

* **Простыми словами:** В натуральных единицах ($\hbar = c = 1$) единственная комбинация массы Планка и масштаба вакуума $W_0$ — прямой аналог предела Чандрасекара $M_{\rm Pl}^3/m_p^2$, но заданный **вакуумом КХД** — мгновенно порождает все главные пороговые массы Вселенной без единой подгонки:

| Космический порог | Точная формула через $M_{\rm vac} = M_{\rm Pl}^3 / W_0^2$ | Значение | Смысл |
|---|---|---|---|
| **Дочерняя вселенная** (`Frontier 15`) | $\dfrac{\sqrt{3}}{2\sqrt{2\pi\lambda_W}}\,M_{\rm vac}$ | **$0.7455\,M_\odot$** | Минимальная масса ЧД для пережатия горловины в ядре Хейворда |
| **Горизонт ЧД и остаток Пейджа** (`Frontiers 4, 16, 22`) | $\dfrac{9}{4\sqrt{2\pi\lambda_W}}\,M_{\rm vac}$ | **$1.9369\,M_\odot$** | Порог появления горизонта событий и вечный холодный остаток испарения ($T_H \to 0$) |
| **Предел нейтронной звезды** (`Paper 1 / Bridge 8`) | $\approx 0.948\,M_{\rm vac}$ | **$2.097\,M_\odot$** | Максимальная масса холодной НЗ из уравнения ТОV (при $R_{1.4} = 12.96\text{ км}$, $\Lambda_{1.4} = 577.6$) |
| **Пик Хокинга (точка Дэвиса)** (`Frontier 22`) | $\dfrac{27\sqrt{3}}{16\sqrt{2\pi\lambda_W}}\,M_{\rm vac}$ | **$2.5161\,M_\odot$** | Точка максимума $T_H(M)$, ниже которой ЧД перестаёт нагреваться и начинает остывать |

> Именно поэтому самые тяжёлые нейтронные звёзды ($\sim 2.1\,M_\odot$) и самые лёгкие чёрные дыры ($\sim 1.94\,M_\odot$) лежат вплотную друг к другу — обоими масштабами управляет одна и та же величина $M_{\rm Pl}^3 / W_0^2$.

---

## 2. Опубликованная серия статей (`Papers 1–18`, Zenodo)

Все восемнадцать статей (`REVTeX 4.2`, двухколоночный формат, 69 векторных графиков) опираются на **один и тот же замороженный двухконденсатный лагранжиан** (`NVG-Bridge8`, $k_{\rm fin,nuc} = 0$, нулевая переподгонка параметров между секторами). Все расчёты строго соблюдают контракт `evidence_weight = 0.0` (`observed_likelihood = None`).

| № | Статья и охват | Главный результат без переподгонки | Препринт / Графики | Zenodo DOI |
|---|---|---|---|---|
| **Paper 1** | *Конечные ядра, тождества Уорда и нейтронные звёзды* (`Мосты 1–9B`) | Ограниченная снизу EOS (`M_max = 2.097 M_sun`, `R_1.4 = 12.96 км`, `Lambda_1.4 = 577.6`), 6 магических ядер при $k_{\rm fin,nuc}=0$, цепочка `Sn100..Sn134`, `I-Love-Q` и тождества Уорда ($4.4\times 10^{-15}$) | [PDF](preprints/NVG_Zero_Refit_Nuclear_NS_Paper.pdf) · [TeX](preprints/NVG_Zero_Refit_Nuclear_NS_Paper.tex) · [Графики](preprints/figures_unified_paper) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24569907-blue.svg)](https://doi.org/10.5281/zenodo.24569907) |
| **Paper 2** | *Почти-конформные ядра нейтронных звёзд без деконфайнмента* (`Мост 10`) | Положительная следовая аномалия ($\Delta = +0.0108$), $d_c = 0.1138 < 0.20$, $\gamma = 1.351 < 1.75$ в адронной фазе, запирание $W$ Штюкельберга (0.14% vs 83% кирального падения), дилатон Янга–Миллса (`6/6` против 5 RMF) | [PDF](preprints/NVG_Near_Conformal_Cores_Without_Deconfinement_Paper2.pdf) · [TeX](preprints/NVG_Near_Conformal_Cores_Without_Deconfinement_Paper2.tex) · [Графики](preprints/figures_paper2_trace_anomaly) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24628701-blue.svg)](https://doi.org/10.5281/zenodo.24628701) |
| **Paper 3** | *Кумулянты тяжёлых ионов, решётка HotQCD и горячие слияния НЗ* (`Мост 11`) | Подавление $\kappa\sigma^2: 0.904 \to 0.087$ и пик $S\sigma = 0.786$ на RHIC BES; согласие с HotQCD $\mu_B=0$ ($1.3\%\text{–}6.7\%$, $T \le 140$ МэВ); CPL $\Gamma_{\rm th}$ (`0.36%`), выживание $W/W_0>1$ при $T=60$ МэВ ($M_{\max}=2.155\,M_\odot$) | [PDF](preprints/NVG_HIC_Cumulants_Lattice_BNS_Merger_Paper3.pdf) · [TeX](preprints/NVG_HIC_Cumulants_Lattice_BNS_Merger_Paper3.tex) · [Графики](preprints/figures_paper3_hic_bns) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24630004-blue.svg)](https://doi.org/10.5281/zenodo.24630004) |
| **Paper 4** | *Космологический отскок без No-Go и регулярные ЧД Хейворда* (`Фронтиры 1 + 4`) | Символьный обход запрета Хорндески ($\mathcal{L}_X + 2X\mathcal{L}_{XX} \equiv 0$, $Q_{S,\min}=1.505$, Вронскиан $<1.9\times 10^{-9}$), срез `LiteBIRD` $\ell < 10$; Хейворд $\ell_{\rm NVG}=2.202$ км ($M_{\rm crit}=1.937\,M_\odot$), сжатие тени `-5.03%`, QNM и нуль `LISA` | [PDF](preprints/NVG_Nonsingular_Bounce_Hayward_QNM_Paper4.pdf) · [TeX](preprints/NVG_Nonsingular_Bounce_Hayward_QNM_Paper4.tex) · [Графики](preprints/figures_paper4_nonsingular_gravity) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24633046-blue.svg)](https://doi.org/10.5281/zenodo.24633046) |
| **Paper 5** | *Полные ОТО $f$-моды, гиперонный скачок $g_1$ и дилептоны HADES* (`Фронтиры 3 + 5`) | Полные ОТО $f$-моды ($1.598\text{–}1.993$ кГц, `0.01%–0.10%` $f$-Love); аудит гиперонов $SU(6)$ + скачок $g_1$ `+206.2 Гц`; матрица `5×5 Schur–Ward` ($<6\times 10^{-14}$), Архитектура A (`81.54×` Браун–Ро при $820$ МэВ) и $\zeta/\eta = 1.522$ | [PDF](preprints/NVG_Realtime_GR_Fmodes_HADES_Dileptons_Paper5.pdf) · [TeX](preprints/NVG_Realtime_GR_Fmodes_HADES_Dileptons_Paper5.tex) · [Графики](preprints/figures_paper5_realtime_fmodes_hades) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24633051-blue.svg)](https://doi.org/10.5281/zenodo.24633051) |
| **Paper 6** | *Остров стабильности $Z=120$ (`zero-refit`) и пакет `NVG-Bench`* (`Фронтиры 2 + 6`) | Спектральный прогноз $Z=120$ на $N=184$ ($\delta_{2p}=4.613$ МэВ) и дважды магический $(120,172)$ ($\delta_{2p}=6.975$ МэВ) + $\alpha$-цепочки $^{304}120$; бенчмарк `nvg_bench`: **`NVG-Bridge8` `10/10` за `4.02 s`** против 5 RMF (`5–8/10`) | [PDF](preprints/NVG_Superheavy_Z120_NVGBench_Paper6.pdf) · [TeX](preprints/NVG_Superheavy_Z120_NVGBench_Paper6.tex) · [Графики](preprints/figures_paper6_superheavy_nvgbench) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24633053-blue.svg)](https://doi.org/10.5281/zenodo.24633053) |
| **Paper 7** | *Гребёнки ГВ: `1+1D` эхо, 240-событийный стек `O1–O4b` и космо-гребень `448 мкГц`* (`Фронтиры 7 + 8`) | Эмерджентное отражение $R_{\rm eff}=0.35\text{–}0.59$ и порог спина Керра–Хейворда $M_{\rm crit}(0.9)=6.10\,M_\odot$ (`O1–O4b` $N=240$, $p_{\rm KS}=0.955$); точный $O(3)$-отскок $\beta/H=12{,}663$ с пиком на $447.7\text{ мкГц}$ для `μAres`/`LISA` | [PDF](preprints/NVG_GW_Combs_Echoes_O4Stack_muAres_LISA_Paper7.pdf) · [TeX](preprints/NVG_GW_Combs_Echoes_O4Stack_muAres_LISA_Paper7.tex) · [Графики](preprints/figures_paper7_gw_combs_echo_o4) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24635513-blue.svg)](https://doi.org/10.5281/zenodo.24635513) |
| **Paper 8** | *Поляков-`HotQCD` (`9/9`), критическая точка КХД, гипероны `SU(3)`, `Cas A` и глитчи Велы* (`Фронтиры 9, 11–13`) | `9/9` согласие с `HotQCD` и CEP `(145, 600) МэВ`; теорема компромисса `SU(3)` ($1.966\,M_\odot$ vs $2.080\,M_\odot$); спад `Cas A` $3.78\%$/10 л. + $M_{\rm dUrca}=1.917\,M_\odot$; Кеплер $\ge 779.5$ Гц и кора Велы ($m_n^*/m_n \le 3.081$) | [PDF](preprints/NVG_Polyakov_QCD_CEP_NS_Cooling_Hyperons_Paper8.pdf) · [TeX](preprints/NVG_Polyakov_QCD_CEP_NS_Cooling_Hyperons_Paper8.tex) · [Графики](preprints/figures_paper8_qcd_cep_ns_dynamics) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24635516-blue.svg)](https://doi.org/10.5281/zenodo.24635516) |
| **Paper 9** | *Деление деформированного $Z=120$ и лёгкий $\nu$–$\theta$ сектор* (`Фронтиры 10 + 14`) | Релаксация $\beta_2$ на $^{294}\text{Og}$ ($1.874$ МэВ RMS), $^{304}120$ ($B_f=8.365$ МэВ, $+40.3$ порядка от деления); $\Sigma m_\nu=58.68$ мэВ ($2.62\sigma$ тяга `DESI DR2`), галоскоп `12.802 ГГц` и суперрадианс ПЧД ($10^{-6}\,M_\odot$) | [PDF](preprints/NVG_Deformed_Z120_Fission_Light_Sector_Paper9.pdf) · [TeX](preprints/NVG_Deformed_Z120_Fission_Light_Sector_Paper9.tex) · [Графики](preprints/figures_paper9_deformed_z120_light_sector) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24635518-blue.svg)](https://doi.org/10.5281/zenodo.24635518) |
| **Paper 10** | *Дочерние вселенные Израэля, предел $D\to\infty$, эргосфера Керра–Хейворда и каскутон `DESI DR2` + $S_8$* (`Фронтиры 15, 16, 19`) | $M_{\rm baby}=0.7455\,M_\odot < 1.937\,M_\odot$, древо энтропии, $V_{50}=1.73\times 10^{-13}$, $d_s: 4\to 2$; эргосфера с $1.937\,M_\odot$ и $\tau_{\rm ergo}=10.4\text{ с}\text{–}1.47\times 10^5\text{ с}$; каскутон ($w_0=-0.747, w_a=-0.915$) снимает `DESI` $\Sigma m_\nu$ `2.62σ -> 0.71σ` + ПЧД-трение $S_8=0.7850$ | [PDF](preprints/NVG_Baby_Universes_Ergoregion_DESI_Cuscuton_Paper10.pdf) · [TeX](preprints/NVG_Baby_Universes_Ergoregion_DESI_Cuscuton_Paper10.tex) · [Графики](preprints/figures_paper10_baby_universe_ergoregion_desi) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24677246-blue.svg)](https://doi.org/10.5281/zenodo.24677246) |
| **Paper 11** | *Горячие протонейтронные звёзды (`SN 1987A`), пост-слияние `ET/CE` и сечения синтеза $Z=120$* (`Фронтиры 17, 18, 20`) | ПНЗ $M_{G,\max}(s=4)=2.302\,M_\odot$ и `SN 1987A` $2.07\text{–}2.94\times 10^{53}$ эрг (без 2-го всплеска); `GW170817` выживает ($M_{\rm thres}=3.190\,M_\odot$), `GW190425` коллапсирует, $f_{\rm peak}=2.478$ кГц; $^{50}\text{Ti}+{}^{249}\text{Cf}$ `138.5 фб` (`3.1 д/событие` при `6 pμA`) | [PDF](preprints/NVG_PNS_Supernovae_BNS_PostMerger_Z120_Synthesis_Paper11.pdf) · [TeX](preprints/NVG_PNS_Supernovae_BNS_PostMerger_Z120_Synthesis_Paper11.tex) · [Графики](preprints/figures_paper11_pns_bns_z120_synthesis) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24677256-blue.svg)](https://doi.org/10.5281/zenodo.24677256) |
| **Paper 12** | *Испарение Хейворда (плато Пейджа), дрейф вакуума $^{229}\text{Th}$ и настольная КГ BMV / Пенроуз–Диоши* (`Фронтиры 22, 23, 24`) | Точка Дэвиса $2.516\,M_\odot$, замерзание на $1.937\,M_\odot$ (плато Пейджа `6.88%`) и безгоризонтные ПЧД; часы $^{229}\text{Th}$ (`3e5×` по $\zeta_{W,\rm DE}$, нуль для $\theta$-ТМ); BMV Белл $S_{\rm CHSH}=2.016\text{–}2.828$ vs LOCC-контроль и `LNGS` | [PDF](preprints/NVG_Hawking_Remnants_Th229_BMV_Quantum_Gravity_Paper12.pdf) · [TeX](preprints/NVG_Hawking_Remnants_Th229_BMV_Quantum_Gravity_Paper12.tex) · [Графики](preprints/figures_paper12_hawking_th229_bmv) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24680170-blue.svg)](https://doi.org/10.5281/zenodo.24680170) |
| **Paper 13** | *Оптимальные маршруты `Z=120`, обрыв синтеза до `Z=130`, граница $r$-процесса и коры магнетаров* (`Фронтиры 21, 25, 26`) | $^{48}\text{Ca}+{}^{257}\text{Fm}$ `103.4 пб` vs $^{50}\text{Ti}+{}^{249}\text{Cf}$ `3.07 д`, кроссовер $^{249}\text{Cf}$ и дефицит MNT `Pb`; обрыв `138.5 фб -> 30.2 аб -> 0.71 аб` ($Z=124$) и стена $Z_{\rm wall}=116$; QPO магнетаров (`25.0 / 446.2 Гц`), $B_{\rm break}=2.14\times 10^{15}\text{ Гс}$ и `LVK/ET` | [PDF](preprints/NVG_Z120_Optimal_Beyond_Periodic_Table_Magnetar_QPOs_Paper13.pdf) · [TeX](preprints/NVG_Z120_Optimal_Beyond_Periodic_Table_Magnetar_QPOs_Paper13.tex) · [Графики](preprints/figures_paper13_z120_beyond_magnetar) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24680173-blue.svg)](https://doi.org/10.5281/zenodo.24680173) |
| **Paper 14** | *Триггер Риччи и акустический каскутон (`Planck + ACT DR6 + DESI DR2 + Pantheon+`), масштаб $W_0^6/M_{\rm Pl}^2$, тройная проверка $S_8$, $(g-2)_\mu$/нейтрон и бариогенез $O(3)$* (`Фронтиры 27B–27E, 28, 29`) | **Без $z_c$** ($\xi=0.70$, $c_s^2=0.85$): $H_0=71.24\pm 0.68$ (`Plik+DESI`), **`71.99` (`1.01σ`)** и **`ACT DR6=158.56 (-3.30)`** (`5` датасетов); при $V_0=2\pi W_0^6/M_{\rm Pl}^2$ ($\mathbf{\Delta k=0}$): **`H_0=72.15` (`0.86σ`), `Δχ²=ΔBIC=-15.74`**; тройной аудит $S_8$ (`RSD` + `Lensing` + гало `WL=0.785`); нуль $(g-2)_\mu$, НЗ `2.047 M☉` при $n\to\chi+\theta$ и $\eta_B=6.12\times 10^{-10}$ | [PDF](preprints/NVG_Hubble_Tension_ACT_DR6_Ricci_Trigger_S8_Neutron_Baryogenesis_Paper14.pdf) · [TeX](preprints/NVG_Hubble_Tension_ACT_DR6_Ricci_Trigger_S8_Neutron_Baryogenesis_Paper14.tex) · [Графики](preprints/figures_paper14_h0_act_ricci_s8_neutron_baryo) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24715509-blue.svg)](https://doi.org/10.5281/zenodo.24715509) |
| **Paper 15** | *Рост числа ранних галактик `JWST`, зародыши ЧД и томография космического двойного лучепреломления при $c_6 = 2\pi$* (`Фронтиры 30, 33`) | Буст массивных гало $>10^{11}M_\odot$ (`CAMB + Sheth–Tormen`): **`3.52×`** ($z=10$), **`5.47×`** ($z=12$), **`9.10×`** ($z=14$); автоотключение $S_8$-трения ($\Omega_{\rm DE}(10)=0.0017$); СМЧД `GN-z11`/`UHZ1` требуют $f_{\rm Edd}\ge 2.13\text{–}2.42$; поворот `EB` $\beta_{\rm CB}=0.30^\circ$ при $c_{\phi\gamma}=0.146$ и прогноз **`LiteBIRD`/`SO`: $|\beta_{\rm reio}/\beta_{\rm rec}| < 2\%$**; слабая 1-петля $898\times$ ниже vs $O(3)$ NDA | [PDF](preprints/NVG_JWST_HighZ_Galaxies_Cosmic_Birefringence_Paper15.pdf) · [TeX](preprints/NVG_JWST_HighZ_Galaxies_Cosmic_Birefringence_Paper15.tex) · [Графики](preprints/figures_paper15_jwst_birefringence_c6) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24723486-blue.svg)](https://doi.org/10.5281/zenodo.24723486) |
| **Paper 16** | *Самодействие, аннигиляция и ограничения первичного нуклеосинтеза (BBN) для ГэВ-ного отталкивающего тёмного бариона $\chi$* (`Фронтиры 31, 32`) | Точное ур. Шрёдингера (`DOP853`): $\sigma_T/m_\chi = \mathbf{0.0069}\text{–}\mathbf{0.030}\text{ см}^2/\text{г}$ (**`Bullet Cluster` пройдён в `16–72×`**), нуль для `Core–Cusp` (нужен медиатор `1.5–5 МэВ`); `Planck CMB` убивает симметричную $0.94$ ГэВ ТМ в `40×`, а асимметричный $\chi$ безопасен (нуль `GCE`); BBN $Y_p=\mathbf{0.24706}$ (**`+0.52σ`**), $\Delta N_{\rm eff}(\theta)=0.0268$, тест $\text{D}/H=-1.78\sigma$ и нуль $^7\text{Li}$ (`3.09×`) | [PDF](preprints/NVG_Dark_Baryon_SIDM_Annihilation_BBN_Paper16.pdf) · [TeX](preprints/NVG_Dark_Baryon_SIDM_Annihilation_BBN_Paper16.tex) · [Графики](preprints/figures_paper16_dark_baryon_sidm_bbn) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24723487-blue.svg)](https://doi.org/10.5281/zenodo.24723487) |
| **Paper 17** | *Экранирование породой, спутники Млечного Пути и решение через тёмный вектор $W_D$ для ГэВ-ного тёмного бариона* (`Фронтиры 34, 34B`) | Связанный с $W_0$ барион $\chi$ ($\sigma_{\chi N}=\mathbf{9.53\times 10^{-27}\text{ см}^2}$) слепнет под землёй ($N_{\rm rock}=2163$) и ограничен спутниками МП в **$\le 6.30\%$** (конфликт с `17.04%` мезогенезом); **решение:** чистый тёмный вектор $W_D$ ($g_{N W_D}=0$) поднимает НЗ с $0.702$ до **$2.016\,M_\odot$** ($G_D=3000\text{ ГэВ}^{-2}$), открывает `Bullet`-окна `100–200 МэВ` (`17%`, пертурб.) и `300–450 МэВ` (`100%`), проходит **все 5** прямых/астро тестов при $\varepsilon \le \mathbf{2.84\times 10^{-8}}$ и даёт мишень для **`DarkSide-20k`** на $\varepsilon\sim 10^{-9}\text{–}10^{-8}$ | [PDF](preprints/NVG_Dark_Baryon_Overburden_Dark_Vector_Paper17.pdf) · [TeX](preprints/NVG_Dark_Baryon_Overburden_Dark_Vector_Paper17.tex) · [Графики](preprints/figures_paper17_dark_vector_wd) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24726170-blue.svg)](https://doi.org/10.5281/zenodo.24726170) |
| **Paper 18** | *Электромагнитный, ядерный (VMD) и магнитный порталы МэВ-ного тёмного векторного медиатора $W_D$* (`Фронтир 34C`) | $m_{W_D} \ll 2 m_\chi \Rightarrow$ только видимые распады ($e^+e^-, \mu^+\mu^-$), пол `BBN` $\varepsilon_{\min} = \mathbf{5.35\text{–}16.4\times 10^{-11}}$ и смещённая длина $c\tau = \mathbf{0.86\text{–}8.11\text{ км}}$ (`SHiP` / `DarkQuest`); прямое смешивание $W_0$–$W_D$ подавлено как $(q/m_{W_0})^4 = 4.14\times 10^{-13}$, но цепочка VMD ($\kappa_{\rm VMD}=e/g_{NW}=\mathbf{0.0618}$) даёт $\varepsilon_B \sim 10^{-7} \Rightarrow \varepsilon_{\rm eff}=\mathbf{6.18\times 10^{-9}}$ прямо в окно `DarkSide-20k`; нули для `ALPS-II` ($L_{\rm osc}\sim 10^{-23}\text{ м}$), $(g-2)_\mu$, ЯМР, ядер и магнетаров $10^{15}\text{ Гс}$ (`11–18` порядков запаса) | [PDF](preprints/NVG_Dark_Vector_EM_Nuclear_Magnetic_Portals_Paper18.pdf) · [TeX](preprints/NVG_Dark_Vector_EM_Nuclear_Magnetic_Portals_Paper18.tex) · [Графики](preprints/figures_paper18_wd_em_nuclear_magnetic) | [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24729551-blue.svg)](https://doi.org/10.5281/zenodo.24729551) |

---

## 3. Сводная таблица результатов: совпадения, честные границы и полный индекс

**Легенда статусов:** ✅ согласовано с данными/решёткой · 📐 точное математическое тождество · 📏 прогноз для будущих опытов · ⚙️ условный/внутривыборочный расчёт · ⚪ честный нуль · ⚠️ расхождение/проблема · ❌ отозванная гипотеза.

### 3.1 Замороженный результат по всем масштабам (`NVG-Bridge8`, $k_{\rm fin,nuc}=0$)

| Сектор | Что посчитано (простым языком) | Результат NVG (без переподгонки) | Сравнение с данными / эталоном | Статус и источник |
|---|---|---|---|---|
| **Ядра и КХД** | Вакуумный масштаб КХД $W_0$ | $W_0 = 859 \pm 8\text{ МэВ}$ ($\approx 91\%$ массы нуклона) | Вычет $\sigma_{\pi N}, \sigma_{sN}$ из $M_N$ | ⚙️ Заданный входной якорь |
| **Ядра и КХД** | Масса скалярного глюбола ($0^{++}$) | $M_{\rm glueball} = 2 W_0 \approx 1.72\text{ ГэВ}$ | Решёточная КХД: $1.7 \pm 0.1\text{ ГэВ}$ | ✅ [nvg_glueball_mass.py](verification/nvg_glueball_mass.py) |
| **Ядра и КХД** | 6 дважды магических ядер (`O16..Pb208`) | $\text{RMS}\,\Delta(B/A) = 0.236\text{ МэВ}$, $\text{RMS}\,R_{\rm ch} = 1.44\%$ | В 5 RMF лучше RMS, но за счёт $4\text{–}5$ подгонок | 📐 [Мост 4](verification/nvg_unified_dirac_hartree_probe.py) |
| **Ядра и КХД** | Цепочка изотопов олова `Sn100..Sn134` | Коллапс спаривания на $N=50,82$, перегиб `Sn134` `+0.0173 фм` | `77%` от измеренного скачка (`+0.0224 фм`) | ✅ [Мост 9B](verification/nvg_unified_nuclear_benchmarks_bridge.py) |
| **Ядра и КХД** | Кросс-тест `NVG-Bench` (вакуум + НЗ + ядра) | **`NVG-Bridge8`: `10/10`** (единственный победитель) | 5 классических RMF проходят лишь `5–8/10` | ✅ [nvg_bench](nvg_bench/__init__.py) |
| **Ядра и КХД** | Решётка `HotQCD` ($\mu_B=0$) + критическая точка | `9/9` ($130\text{–}400\text{ МэВ}$); CEP `(145, 600) МэВ` | Внутри полосы решёточной КХД (`T_c ~ 156 МэВ`) | ✅ [Фронтир 13](verification/nvg_frontier13_polyakov_lattice_crossover.py) |
| **Ядра и КХД** | Синтез `Z=120` и обрыв таблицы Менделеева | $^{50}\text{Ti}+{}^{249}\text{Cf}$: **`138.5 фб` (`3.07 д/соб.`)**; обрыв до `0.71 аб` на $Z=124$ | Калибровка $P_{\rm CN}$ только на $^{294}\text{Og}$ (`500 фб`) | 📏 [Фронтиры 20, 21, 25](verification/nvg_frontier21_z120_optimal_synthesis_routes.py) |
| **НЗ и космос** | Холодная нейтронная звезда + `I-Love-Q` | $M_{\max} = 2.097\,M_\odot$, $R_{1.4} = 12.96\text{ км}$, $\Lambda_{1.4} = 577.6$ | `PSR J0740`, `NICER`, `GW170817` ($\le 580$), `Yagi–Yunes 0.2%` | ✅ [Мосты 3, 7](verification/nvg_unified_primary_gate_pairing_bridge.py) |
| **НЗ и космос** | Охлаждение `Cas A` и кора глитчей Велы | Спад `3.78%`/10 л., $M_{\rm dUrca}=1.917\,M_\odot$; $I_{\rm crust}/I = 4.93\%$ | `Cas A` (`~2–4%`), условие Велы (`>1.4%`) | ✅ [Фронтиры 11, 12](verification/nvg_frontier11_ns_cooling_cas_a.py) |
| **НЗ и космос** | Сверхновая `SN 1987A` (горячие ПНЗ) | $E_{\rm bind} = 2.07\text{–}2.94\times 10^{53}\text{ эрг}$, $M_{G,\max}=2.302\,M_\odot$ | Нейтринный бюджет `SN 1987A` (`2–4e53 эрг`) | ✅ [Фронтир 17](verification/nvg_frontier17_pns_supernova_neutrino_burst.py) |
| **НЗ и космос** | Слияния ДНЗ (`GW170817` vs `GW190425`) | $M_{\rm thres}=3.190\,M_\odot$; выброс `0.031–0.076 M_sun`, $f_{\rm peak}=2.478\text{ кГц}$ | `GW170817` выживает (`AT2017gfo`), `GW190425` коллапс | ✅ [Фронтир 18](verification/nvg_frontier18_bns_postmerger_gw170817.py) |
| **НЗ и космос** | Звон коры магнетаров (`SGR 1806-20`) и «горы» | $\nu_{0,2}=25.0\text{ Гц}$, $\nu_{1,2}=446.2\text{ Гц}$; $B_{\rm break}=2.14\times 10^{15}\text{ Гс}$ | Полосы `SGR 1806-20` (`18..30` и `625 Гц`), `LVK O3/O4` | ✅ [Фронтир 26](verification/nvg_frontier26_magnetar_qpos_crust_mountains_cw.py) |
| **ЧД и Вселенная** | Слабое поле ОТО (PPN) и скорость ГВ | $\gamma_{\rm PPN} = \beta_{\rm PPN} = 1.0$, $c_T = c$ | `Cassini`, `LLR`, `GW170817` ($|c_T/c-1|<10^{-15}$) | ✅ [nvg_weak_field_ppn.py](verification/nvg_weak_field_ppn.py) |
| **ЧД и Вселенная** | Горизонт Хейворда, замерзание и кривая Пейджа | $M_{\rm crit}=1.937\,M_\odot$, $M_{\rm D}=2.516\,M_\odot$, плато Пейджа `6.88%` | Без взрывного финала; ПЧД $<1.94\,M_\odot$ не излучают | 📐 [Фронтиры 4, 15, 22](verification/nvg_frontier22_hayward_hawking_page_remnants.py) |
| **ЧД и Вселенная** | Стек 240 событий `LIGO O1–O4b` и эргосфера | $M_{\rm crit}(0.9)=6.10\,M_\odot$; $p_{\rm KS}=0.955$; $\tau_{\rm ergo}=10.4\text{ с}\text{–}1.5\times 10^5\text{ с}$ | Нуль эхо на `O1–O4b` при $M_f \ge 7.20\,M_\odot$ | ✅ [Фронтиры 7, 16](verification/nvg_frontier7_echo_comb_1p1d.py) |
| **ЧД и Вселенная** | Снятие `DESI DR2` ($\Sigma m_\nu$) и $S_8$ | Каскутон $(w_0=-0.747, w_a=-0.915)$: **`2.62σ → 0.71σ`** + ПЧД $S_8=0.7850$ | `DESI DR2` + `CMB` + слабое линзирование (`0.00σ`) | ✅ [Фронтир 19](verification/nvg_frontier19_desi_w0wa_s8_cuscuton.py) |
| **Квантовая КГ** | Настольный тест BMV и предел `LNGS` | $S_{\rm CHSH} = 2.016\text{–}2.828 > 2$ (LOCC-контроль $\le 2$); `LNGS` пройден | Ожидание `BMV` (2030-е), Гран-Сассо `LNGS` | 📐 [Фронтир 24](verification/nvg_frontier24_bmv_entanglement_penrose_diosi.py) |

### 3.2 Честные границы: нулевые результаты, открытые напряжения и отозванные гипотезы

| Категория | Наблюдаемая / Тема | Что честно показал расчёт | Статус и ссылка |
|---|---|---|---|
| **Честный нуль** | Второй КХД-всплеск нейтрино от сверхновой | Максимальная температура ядра $T_{\max} = 132.6\text{ МэВ} < T_{\rm CEP} = 145\text{ МэВ}$ — второго всплеска **нет** | ⚪ [Фронтир 17](verification/nvg_frontier17_pns_supernova_neutrino_burst.py) |
| **Честный нуль** | Часы $^{229}\text{Th}$ на нашу $\theta$-ТМ (`53 мкэВ`) | Квадратичный сдвиг $3.74\times 10^{-36}$ на `14.4` порядка ниже порога `1e-21` — побеждают галоскопы `12.802 ГГц` | ⚪ [Фронтир 23](verification/nvg_frontier23_th229_nuclear_clock_vacuum_drift.py) |
| **Честный нуль** | Природный $r$-процесс синтеза $Z=120$ в ДНЗ | Нейтронное деление ($B_f < S_n$) открывается на **$Z_{\rm wall} = 116$** — природа не дотягивает до $Z=120$ | ⚪ [Фронтир 25](verification/nvg_frontier25_beyond_z120_end_periodic_table_rprocess.py) |
| **Честный нуль** | Канонический дрейф вакуума и белые карлики | Дрейф часов $\sim 2.7\times 10^{-52}\text{ год}^{-1}$, сдвиг возраста БК $-1.8\times 10^{-6}$ (ниже порога наблюдений) | ⚪ [Фронтир 23](verification/nvg_frontier23_th229_nuclear_clock_vacuum_drift.py) |
| **Условно / Runtime** | Канонический runtime-контур НЗ и legacy `I-Love-Q` | Условный (внутривыборочный) контур: $M_{\max}=2.048\,M_\odot$, $R_{1.4}=12.550\text{ км}$, $\Lambda_{1.4}=519.4$, $\chi_\nu^2=0.684$; старый [nvg_iloveq_plot.py](verification/nvg_iloveq_plot.py) работает **только как преобразование** | ⚙️ [run_nvg_suite.py](verification/run_nvg_suite.py) · [nvg_joint_ns_inference.py](verification/nvg_joint_ns_inference.py) |
| **Напряжение** | `PREX-2 / CREX`, контур $S_8$ и $H_0$ Генезиса | Полоса кож `0.17–0.20 фм` ($\chi^2 = 4.8\text{–}5.3$); без ПЧД-трения канонический runtime даёт $S_8 \approx 0.851$; lite-проверка CMB низких $\ell$ — **не likelihood Planck** | ⚠️ [Мост 9B](verification/nvg_unified_nuclear_benchmarks_bridge.py) · [nvg_s8_tension_check.py](verification/nvg_s8_tension_check.py) · [nvg_cmb_lowl_refit.py](verification/nvg_cmb_lowl_refit.py) |
| **Условно / Пробел** | Событие `LZ 248 кэВ` и скан тёмного фотона SN1987A | Моды $0.78 / 1.25\text{ ГэВ}$ не объясняют `248 кэВ` (нужно $\ge 70.7\text{ ГэВ}$); скан SN1987A условный (без доказательств, нет транспортного решателя) | ⚙️ [LZ аудит](docs/reports/NVG_LZ_248KEV_AUDIT_RU.md) |
| **Отозвано** | Претензии старой линейки на `PTA / NANOGrav` и `JWST` | Фон ГВ отскока сидит в мкГц (не в наноГц); **Объектное заявление JWST отозвано** (**нет машиночитаемого** каталога и отбора) | ❌ [P1-S3](verification/P1-S3-pbh-nanograv-audit.json) · [nvg_prospective_falsification_reach.py](verification/nvg_prospective_falsification_reach.py) |
| **Отозвано** | Старое плавление $(w_0,w_a)$, баротропные $g$-моды, `FRB / ДНК` | Вынутые утверждения сняты; квантовые основания (Маделунг/Белл) — это представление КМ, а не её вывод | ❌ [nvg_cooling_gmode_dependency_audit.py](verification/nvg_cooling_gmode_dependency_audit.py) · [nvg_bell_from_action.py](verification/nvg_bell_from_action.py) |

### 3.3 Полный индекс 12 мостов и 26 фронтиров (Циклы 1–10)

<details>
<summary>Развернуть детальный реестр всех мостов (Bridges 1–11) и фронтиров (Frontiers 1–26)</summary>

Подробные сквозные отчёты: [Цикл 1 (мосты 1–4)](docs/unified/NVG_UNIFIED_SYSTEM_BRIDGE_2026_11_26_RU.md), [Цикл 2 (мосты 5–7)](docs/unified/NVG_UNIFIED_SYSTEM_CYCLE2_2026_11_26_RU.md), [Цикл 3 (Мост 8)](docs/unified/NVG_UNIFIED_SYSTEM_CYCLE3_2026_11_26_RU.md), [Цикл 4 (Мосты 9A–9B)](docs/unified/NVG_UNIFIED_SYSTEM_CYCLE4_2026_11_26_RU.md), [Цикл 5 / Статья 2 (Мост 10)](docs/unified/NVG_PAPER2_TRACE_ANOMALY_DILATON_2026_11_28_RU.md), [Цикл 6 / Статья 3 (Мост 11)](docs/unified/NVG_PAPER3_HIC_BNS_THERMAL_2026_11_28_RU.md), [Цикл 7 / Статьи 4–6 (`Фронтиры 1–6`)](docs/unified/NVG_SIX_FRONTIERS_CALCULATIONS_2026_11_28_RU.md), [Цикл 8 / Статьи 7–9 (`Фронтиры 7–14`)](docs/unified/NVG_CYCLE8_EIGHT_FRONTIERS_2026_11_28_RU.md), [Цикл 9 / Статьи 10–11 (`Фронтиры 15–20`)](docs/unified/NVG_CYCLE9_SIX_FRONTIERS_2026_11_30_RU.md), [Фронтир 21 (`Z=120`)](docs/unified/NVG_FRONTIER21_Z120_OPTIMAL_ROUTES_2026_11_30_RU.md), [Цикл 10 / Статьи 12–13 (`Фронтиры 22–26`)](docs/unified/NVG_CYCLE10_FIVE_FRONTIERS_2026_11_30_RU.md).

| Мост / Цикл | Сектор | Ключевой результат | Скрипт / Тест |
|---|---|---|---|
| **Мосты 1–3** | Плавление вектора, bounded EOS и 8 выживших `Bridge 8` | $b_6 > 0$, $\zeta_{\rm RMF}=0.0165$, $M_{\max}=2.097\,M_\odot$, $\Lambda_{1.4}=577.6$, $c_s^2 \le 0.437$ | [nvg_unified_primary_gate_pairing_bridge.py](verification/nvg_unified_primary_gate_pairing_bridge.py) |
| **Мосты 4–5, 9B** | Магические ядра, `Sn100..Sn134` и сравнение с 5 RMF | `O16..Pb208` при $k_{\rm fin,nuc}=0$; коллапс БКШ $N=50,82$; единственный `PASS Vac+NS` | [nvg_unified_dirac_hartree_probe.py](verification/nvg_unified_dirac_hartree_probe.py) · [nvg_unified_nuclear_benchmarks_bridge.py](verification/nvg_unified_nuclear_benchmarks_bridge.py) |
| **Мосты 6–8, 9A** | Тепловой Schur–Ward, Хартл, ядро ЧД и кора НЗ | Тождества Уорда $4.4\times 10^{-15}$; `I-Love-Q` `0.07%–0.21%`; $n_t^{\rm dyn}=0.0785$, моды Коулинга | [nvg_unified_thermal_response_bridge.py](verification/nvg_unified_thermal_response_bridge.py) · [nvg_unified_ns_microphysics_bridge.py](verification/nvg_unified_ns_microphysics_bridge.py) |
| **Мосты 10–11** | Аномалия следа, дилатон Я–М, `RHIC BES`, `HotQCD`, ДНЗ | $\Delta=+0.0108$, $d_c=0.1138 < 0.20$; $\kappa\sigma^2 \to 0.087$; $M_{\max}(40\,\text{МэВ})=2.155\,M_\odot$ | [nvg_unified_trace_anomaly_dilaton_bridge.py](verification/nvg_unified_trace_anomaly_dilaton_bridge.py) · [nvg_unified_hic_bns_thermal_bridge.py](verification/nvg_unified_hic_bns_thermal_bridge.py) |
| **Фронтиры 1–6** | Отскок, $Z=120$, ОТО $f$-моды, Хейворд QNM, `HADES`, `NVG-Bench` | Обход No-Go; $Z=120$ лидирует; ОТО $f$-моды `1.6–2.0 кГц`; $\ell_{\rm NVG}=2.202$ км; `NVG-Bench 10/10` | [test_nvg_six_frontiers.py](verification/test_nvg_six_frontiers.py) |
| **Фронтиры 7–14** | `O1–O4b` эхо, `448 мкГц`, `SU(3)`, деление `Z=120`, `Cas A`, `CEP`, $\nu$–$\theta$ | Стек `240` ($p_{\rm KS}=0.955$); гребень `447.7 мкГц`; $^{304}120$ $+40.3$ порядка; $\Sigma m_\nu=58.68$ мэВ | [test_nvg_cycle8_frontiers.py](verification/test_nvg_cycle8_frontiers.py) |
| **Фронтиры 15–20** | Израэль/Большое-$D$, эргосфера, ПНЗ `SN 1987A`, `ET/CE`, `DESI`, сечения `Z=120` | $M_{\rm baby}=0.7455\,M_\odot$; `GW170817` vs `GW190425`; `DESI` `2.62σ -> 0.71σ`; `138.5 фб` для `Z=120` | [test_nvg_cycle9_frontiers.py](verification/test_nvg_cycle9_frontiers.py) |
| **Фронтиры 21–26** | Маршруты `Z=120`, плато Пейджа, $^{229}\text{Th}$, `BMV/LNGS`, `Z=122–130`, QPO магнетаров | `3.07 д/соб.` (`50Ti+249Cf`); плато Пейджа `6.88%`; $S_{\rm CHSH}\to 2.828$; $Z_{\rm wall}=116$; QPO `25 / 446 Гц` | [test_nvg_frontier21_z120_optimal_routes.py](verification/test_nvg_frontier21_z120_optimal_routes.py) · [test_nvg_cycle10_frontiers.py](verification/test_nvg_cycle10_frontiers.py) |

</details>

---

## 4. Главные проверяемые предсказания (как доказать или опровергнуть NVG)

Все пункты ниже — **чёткие количественные прогнозы** (текущего эмпирического подтверждения нет):

| # | Эксперимент / Обсерватория | Точный прогноз NVG | Что опровергнет модель (фальсификация) | Скрипт |
|---|---|---|---|---|
| 1 | **Дубна / LBNL (элемент $Z=120$)** | $^{50}\text{Ti}+{}^{249}\text{Cf}\to{}^{299}120^*+4n$: **`138.5 фб`** (`3.07 дня/соб.` при `6 pμA`), обрыв на $Z=122$ (`<= 30 аб`) | Устойчивое отсутствие событий $Z=120$ ниже `~20 фб` при расчётной экспозиции | [nvg_frontier20](verification/nvg_frontier20_z120_synthesis_cross_sections.py) · [nvg_frontier21](verification/nvg_frontier21_z120_optimal_synthesis_routes.py) · [nvg_frontier25](verification/nvg_frontier25_beyond_z120_end_periodic_table_rprocess.py) |
| 2 | **Einstein Telescope / CE (слияния ДНЗ)** | Пост-слиятельный пик **`f_peak = 2.478 кГц`** (`ET` 27.8 Мпк / `CE` 32.2 Мпк), выброс `0.031–0.076 M_sun` | Прямое измерение $f_{\rm peak}$ заметно за пределами полосы $2.3\text{–}2.7\text{ кГц}$ | [nvg_frontier18](verification/nvg_frontier18_bns_postmerger_gw170817.py) |
| 3 | **Галоскопы ТМ (`ORGAN` / диэл. стек)** | Узкая аксионная линия **$m_\theta = 52.95\text{ мкэВ}$**, **$f_\theta = 12.802\text{ ГГц}$** ($f_{\rm DM}=0.24$, KSVZ/DFSZ) | Целевое сканирование полосы $12.8\text{ ГГц}$, исключающее KSVZ-ориентир | [nvg_frontier14](verification/nvg_frontier14_neutrino_axion_light_sector.py) · [nvg_theta_haloscope_design.py](verification/nvg_theta_haloscope_design.py) |
| 4 | **`CMB-S4` · `Project 8` · $0\nu\beta\beta$** | Треугольник масс: **$\Sigma m_\nu = 58.68\text{ мэВ}$**, $m_\beta = 8.82\text{ мэВ}$, $m_{\beta\beta} = 1.44\text{–}3.66\text{ мэВ}$ | Надёжное измерение $\Sigma m_\nu < 45\text{ мэВ}$ (уже с $w_0 w_a$) или инверсная иерархия | [nvg_frontier14](verification/nvg_frontier14_neutrino_axion_light_sector.py) · [nvg_frontier19](verification/nvg_frontier19_desi_w0wa_s8_cuscuton.py) |
| 5 | **`μAres` / `LISA` и `LiteBIRD`** | Космологическая ГВ-гребёнка отскока **`447.7 мкГц`**; первичный тензорный сигнал **`r(l < 10) < 0.001`** | Детекция $r > 0.001$ в `LiteBIRD` или запрет гребёнки $\beta/H$ | [nvg_frontier8](verification/nvg_frontier8_cosmological_gw_comb_muares.py) · [nvg_litebird_prediction.py](verification/nvg_litebird_prediction.py) |
| 6 | **Настольная КГ (`BMV`, 2030-е)** | Запутанность микроалмазов **$S_{\rm CHSH} = 2.016\text{–}2.828 > 2$**, ноль $U(1)_B$-поправок, нуль нагрева в `LNGS` | Отсутствие гравитационной запутанности ($S_{\rm CHSH} \le 2$) при идеальной изоляции | [nvg_frontier24](verification/nvg_frontier24_bmv_entanglement_penrose_diosi.py) |
| 7 | **Ядерные часы $^{229}\text{Th}$ ($10^{-19}\text{ год}^{-1}$)** | Нуль для канонической NVG (`2.7e-52`), но охват смешивания с ТЭ до **$|\zeta_{W,\rm DE}| \ge 6.4\times 10^{-14}$** (`3e5×`) | Сигнал дрейфа при доказанном нуле смешивания или нарушение калибровки | [nvg_frontier23](verification/nvg_frontier23_th229_nuclear_clock_vacuum_drift.py) |
| 8 | **Магнетары и непрерывные ГВ (`ET`)** | Корковые QPO **`25.0 Гц` / `446.2 Гц`** (`17.7–30.0 Гц`), $B_{\rm break}=2.14\times 10^{15}\text{ Гс}$; `Crab/Vela` $h_0 \le 2.2\times 10^{-26}$ | Полный отрыв спектра QPO от полосы коры или CW выше предела `UCB` | [nvg_frontier26](verification/nvg_frontier26_magnetar_qpos_crust_mountains_cw.py) |
| 9 | **`HADES` / `CBM` / `NICA` и `RHIC BES-II`** | Полюс $\rho$-мезона $\ge 755\text{ МэВ}$ (Арх. A, `81.5×` Б–Р); падение $S_{\rm CHSH} \to 0$ выше $T_c=157\text{ МэВ}$ | Полюс $< 715\text{ МэВ}$ (без сдвига) или $S > 2$ выше деконфайнмента | [HADES_PREREGISTRATION.md](verification/HADES_PREREGISTRATION.md) · [nvg_rhic_bell_test.py](verification/nvg_rhic_bell_test.py) |
| 10 | **`LISA EMRI`, `O4+` стек и `SKA`** | `0` циклов приливного нагрева (vs ~32 Керра); окно эргосферы $2.6\text{–}6.1\,M_\odot$; `I-Love-Q` `PSR J0737-3039A` | Обнаружение поглощения ~32 циклов у безгоризонтного кандидата в щели масс | [nvg_frontier4](verification/nvg_frontier4_hayward_qnm_shadow_lisa.py) · [nvg_frontier16](verification/nvg_frontier16_kerr_hayward_ergoregion_stability.py) |

---

## 5. Архитектура модели и профильные аудиты

Теоретический каркас строится вокруг единого калибровочного масштаба $W_0 = 859 \pm 8$ МэВ и делится на три сектора, разделённых по степени математической замкнутости:

1. **Плотная ядерная материя (VMF) и конечные ядра:** однокомпонентное `source_complete` действие строго не даёт насыщения и самосвязанных капель Томаса–Ферми ([аудит Q4](docs/reports/NVG_SOURCE_COMPLETE_Q4_DROPLET_AUDIT_RU.md), [NN-аудит](docs/reports/NVG_SOURCE_COMPLETE_NN_STATIC_AUDIT_RU.md), [S-wave порог](docs/reports/NVG_SOURCE_COMPLETE_FORMAL_SWAVE_THRESHOLD_AUDIT_RU.md)). Добавление скалярного потенциала с шестой степенью ($b_6 > 0$) и квартичного векторного плавления (**Мосты 1–5**) устраняет этот разрыв и воспроизводит 6 магических ядер + `Sn100..Sn134` при $k_{\rm fin,nuc}=0$.
2. **Универсальность плотностного предела и конечные температуры:** для потенциалов $U \sim a W^p$ доказан предел $\lim (P/\varepsilon) = \lim (dP/d\varepsilon) = \max(1/3, (p-2)/(p+2))$ ([отчёт](docs/reports/NVG_DENSITY_UNIVERSALITY_RU.md)); при $T > 0$ построены 160+32 строк комплексного отклика и 32 строки composition-Гессиана, удовлетворяющих тождеству Уорда на уровне $10^{-15}$ ([тепловой отклик](docs/reports/NVG_THERMAL_MASTER_RESPONSE_RU.md), [Hessian](docs/reports/NVG_THERMAL_COMPOSITION_HESSIAN_RU.md), [статический предел](docs/reports/NVG_THERMO_STATIC_ZERO_MODE_RU.md)).
3. **Космология, регулярное ядро и прикладная ветка:** проанализированы условный type-II вихревой сектор ($\beta = 2.53 > 1$, [отчёт](docs/reports/NVG_SOURCE_COMPLETE_CONDITIONAL_VORTEX_SECTOR_AUDIT_RU.md)), кинематическое замыкание минимального вакуума ([отчёт](docs/reports/NVG_SOURCE_COMPLETE_MINIMAL_VACUUM_CLOSURE_AUDIT_RU.md)) и **прикладной аудит генерации энергии** ([nvg_generator_practical_audit.py](verification/nvg_generator_practical_audit.py), [отчёт](verification/NVG_GENERATOR_PRACTICAL_AUDIT_RU.md)), который отбрасывает неподтверждённые вакуумные/over-unity схемы и оставляет расчётную инженерную модель термоэлектрического генератора (Seebeck) на отходящем тепле.

---

## 6. Быстрый старт и воспроизводимость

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
4. **Полный семантический `pytest`:** выполняет `python -m pytest -q verification` по всем тестовым наборам.

*(Отдельная команда [`verification/run_all_checks.py`](verification/run_all_checks.py) является лишь process-smoke проверкой запускаемости скриптов и не считается научным свидетельством.)*

<details>
<summary>Точечные команды для Циклов 7–10 (Фронтиры 1–26) и генерации графиков Статей 4–13</summary>

```bash
# Циклы 7–10: регрессионные тесты по всем 26 фронтирам + 10-тестовый NVG-Bench
python3 -B -m pytest -q verification/test_nvg_six_frontiers.py verification/test_nvg_cycle8_frontiers.py verification/test_nvg_cycle9_frontiers.py verification/test_nvg_frontier21_z120_optimal_routes.py verification/test_nvg_cycle10_frontiers.py
python3 -B -m nvg_bench --models NVG-Bridge8 FSUGold IU-FSU FSUGarnet NL3 FSUGold2

# Перегенерация векторных графиков (PDF + 300 DPI PNG) для Статей 4–13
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

## 7. Структура репозитория

```text
NVG-Research/
├── README.md                              # Английская документация (зеркало)
├── README_RU.md                           # Русская документация (этот файл)
├── nvg_bench/                             # Открытый 10-тестовый пакет-бенчмарк (python -m nvg_bench)
├── docs/
│   ├── unified/                           # Отчёты сквозных циклов (Циклы 1–10: Мосты 1–11 и Фронтиры 1–26)
│   └── reports/                           # Профильные аудиты, PUBLICATION_STATUS.md, NVG_FINAL_REPORT.md
├── verification/                          # Код физики, Мосты 1–11, Фронтиры 1–26, генераторы графиков, тесты
│   ├── run_verification.py                # Главная научная точка входа CI
│   ├── run_nvg_suite.py                   # Канонический runtime-отчёт (TOV + Hinderer)
│   ├── nvg_predictive_research_ledger.py  # Сводный fail-closed реестр P4-S1
│   ├── registry.json                      # Индекс ролей скриптов, тестов и артефактов
│   ├── artifact_manifest.json             # SHA-256 контрольные суммы сгенерированных артефактов
│   ├── data/                              # Входные каталоги и provenance.json
│   └── nvg_*.py / test_*.py               # Физические модули, мосты, фронтиры и pytest-наборы
├── preprints/                             # Статьи 1–13 (REVTeX 4.2 TeX/PDF + 52 векторных/PNG графиков)
├── article/                               # Опубликованные статьи и материалы
├── visualization/                         # Интерактивные 3D HTML-визуализации
├── requirements.txt                       # Зависимости Python
└── constraints-python312.txt              # Зафиксированные версии (NumPy 1.26.4, SciPy 1.13.1 и др.)
```

---

## 8. Исторические препринты (Zenodo)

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
