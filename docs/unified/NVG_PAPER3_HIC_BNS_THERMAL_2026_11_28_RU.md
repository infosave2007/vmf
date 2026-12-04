# Cycle 6 / Paper 3: От столкновений тяжёлых ионов до слияний нейтронных звёзд (`Bridge 11`, 2026-11-28)

> **Статус контракта верификации (SPEC-v2):** `PASS_HIC_CUMULANTS_LATTICE_HRG_AND_BNS_MERGER_ZERO_EVIDENCE` (`evidence_weight = 0.0`, `observed_likelihood = None`, `k_fin_nuc = 0`, 100% замороженные параметры победителя `NVG-Bridge8`) · **Zenodo DOI:** [`10.5281/zenodo.24630004`](https://doi.org/10.5281/zenodo.24630004).

## 1. Кумулянты флуктуаций барионного заряда на линии вымораживания RHIC BES-I/BES-II

На кривой химического вымораживания Клейманса ($\sqrt{s_{NN}} = 200 \to 3.0\text{ ГэВ}$) замороженный лагранжиан `NVG-Bridge8` без единой подгонки предсказывает:
- Термодинамическая согласованность $\chi_2^B(\partial n_B/\partial \mu_B)$ против $\chi_2^B(\partial^2 P/\partial\mu_B^2)$: максимальное расхождение $\le 3.44 \times 10^{-5}$.
- **Подавление эксцесса $\kappa\sigma^2 = \chi_4^B/\chi_2^B$ векторным отталкиванием:** от $+0.904$ ($200\text{ ГэВ}$) до $+0.661$ ($19.6\text{ ГэВ}$), $+0.277$ ($7.7\text{ ГэВ}$) и $+0.087$ ($3.0\text{ ГэВ}$) — существенно ниже идеального ферми-газа Паули ($+0.994 \to +0.885$, где $A_0 = \Phi_s = 0$).
- **Немонотонный перегиб асимметрии $S\sigma = \chi_3^B/\chi_2^B$:** максимум $+0.786$ при $\sqrt{s_{NN}} = 11.5\text{ ГэВ}$ на уровне с экспериментальным перегибом STAR BES-I/II ($+0.818 \pm 0.046$).

## 2. Решёточная КХД при $\mu_B = 0$ (HotQCD) и трикритическая граница резонансов

Добавление 19 лёгких мезонных мультиплетов PDG и вакуумных барионов октета/декуплета $SU(3)$ оставляет все расчёты при $T=0$ (Мосты 1–10) строго инвариантными и даёт при $\mu_B = 0$:
- При $T = 130\text{ МэВ}$: $P/T^4 = 0.422$ (HotQCD: $0.43 \pm 0.06$, откл. $1.8\%$) и $I/T^4 = 0.889$ ($0.90 \pm 0.12$, откл. $1.3\%$).
- При $T = 140\text{ МэВ}$: $P/T^4 = 0.498$ ($0.52 \pm 0.06$, $4.3\%$) и $I/T^4 = 1.156$ ($1.24 \pm 0.13$, $6.7\%$).
- Выше $145\text{ МэВ}$ решёточный $I/T^4$ уходит вверх ($2.09 \to 3.35$) за счёт деконфайнмента партонов. Скан киральной связи барионных резонансов $x_s$ фиксирует **трикритический порог** $x_s^{\rm crit} \approx 0.68$: до $x_s = 0.65$ переход гладкий ($T_{\rm ch}: 200.7 \to 174.8\text{ МэВ}$), а при $x_s \ge 0.70$ срывается в нефизический скачок 1-го рода ($N_{\rm roots} = 3$).

## 3. Горячее уравнение состояния слияний НЗ (BNS Post-Merger)

- **Тепловой показатель адиабаты $\Gamma_{\rm th} = 1 + P_{\rm th}/\varepsilon_{\rm th}$:** за счёт кирального восстановления ($\partial\ln M_{\rm eff}/\partial\ln n_B \approx -0.88$) достигает пика $2.086$ ($T \to 0$) при $1.5\,n_0$ и плавно снижается до $1.422$ к $6\,n_0$. На $T = 10\text{ МэВ}$ ($1\text{–}5\,n_0$) совпадает с точной релятивистской ферми-жидкостной формулой Константину–Пракаша–Латтимера (`CPL`, *PRC* 92, 025801, 2015) с максимальной погрешностью **$0.36\%$**.
- **Выживание глюонной щели при $T = 60\text{ МэВ}$:** на $6\,n_0$ и $T = 60\text{ МэВ}$ выполняется $W/W_0 = 1.00149$ (SNM) и $1.00151$ (PNM) — векторное запирание Штюкельберга сохраняется даже в раскалённом ядре после слияния НЗ.
- **Горячие TOV-звёзды ($npe\mu+\gamma$ на коре `SLy4`):** все три последовательности монотонны и причинны ($\max c_s^2 \le 0.437$): $M_{\max}(0) = 2.096\,M_\odot$ ($\Delta = +0.0105$), $M_{\max}(20\text{ МэВ}) = 2.110\,M_\odot$ ($\Delta = +0.0133$), $M_{\max}(40\text{ МэВ}) = 2.155\,M_\odot$ ($\Delta = +0.0224$).

## 4. Артефакты и воспроизводимость

- Скрипт расчёта: [nvg_unified_hic_bns_thermal_bridge.py](file:///Users/oleg/Documents/NVG-Research/verification/nvg_unified_hic_bns_thermal_bridge.py)
- Автотесты: [test_nvg_unified_hic_bns_thermal_bridge.py](file:///Users/oleg/Documents/NVG-Research/verification/test_nvg_unified_hic_bns_thermal_bridge.py)
- JSON-артефакт: [nvg_unified_hic_bns_thermal_results.json](file:///Users/oleg/Documents/NVG-Research/verification/nvg_unified_hic_bns_thermal_results.json)
- Генератор графиков: [nvg_paper3_hic_bns_figures.py](file:///Users/oleg/Documents/NVG-Research/verification/nvg_paper3_hic_bns_figures.py)
- Рукопись Paper 3: [NVG_HIC_Cumulants_Lattice_BNS_Merger_Paper3.tex](file:///Users/oleg/Documents/NVG-Research/preprints/NVG_HIC_Cumulants_Lattice_BNS_Merger_Paper3.tex) / [PDF](file:///Users/oleg/Documents/NVG-Research/preprints/NVG_HIC_Cumulants_Lattice_BNS_Merger_Paper3.pdf)
