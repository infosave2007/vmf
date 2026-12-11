# T1_rho_c: вердикт PARTIAL (проверка: CONFIRMED_WITH_CAVEAT)

## Итог исполнителя

Вердикт по правилу, записанному заранее: UNIQUE_VALUE_NO_CORE. Действие задаёт одно число, но ядро с такой плотностью оно не держит.

1) Действие даёт ровно одну ненулевую плотность де Ситтера: ρ_c = U_W(0) = λW0⁴/4 = 1.4292e11 МэВ⁴ (1.860e4 МэВ/фм³). Это T00 точного решения W=0, A=0, n_B=0, полученный метрической вариацией в sympy. Стационарных точек U всего две, W=0 и W=W0, и только у первой p=-ρ при ρ≠0. Критерии C1 и C2 пройдены.

2) W0⁴ из действия не следует. W0⁴ = (4/λ)·U_W(0) = 3.81·U_W(0); числа совпали бы только при λ=4. Множителю κ_g = 4/λ = 80/21 не соответствует ни один член действия. В статье VACUUM_W_FIELD_DERIVATION прямо написано ρ_c,cosmology ≡ M_Ω⁴ = 4V0/λ, то есть это определение, а не вывод. Значит, конвенция W0⁴ — ошибка.

3) Альтернативы не проходят C6:
- U_MS(0) = λW0⁴/8 требует другого потенциала, и W=0 там всё равно максимум.
- Каскутона в действии нет, а covariant_bounce_completion_audit.py сам называет его ρ_c новым входом.
- ρ_c,density = 0.375 МэВ/фм³ взята из ветки, которую отвергает контракт.

4) Самого ядра действие не держит.
- C3 провален: тахион 880.21 МэВ, время жизни τ = 7.48e-25 с против ℓ/c = 7.34e-6 с, отношение 1.0e-19. Трение де Ситтера не помогает: ħH = 9e-17 МэВ.
- C4 провален: при n0 энергия вектора сравнивается с U_W(0) уже при W = 0.030·W0, а при W→0 растёт как W⁻².
- C5 провален: у статического скаляра ρ+p_t ≡ 0, а метрике Хейворда нужно ρ+p_t > 0.

Поэтому ℓ, M_crit и a_max(M) условны: гладкий профиль Хейворда из действия не выводится. Ядро W=0 — это пузырь де Ситтера с резким краем, и его порог горизонта M_baby = 0.7455 M☉, а не 1.9369 M☉.

5) Следствия при U_W(0): ℓ = 2.2017 км, M_crit = 1.9369 M☉, M_baby = 0.7455 M☉, T_max = 289.6 МэВ (g* = 61.75) или 309.2 МэВ (g* = 47.5), a_max = 0.876 / 0.973 / 0.990 при 5.4 / 12.4 / 21.2 M☉. Код сначала воспроизвёл числа обзора и проверку прошёл. Для пересчёта чисел из файлов с W0⁴ нужны такие множители: ρ ×0.2625; ℓ, M_crit и M_baby ×1.952; T_max ×0.716.

6) Спины, выведенные в метрике Керра:
- Cyg X-1 требует ρ_c ≥ 6.57·U_W(0) = 1.72·W0⁴.
- GRS 1915+105 требует ρ_c ≥ 1.38·U_W(0).
При правильной плотности U_W(0) обе дыры оказываются без горизонта, то есть напряжение с данными сильнее, чем при W0⁴. Возврат к W0⁴ ради спинов был бы подгонкой.

Общий вердикт PARTIAL: значение ρ_c выведено, существование ядра опровергнуто.

Отчёт (содержимое REPORT_RU.md; инструмент записи запретил создавать файл отчёта, поэтому текст приведён здесь):
| Критерий | Итог |
|---|---|
| C1 происхождение | только U_W(0) |
| C2 единственность | 1 состояние |
| C3 время жизни | провал, 1e-19 |
| C4 барионы | провал, W⁻² |
| C5 Хейворд | провал, ρ+p_t ≡ 0 |
| C6 альтернативы | провал |

## Ключевые числа

U_W(0) = λW0⁴/4 = 1.4292e11 МэВ⁴ = 1.8601e4 МэВ/фм³ = 3.316e16 г/см³; U_W(0)^(1/4) = 614.9 МэВ
W0⁴ = 5.4447e11 МэВ⁴ = 7.086e4 МэВ/фм³ = 1.263e17 г/см³; W0⁴/U_W(0) = 4/λ = 3.8095
U_MS(0) = λW0⁴/8 = 7.146e10 МэВ⁴

Ядро W=0:
- U''(0) = −λW0²; масса тахиона 880.21 МэВ; τ = 7.48e-25 с
- ℓ/c = 7.344e-6 с; τ/(ℓ/c) = 1.02e-19
- энергия вектора при n0 равна U_W(0) при W/W0 = 0.0297

Следствия:
| ρ_c | ℓ, км | M_crit, M☉ | M_baby, M☉ | T_max, МэВ (g* 61.75 / 47.5) |
|---|---:|---:|---:|---:|
| U_W(0) | 2.2017 | 1.9369 | 0.7455 | 289.6 / 309.2 |
| W0⁴ | 1.1280 | 0.9924 | 0.3820 | 404.6 / 432.0 |
| U_MS(0) | 3.1136 | 2.7392 | 1.0543 | 243.5 / 260.0 |

a_max(M) при U_W(0):
| M, M☉ | 2.6 | 3 | 5.4 | 8 | 12.4 | 21.2 | 30 | 62 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a_max | 0.558 | 0.659 | 0.876 | 0.939 | 0.973 | 0.990 | 0.995 | 0.9988 |

a_max(M) при W0⁴: 0.862 (2.6), 0.963 (5.4), 0.9925 (12.4), 0.9974 (21.2).

Спины (выведены в метрике Керра):
- Cyg X-1 (21.2 M☉, a > 0.9985): ℓ_max = 0.859 км, ρ_c ≥ 6.57 U_W(0) = 1.72 W0⁴; минимальная масса при U_W(0) 54.3 M☉
- GRS 1915+105 (12.4 M☉, a > 0.98): ρ_c ≥ 1.38 U_W(0); при W0⁴ проходит

Множители для пересчёта из W0⁴: ρ ×0.2625; ℓ, M ×1.952; T ×0.716

Скан репозитория: 232 файла. В verification/: 33 только с W0⁴, 40 только с U_W(0), 11 считают обе через κ_g.

## Открытые вопросы

1) Ни один механизм в связанном действии не удерживает W=0 дольше чем 1e-19·ℓ/c. Пока такого механизма нет, ρ_c = U_W(0) — число без физического объекта. Нужен либо выведенный механизм удержания, либо нужно снять ρ_c как плотность ядра.

2) Нет анизотропного источника Хейворда (нужно ρ+p_r = 0 и ρ+p_t > 0). Поэтому гладкий профиль и a_max(M) из Керра–Хейворда не выводятся. Действию соответствует пузырь с резким краем, порог 0.7455 M☉.

3) В отскоке каскутона ρ_c — свободный вход. Равенство ρ_c отскока и U_W(0), на котором держатся T_max и вывод «дыры не проходят отскок», не доказано.

4) Напряжение со спинами нужно проверить на спинах, пересчитанных в метрике Керра–Хейворда. Пока при U_W(0) Cyg X-1 и GRS 1915+105 выходят без горизонта, а при W0⁴ без горизонта только Cyg X-1. Смена конвенции ради данных была бы подгонкой.

5) Правки в verification/ (свести файлы B и K к U_W(0) с пометкой «условно») по брифу может делать только T5. Тексты статей с 7.09e4 / 1.128 км / 0.99 M☉ / 432 МэВ надо исправить.

6) Скан шёл по шаблонам, так что файлы без ключевых слов про ядро могли выпасть (nvg_entropy_analytic добавлен вручную).

7) В расчёт сознательно не вошли однопетлевая поправка к U(0) и внешнее значение аномалии следа: |ε_vac|^(1/4) ≈ 241 МэВ против U_W(0)^(1/4) = 614.9 МэВ.

8) Файл REPORT_RU.md, которого требует бриф, создать не удалось: инструмент записи запрещает файлы отчётов. Его содержание есть в этом ответе, и при необходимости файл может записать вызывающий агент.

## Независимая проверка

Pre-registration is real. declared.json went into commit 15e2fc8 at 12:20:30, alone. The code and results came later: t1_rho_c_compute.py at 12:21:14, t1_results.json at 12:21:17, and both were committed in 6e5978f. declared.json was not changed after that commit, and there is no declared_v2.

I recomputed everything with my own script, research_notes/session_2026_12_no_fit_closure/T1_rho_c/verify/v_t1.py (output in v_t1_results.json), using a different route. It works in Planck-mass natural units (M_pl = 1.22089e22 MeV, no SI density conversion), finds the extremal Kerr-Hayward point with mpmath findroot on dDelta/dr, and derives the Hayward extremal ratio in sympy (M = 3*sqrt(3)/4 * l at r = sqrt(3) * l). Every key number matches the worker to about 1e-10:
- U_W(0) case: rho = 1.8601e4 MeV/fm3, ell = 2.20167 km, M_crit = 1.93689 Msun, M_baby = 0.745508 Msun, T_max = 289.62 / 309.25 MeV.
- W0^4 case: ell = 1.12802 km, M_crit = 0.99236 Msun, T_max = 404.6 / 432.0 MeV.
- U_MS case: ell = 3.11364 km.
- a_max at 5.4 / 12.4 / 21.2 Msun: 0.87633 / 0.97279 / 0.99033 for U_W(0), and 0.96305 / 0.99255 / 0.99742 for W0^4.
- Spin bounds: Cyg X-1 needs rho_c >= 6.5707 U_W(0) = 1.7248 W0^4 (ell_max = 0.85891 km). GRS 1915+105 needs rho_c >= 1.3807 U_W(0). The minimum mass for the Cyg X-1 spin is 54.34 Msun with U_W(0) and 27.84 Msun with W0^4.
- C3: m_tach = 880.213 MeV, tau = 7.478e-25 s, ell/c = 7.344e-6 s, ratio 1.018e-19, hbar*H = 8.96e-17 MeV.
- C4: vector energy at n0 and W0 is 8.841e-4 U_W(0), and it equals U_W(0) at W/W0 = 0.029734.
- Conversion factors: lambda/4 = 0.2625, (4/lambda)^(1/2) = 1.952, (lambda/4)^(1/4) = 0.7158. All correct.

The quoted sources check out:
- The vector energy g_omega^2 n_B^2/(2 q_phi^2 W^2), m_A = q_phi W, and the W^-2 no-go are all stated in verification/contracts/source_complete_action.md.
- article/NVG_VACUUM_W_FIELD_DERIVATION_EN, line 279, defines rho_c,cosmology as M_Omega^4 = 4V0/lambda. This is a definition, not a derivation.
- covariant_bounce_completion_audit.py, line 56, says "rho_c is a new INPUT".

So C1 and C2 (only W=0 gives p = -rho with rho != 0, and that rho is lambda*W0^4/4) and the failures of C3, C4 and C6 are confirmed. The verdict UNIQUE_VALUE_NO_CORE follows the declared rule, and overall PARTIAL is an honest summary.

Caveats and errors I found:
(1) The C5 proof only covered the scalar. The criterion talks about all the action's fields. I extended it with a real metric variation of the vector sector (Maxwell plus the Higgs mass term q^2 W^2 A^2/2) and an isotropic baryon fluid. The result is rho + p_r = W'^2 + m_A^2 A0^2 + (rho_B + p_B), and rho + p_t = m_A^2 A0^2 + E^2 + (rho_B + p_B). Hayward's rho + p_r = 0 forces W' = 0, m_A A0 = 0 and n_B = 0 at T = 0. Gauss's law with a regular center then gives E = 0, so rho + p_t = 0. C5 still fails, but the worker's derivation of it was incomplete. C5 also excludes only an exact Hayward profile, not every possible regular core. C3 is the decisive failure anyway.
(2) M_baby = 0.7455 Msun is stated in the summary as if it were fact. It assumes a static sharp de Sitter bubble, and C3 shows no such object exists. It is just as conditional as ell, M_crit and a_max.
(3) The repository scan has small bookkeeping errors. In verification/, the K-class count is 14 (7 A+B+K, 3 K, 3 A+K, 1 B+K), not 11. The scan missed verification/nvg_bounce_global_structure_audit.py, which uses rc = rho_c_ratio*W0**4 as an explicit external input. That file supports the worker's point that the cuscuton rho_c is a free input. The remaining W0**4 hits I found by grep are nuclear-sector normalisations, not core density.
(4) The spin tension uses spins inferred with the Kerr metric. The worker states this caveat.

I found no unit errors and no sign errors. verification/ is untouched (git diff is empty). T1 is not T5, so there are no edits to check. `python3 verification/registry.py` reports "Registry valid: entries=1161, scripts=821, artifacts=164, inputs=19".

## Была ли подгонка

Nothing was tuned or chosen after seeing the results. The criteria, thresholds, g* values, and the reproduction targets taken from the review were all committed before the code existed. The only data comparison is the spin-implied lower bounds on rho_c, which are reported as tension and were not used to pick a convention. The worker explicitly declines to switch back to W0^4 to fit the spins. The Migdal-Shifman normalisation E = lambda*W0^4/8 comes from matching the curvature at W0, which is a declared rule, and it is reported as not part of the bound action.

## Файлы

Записаны (только research_notes):
- /home/user/vmf/research_notes/session_2026_12_no_fit_closure/T1_rho_c/declared.json (критерии, записаны до расчёта)
- /home/user/vmf/research_notes/session_2026_12_no_fit_closure/T1_rho_c/t1_rho_c_compute.py (вариация sympy, устойчивость, барионы, MS-вариант, ℓ/M_crit/M_baby/T_max, Керр–Хейворд a_max, оценки снизу по спинам)
- /home/user/vmf/research_notes/session_2026_12_no_fit_closure/T1_rho_c/t1_results.json
- /home/user/vmf/research_notes/session_2026_12_no_fit_closure/T1_rho_c/t1_repo_scan.py
- /home/user/vmf/research_notes/session_2026_12_no_fit_closure/T1_rho_c/repo_scan.json (по каждому файлу: класс конвенции, найденные числа, номера строк)
REPORT_RU.md не записан: инструмент записи отклонил файл отчёта, поэтому его текст передан в summary и open_issues.

Затронутые файлы по конвенциям (verification/ не редактировался):
- B, eps_max = M_Omega_0**4/ħc³ (7.09e4 МэВ/фм³, 1.26e17 г/см³, T_b 432 МэВ): nvg_advanced_calculations, nvg_black_hole_entropy, nvg_black_hole_interior, nvg_bounce_derivation, nvg_cmb_temperature, nvg_cyclic_bounce, nvg_cyclic_cosmology, nvg_genesis_observable, nvg_gw_echo_prediction, nvg_gw_echo_waveforms, nvg_gw_echoes, nvg_hubble_tension, nvg_ligo_o4_echo_candidates, nvg_melting_beta_horizon_chain, nvg_primordial_gw_comb, nvg_relic_dark_matter, nvg_verification_suite, static_w_branch_audit (rho_c_cosmology_article), scratch/check_echo_calc.py
- B, зашито 7.09e4: nvg_anchor_identities, nvg_entropy_universality, nvg_mcrit_analysis, nvg_mcrit_gwtc_check (M_crit 0.99), nvg_melting_ginzburg, nvg_melting_identifiability, nvg_quantum_gravity, nvg_recondensation_dynamics, nvg_seebeck_modulation, nvg_two_condensate_resolution
- B, зашито r_c = 1.128 км: nvg_arrow_of_time, nvg_axion_mass, nvg_de_axion_crosscheck, nvg_strong_cp_solution, nvg_entropy_analytic (1.128e3 м; найден вручную), bh_cycle_consistency_results.json
- K (κ_g = 1 и 4/λ): nvg_unified_gravity_bridge_audit (+ results, test), nvg_frontier4_hayward_qnm_shadow_lisa (+ results), nvg_frontier1_bounce_nogo_litebird, nvg_unified_astrophysics_stability_bridge, nvg_paper4_nonsingular_gravity_figures, test_nvg_six_frontiers
- A, U_W(0) (2.2017 км, 1.9369, 0.7455): фронтиры 7, 8, 15, 16, 22, 36, 40, 47, 48, 55, 73, 80, 82, 85, 90, 96, 101, 105, 112, 122, 127, 128, 132, 133 (+ results, test_nvg_cycle16/25), nvg_paper10 figures. Фронтир 40 type-2 добавляет B²/2.
- MS: nvg_unified_trace_anomaly_dilaton_bridge
- Тексты с W0⁴:
  - article/: NVG_CYCLIC_COSMOLOGY_PREPRINT_EN/RU, NVG_GENESIS_MODEL_EN/RU, NVG_VACUUM_W_FIELD_DERIVATION_EN/RU (там же ρ_c,density = 0.375), NVG_THETA_HALOSCOPE_PREPRINT.tex
  - preprints/: NVG_Seven_Theorems.tex, CHANGELOG_Seven_Theorems_v2.md, NVG_GW_Comb_muHz.tex, Paper31
  - docs/reports/: BLACK_HOLES_AND_CYCLES_RU, NVG_MELTING_LAW_ANALYSIS
  - visualization/nvg_3d_viz_v2_ru.html
- Тексты с обеими конвенциями: preprints Paper4 и Paper19; docs/unified NVG_SIX_FRONTIERS_CALCULATIONS и NVG_UNIFIED_SYSTEM_BRIDGE
- Тексты с U_W(0): GRF2027, Paper7/10/12/14/15/22/24/32/34/37/38, README(_RU), docs/unified циклы 8–23
