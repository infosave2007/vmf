# T5_fixes: вердикт PASS (проверка: CONFIRMED_WITH_CAVEAT)

## Итог исполнителя

Все пять ошибок исправлены минимальной правкой кода. Критерии были записаны в declared.json до запуска. Все 7 скриптов перезапущены, их JSON пересозданы, повторный запуск даёт побитово тот же результат. Независимый пересчёт (indep_recompute.py, свой код без импорта скриптов репозитория) совпал по всем пунктам, all_pass = true.
F128: префактор SNR теперь 2G/(5π²c³D²). SNR ET-D на 40 Мпк 24.07 → 9.60, горизонт 120.3 → 48.0 Мпк, гейт SNR > 8 по-прежнему проходит.
F132: GW170817 14.36 → 5.73 (ниже 8), GW230529 121 → 48 Мпк.
F62: синхротронный коэффициент 6.21e-17 (из первых принципов 6.2116e-17). Q_rad+syn для D-³He 6.16 → 0.543, максимум 0.567 при 85 кэВ; p-¹¹B 1.77 → 0.21. Новый заранее объявленный гейт G4 не проходит, статус NO_GO.
F66: доля излучения 0.159 → 2.054, Q_plasma ≤ 0.921, статус NO_GO.
F59: отражательность exp(−4πωM). R_wall 0.224 → 0.0091, A1/A0 0.070 → 0.0026, SNR ET 13.9 → 0.51. Полоса гейта, подобранная под старое число, убрана; порог автора SNR ≥ 3 сохранён и не проходит, статус NO_GO.
F57: λ_dU ∝ T⁴. γ(3n0, 10 МэВ) 5.4e3 → 5.36e5 с⁻¹. Пик ζ сдвинулся с 10 на 5 МэВ, гейты проходят.
F60: мгновенное покрытие вместо площади обзора. Пределы f_PBH ослабли в 780–6.7e5 раз (Planck 6.1e-19 → 4.1e-13).
Тесты циклов 13/24/25 теперь проверяют исправленные числа и статусы NO_GO: 50 passed; registry.py проходит. REPORT_RU.md записать не удалось: окружение субагента отклонило запись .md-файла отчёта. Его содержание (таблица «до/после») приведено ниже в key_numbers и open_issues.

## Ключевые числа

ТАБЛИЦА ДО/ПОСЛЕ (до | после в репозитории | независимый пересчёт):
F128 SNR ET-D 40 Мпк: 24.068 | 9.602 | 9.602; горизонт SNR8: 120.3 | 48.0 | 48.0 Мпк; O4: 0.982 | 0.392; A#: 2.369 | 0.945; отношение после/до = 1/sqrt(2π) = 0.39894 (точно); MC z (одна реализация шума): 25.41 | 10.94; гейты PASS.
F132 SNR ET: GW170817 14.357 | 5.728 | 5.728; GW190425 4.299 | 1.715 | 1.715; GW230529 4.779 | 1.906 | 1.906; горизонт GW230529 121.3 | 48.4 Мпк; гейты PASS.
F62 коэффициент: 6.21e-22 | 6.21e-17 (из первых принципов 6.2116e-17; NRL с T в эВ 6.21e-17). D-³He пол. 105 кэВ: P_syn 5.9e-5 | 5.922 | 5.922 МВт/м³; Q_rad+syn 6.156 | 0.5431 | 0.5431; максимум по скану 0.5670 при 85 кэВ (совпадает); неполяризованный 0.378; p-¹¹B Te/Ti = 0.35: 1.773 | 0.211; для Q = 1 нужно phi ≤ 0.015. Гейт G4 FAIL → NO_GO_FRONTIER62_SYNCHROTRON_CLOSES_CLEAN_FUEL_WINDOW.
F66 доля излучения (75 кэВ, 12 Тл): 0.159 | 2.0536 | 2.0536; Q_plasma_max 0.9211 (совпадает); Q_plasma_min(Q_eng=5) 11.18 | 9.91 (недостижимо) → NO_GO_FRONTIER66_RADIATION_EXCEEDS_FUSION_POWER.
F59 R_wall на QNM: 0.2243 | 0.009135 | 0.009135; A1/A0 (Больцман, QCD-полость): 0.0697 | 0.002567 | 0.002552 (своим RW-решателем, расхождение 0.6%); SNR ET 13.94 | 0.513; SNR O5 1.74 | 0.064; контроль R = 0.5: 0.2302 против 0.2294 (независимо) → NO_GO_FRONTIER59_BOLTZMANN_ECHO_BELOW_ET_THRESHOLD.
F57: γ(3n0, 10 МэВ, без Δ) 5.39e3 | 5.36e5 с⁻¹ (в пределах декады от 1e6); γ_new/γ_old = r·T² + (1−r) на всех 60 точках, отклонение 5.7e-13; размерность требует T⁴. Пик T при 1.5n0: 10 → 5 МэВ; τ_damp min (с Δ) 6.90 → 4.61 мс; пиковое отношение 3.76 → 5.86; гейты PASS.
F60 f_PBH (95% CL): Planck 6.1e-19 | 4.107e-13 | 4.107e-13 (f_inst 1.49e-6); SPT-3G 1.70e-17 | 1.33e-14 (f_inst 4.6e-5); CMB-S4 2.45e-19 | 2.52e-16 (f_inst 4.8e-4); ALMA 3.1e-13 | 1.0e-9 (f_inst 6.0e-10); ослабление в 781–6.7e5 раз; гейты PASS.
pytest (тесты циклов 13/24/25): 50 passed. registry.py: valid (entries 1163).

## Открытые вопросы

1) REPORT_RU.md не создан: запись .md-отчёта из субагента заблокирована. Его должен записать оркестратор из этого вывода (таблица в key_numbers, пояснения ниже).
2) Тексты вне verification/ не исправлены и содержат старые числа: Paper37, эссе GRF 2027, docs/unified/NVG_CYCLE13_SIX_FRONTIERS_2026_12_01_RU.md («рабочее окно D+³He 6.16»), отчёты циклов 13/24/25.
3) Рисунки не перегенерированы: docs/unified/figures/cycle24_f128_*.png (verification/generate_cycle24_figures.py) и рисунки GRF (preprints/generate_grf2027_figures.py); там ось SNR до 28.5.
4) В F128 MC z = 10.9 — это одна реализация шума (+1.33 sigma), а не значимость.
5) Входы автора не проверялись и оставлены как есть: энергия эха 0.004 R² M c², R = 0.5, a* = 0.88, аналитическая ASD ET-D, phi_syn = 0.03, грубая сетка T в F57 (пик на 5 МэВ определён только с точностью до узлов 3/5/7 МэВ).
6) F60: мгновенное покрытие CMB-S4 (около 20 град²) — оценка по порядку величины. Поиска транзиентов не было; глитч-фильтры Planck HFI, вероятно, удалили бы такие события, поэтому числа — прогноз, а не предел (добавлен флаг forecast_only_no_transient_search_performed).
7) F59: вывод «эхо не детектируемо» относится к шварцшильдовской модели. Для вращающегося остатка нужен расчёт Тьюкольского.
8) Скрипты F59/F62/F66 теперь завершаются с кодом 1 при --write/--validate, потому что гейты честно не проходят. Обёртки, которые ждут код 0, это заметят.
9) Остальные ошибки из обзора не входили в T5: F84, F112, F49/F54, F93/F106, F97, F95/F99, F119, F118/F124.
Политика гейтов: пороги, подобранные вокруг ошибочного числа, убраны (полоса A1/A0 в F59). Стандартные пороги сохранены (SNR 8 в F128, SNR 3 автора в F59). Новые физические гейты в F62 (G4 по синхротрону) и F66 (баланс мощности) объявлены до перезапуска. Ни один порог не двигался после получения результатов.

## Независимая проверка

My recomputation is my own code in /home/user/vmf/research_notes/session_2026_12_no_fit_closure/T5_fixes/verify/verify_t5.py, with results in verify_results.json in the same folder. All five fixes are correct and every number the worker reported reproduces.

F128/F132 prefactor:
- A Monte Carlo of the antenna pattern gives <F+^2> = 0.1998, <Fx^2> = 0.1999 and <F+Fx> ≈ 3e-5.
- A synthetic-waveform test of the full chain (dE/dAdf = (π c³/2G) f²|h|², isotropic 4πD², 1/5 average) gives K_numeric / [2/(5π²)] = 0.9993. Against the old 4/(5π) the ratio is 0.159 = 1/(2π). So the new prefactor 2G/(5π²c³D²) is right and the old one overstated SNR by sqrt(2π).
- My Simpson recomputation on a 4x finer grid, using the author's retyped ASD and spectrum, matches the repo within 4e-6:
  - ET-D at 40 Mpc: SNR 9.6018, horizon 48.009 Mpc.
  - aLIGO O4: SNR 0.39175.
  - LIGO A# (O5): SNR 0.94494.
- The ratio new/old = 0.398942 = 1/sqrt(2π) exactly in every row.
- F132 matches within 1e-6: GW170817 5.7277, GW190425 1.7152, GW230529 1.9065 (horizon 48.38 Mpc, was 121.26).
- The MC z equals the template norm plus the same single noise draw (+1.327).

F62/F66 synchrotron:
- From first principles (2σ_T c U_B · 2kT/m_e c²) the coefficient is 6.2116e-17 W m³ T⁻² keV⁻¹. Converting the NRL value (gauss, eV) to SI gives 6.21e-17. The old 6.21e-22 was 1e5 too small.
- My own Bosch-Hale implementation gives, for spin-polarised D-³He: P_syn = 5.9220 MW/m³ at 105 keV, Q_rad+syn = 0.54309, and a scan maximum of 0.56700 at 85 keV.
- Unpolarised D-³He peaks at 0.37800. p-¹¹B (Te/Ti = 0.35) peaks at 0.21089. Reaching Q = 1 at 105 keV needs φ = 0.01497.
- F66: radiated fraction 2.05363 and Q_plasma_max = 0.92113. With the old coefficient the fraction was 0.15898. All agree with the repo to about 1e-12.
- Using the first-principles coefficient instead of 6.21e-17 changes Q by only 2e-4 relative.

F59 reflectivity:
- exp(−ω/2T_H) with T_H = 1/(8πM) gives exp(−4π·0.37367) = 0.0091347, which is exact.
- My own Regge-Wheeler solver (Lambert-W tortoise inversion, r* from −60 to 400, LSODA, unitarity error 5e-8) feeds my own FFT echo synthesis. It gives A1/A0 = 0.002551 against the repo's 0.002567 (0.6% apart).
- The same pipeline with the old exp(−4ωM) gives 0.06945, against the stored 0.06969. So the change comes purely from the reflectivity fix.
- ET SNR estimate is 0.51 < 3, so NO_GO is the honest result.

F57 dUrca rate:
- Dimensions require T⁴: G_F² M*² μ_e T⁴ has units of MeV³.
- The ratio test γ_new/γ_old = rT² + (1 − r) holds on all 60 rows to 5.7e-13, and the new dUrca fraction is consistent.
- I recomputed the absolute rate at 3n0 and 10 MeV with my own formula, using only the author's EOS state as input: Y_eq = 0.0985, M*_N = 269 MeV, μ_e = 219 MeV, thermal-opening factor 0.334. This gives γ_dU = 5.3590e5 s⁻¹, equal to the repo's dUrca part to machine precision and within a decade of the literature value of 1e6.
- The ζ peak now sits at the 5 MeV grid point, which is interior to the grid.

F60 coverage:
- My own beam and field-of-view solid angles give f_inst for Planck = 1.48953e-6 (8 beams, FWHM 4.94'; the repo's 1.49e-6 differs only through 1.1331 vs π/4ln2). SPT-3G gives 4.6057e-5, CMB-S4 4.848e-4 and ALMA 6.037e-10.
- f_PBH matches within 9e-6: 4.107e-13, 1.328e-14, 2.524e-16 and 1.013e-9.
- The weakening factor equals f_sky/f_inst exactly: 6.71e5, 782, 1031 and 3313. d_eff is unchanged.

Diff, tests and registry:
- The git diff contains only the declared minimal edits plus status and test logic.
- Rerunning all 7 scripts (to scratch outputs) gives JSON identical to what is in the repo.
- pytest on cycles 13/24/25: 50 passed. registry.py: valid (1163 entries). artifact_manifest.json does not list these files, so it needed no update.

Caveats:
1. REPORT_RU.md is missing. BRIEF step 3 requires it, so the protocol is unmet until the orchestrator writes it.
2. The before/*.json files come from the original macOS run. Rerunning even the unchanged HEAD code here reproduces the new F57 cooling values, so differences in sections untouched by the fixes are reproduction drift, not caused by T5. That drift entered silently:
   - F57 cooling curves: up to about 0.8% (I checked this by running HEAD code at /home/user/vmf/research_notes/session_2026_12_no_fit_closure/T5_fixes/verify/head57/).
   - F59 PG geodesic row 2: K_max 3.617 → 3.656, about 1%.
   - Elsewhere at the 1e-16 level.
   The worker did not report this.
3. F128 G2 still passes, but only narrowly. SNR 9.60 against 8 rests on assumed inputs: echo energy 0.004R²Mc², analytic ET-D ASD, and the L-shaped 1/5 average applied to the ET triangle. MC z = 10.9 is a single noise draw.
4. F57 keeps the old absolute mUrca value (T⁶) by declared choice. The γ magnitude rests on the author's low M*_N = 269 MeV.
5. Papers, docs and figures outside verification/ still carry the old numbers. Scripts F59, F62 and F66 now exit with code 1 under --write/--validate; no CI references them.

## Была ли подгонка

No fitting found:
- declared.json (mtime 12:57:15) was written before the first script edit (12:57:39). The gate code matches the declared text word for word: F62 G4, the F66 power-balance and DEC conditions, and F59 G4 (unitarity < 1e-5 and ET SNR >= 3).
- No threshold moved after results. The F59 band 0.01 < A1/A0 < 0.30 that bracketed the bug was removed, and the corrected value fails anyway.
- Standard thresholds were kept: SNR 8 in F128 and the author's SNR 3 in F59.
- Gates turned honestly to NO_GO in F59, F62 and F66.
- The only free choices made by the worker are the F60 instantaneous fields of view: SPT-3G 1.9 deg², CMB-S4 20 deg², 8 Planck beams. They are not gated, and being upper bounds they make the limits stronger, not weaker.
- The new test expectations equal the recomputed corrected values; they were not adjusted to pass.

## Файлы

/home/user/vmf/research_notes/session_2026_12_no_fit_closure/T5_fixes/declared.json
/home/user/vmf/research_notes/session_2026_12_no_fit_closure/T5_fixes/indep_recompute.py
/home/user/vmf/research_notes/session_2026_12_no_fit_closure/T5_fixes/indep_results.json
/home/user/vmf/research_notes/session_2026_12_no_fit_closure/T5_fixes/before/ (копии 7 JSON до правки)
/home/user/vmf/verification/nvg_frontier128_gw_echo_matched_filter_ligo_et_and_2026_2035_passport_audit.py (+_results.json)
/home/user/vmf/verification/nvg_frontier132_real_gwtc_full_catalog_horizonless_echo_census_audit.py (+_results.json)
/home/user/vmf/verification/nvg_frontier62_aneutronic_pB11_and_spin_polarized_DHe3_fusion_audit.py (+_results.json)
/home/user/vmf/verification/nvg_frontier66_practical_spin_polarized_DHe3_reactor_audit.py (+_results.json)
/home/user/vmf/verification/nvg_frontier59_kerr_airbag_cauchy_stability_and_rw_echo_waveforms_audit.py (+_results.json)
/home/user/vmf/verification/nvg_frontier57_delta_bulk_viscosity_and_ns_cooling_curves_audit.py (+_results.json)
/home/user/vmf/verification/nvg_frontier60_submm_whitehole_365ghz_and_wd_discovery_roadmap_audit.py (+_results.json)
/home/user/vmf/verification/test_nvg_cycle13_frontiers.py
/home/user/vmf/verification/test_nvg_cycle24_frontiers.py
/home/user/vmf/verification/test_nvg_cycle25_frontiers.py
НЕ ЗАПИСАН: /home/user/vmf/research_notes/session_2026_12_no_fit_closure/T5_fixes/REPORT_RU.md (окружение субагента отклонило запись .md-отчёта; содержание приведено в этом выводе)
