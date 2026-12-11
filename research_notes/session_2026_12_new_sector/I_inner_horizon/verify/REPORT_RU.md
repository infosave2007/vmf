# Независимая проверка: CONFIRMED_WITH_CAVEAT

# Проверка I: внутренний горизонт башни Хейворда при двух встречных потоках (C10)

**Вердикт проверки: подтверждено с оговорками.** Вывод строителя FAIL верен и следует из правила, записанного до расчёта. Решающие числа воспроизведены моим кодом с другой формулировкой уравнений, с точностью 1 %. Оговорки касаются поведения после пика, нескольких непросошедшихся чисел и слишком широкой формулировки закона роста. Ни одна не ослабляет FAIL; первая его усиливает.

## Протокол

| Проверка | Результат |
|---|---|
| `declared.json`: время создания = время изменения | 18:10:51, после не менялся |
| Первый скрипт | 18:19:31 |
| Правило решения | совпадает с заданием; добавлен более строгий пункт про приливную деформацию |
| Подгонка | не найдена |
| Мой `declared_verify.json` | записан в 18:51, до моих скриптов |

## 1. Уравнения поля (выведено мной заново)

Свой код Эйлера–Лагранжа. Лагранжианы набраны из текста отчёта G, а не из `g_engine2d.py`. Общая симметричная двумерная метрика, другой фон вне решений, точная рациональная арифметика, n = 1…5.

| Уравнение | Отношение моего выражения к замкнутой форме строителя |
|---|---|
| vv | −2 при всех n |
| uu | −2 при всех n |
| uv | −4 при всех n |
| угловое, прямой вариацией по r | −2 при всех n |

- Нормировка вещества проверена вручную: G_ab = 8πG T_ab, G^θ_θ = 8πG T^θ_θ.
- Редукцию на решениях я повторил сам. Член «поток на поток» в σ_uv равен 2h″/h′³·(4πG)²e^(−2σ)T_uu T_vv. Для GH это 64π²G²ℓ²ε³e^(−2σ)T_uu T_vv, как у строителя.
- В ковариантном виде: гауссова кривизна содержит (ℓ²ε³/2)(8πG)²T_ab T^ab. Это и есть причина провала.

## 2. Эволюция: другой метод (посчитано мной)

Мой код не использует угловое уравнение вообще. Переменные: r, r_v, ln(−2e^(−2σ)r_u), ln(−r_u). Связь uu интегрируется вдоль u на логарифмической сетке, уравнение uv — вдоль v. Связь vv задаётся только на первом луче. Статический тест: порядок 2.000.

Числа κ₋/κ₊ = 4.4366 / 23.025 / 162.37 / 2.683·10⁶ и r₋/ℓ совпали.

**Пыль, 3 M☉, максимум ℓ⁴K по сетке:**

| e-фолды | Строитель | Я (4 разрешения) |
|---|---|---|
| 15 | 490 | 492 |
| 20 | 1.21·10⁹ | 1.22·10⁹ |
| 25 | 7.83·10¹⁵ | 7.82·10¹⁵ |
| 30 | 8.91·10²² | 8.89·10²² |
| 35 | 1.14·10²⁹ | 1.14·10²⁹ |
| 40 | 4.62·10³⁴ | 4.64·10³⁴ |
| 45 | 1.2·10⁴⁰ | 1.24·10⁴⁰ |

**Скаляр, максимум ℓ⁴K по сетке:**

| e-фолды | 3 M☉ строитель | 3 M☉ я | 10 M☉ строитель | 10 M☉ я |
|---|---|---|---|---|
| 10 | 6.0 | 6.04 | 50.8 | 50.9 |
| 15 | 14.2 | 14.2 | 3.42·10⁸ | 3.41·10⁸ |
| 20 | 2.23·10⁷ | 2.23·10⁷ | 8.46·10¹⁵ | 8.51·10¹⁵ |
| 25 | 1.75·10¹⁴ | 1.75·10¹⁴ | 1.50·10²³ | 1.50·10²³ |
| 30 | 2.79·10²¹ | 2.81·10²¹ | не доверял | 9.46·10²⁸ |
| 35 | 6.65·10²⁸ | 6.66·10²⁸ | не сошлось | 1.82·10³⁴ |

Дополнительные проверки:

| Проверка | Результат |
|---|---|
| ln K в 35 общих точках (3 M☉, скаляр) | расхождение ≤ 0.02 |
| Слабые данные (0.03; 0.005) и чистое обратное рассеяние | совпадают в пределах 1–2 % |
| Пики на лучах u = 1.2 / 0.5 / 0.2 (пыль) | 3.91·10³⁰ / 2.29·10³² / 9.63·10³⁴, у строителя 3.9·10³⁰ / 2.3·10³² / 9.5·10³⁴ |
| Темп роста, 22–34 e-фолда | 3.14 / 3.27 / 3.24; формула 3.26 |
| Связь vv внутри области (у меня не навязана) | 8·10⁻⁴ → 2·10⁻⁴ → 5·10⁻⁵ → 1.4·10⁻⁵ |
| K₂ из конечной разности σ в моём решении, делённое на K₂ по формуле строителя | медиана 1.0000–1.0002 при u ≥ 0.05 |

Последняя строка — динамическая проверка коэффициента члена «поток на поток»: он получается из решения, в которое не закладывался.

## 3. Длинный прогон до 90 e-фолдов (новое, посчитано мной)

Пыль, 3 M☉. Два разрешения согласуются до 0.01 в ln K.

| e-фолды | 40 | 50 | 60 | 70 | 80 | 90 |
|---|---|---|---|---|---|---|
| max ℓ⁴K по сетке | 4.65·10³⁴ | 2.34·10⁴⁵ | 8.12·10⁵⁵ | 3.11·10⁶⁶ | 1.32·10⁷⁷ | 6.0·10⁸⁷ |
| ln K на луче u = 1.2 | 70.43 | 69.88 | 70.66 | 71.94 | 73.32 | 74.70 |

Пик на луче при приближении к переднему краю потока:

| u | 0.02 | 0.01 | 0.003 | 0.001 | 0.0003 | 0.0001 |
|---|---|---|---|---|---|---|
| пик ℓ⁴K | 1.9·10⁴⁶ | 7.5·10⁴⁹ | 1.2·10⁵⁶ | 4.6·10⁶¹ | 5.2·10⁶⁷ | 1.5·10⁷³ |

- Рост без предела подтверждён ещё на 50 e-фолдах. Темп максимума по сетке после 40 e-фолдов — 2.44 на e-фолд, а не 3.25.
- За пиком кривизна не возвращается к 24. На луче u = 1.2 она падает всего в 1.7 раза и затем растёт степенным образом: наклон d ln K/d ln v = 8.8 → 11.0 → 12.3. Асимптотика не достигнута.
- ψℓ² остаётся меньше 1 (0.9928 при 90 e-фолдах). M/M₀ = 57.5 и растёт линейно.
- Наблюдатель на луче u = 1.2: аффинная длина 2.70 ℓ; радиальный импульс 1.24; второй интеграл −2.51; угловой импульс 180.8; второй интеграл 0.0047; флюенс 4.27·10⁴ и растёт линейно по v.

## 4. Тонкие оболочки (посчитано мной)

| Проверка | Результат |
|---|---|
| Таблица обобщённого DTR, 4 массы, 4 момента | совпала во всех приведённых знаках (5.03 / 148 / 1308 / 14053 для 3 M☉) |
| ℓ⁴K_D для 3 M☉ | 14.50 / 23.53 / 23.95 / 23.995 |
| Наклон Ори | 1.3232 / 6.1267 / 40.807; формула 1.3327 / 6.1701 / 41.077 (выведена мной заново) |
| Момент насыщения, 3 M☉ | 34.2 и 52.9; 10 и 62 M☉: 15.6 и 10.7 |
| Обобщённое DTR против моей эволюции толстых оболочек | 3.68·10⁻³ / 1.84·10⁻³ / 9.2·10⁻⁴ / 4.6·10⁻⁴ для ширин 0.08 / 0.04 / 0.02 / 0.01 |
| Классическое DTR | ошибка 18–19 % |

## 5. Ошибки и завышения у строителя

1. **Спад после пика.** «Спад в 10 раз за 6 e-фолдов» — не сошедшееся число. У него K в точке (u = 1.2, 46 e-фолдов) равно 3.75·10³⁸ / 6.3·10²⁶ / 3.4·10²⁹ на трёх сетках. Сошедшееся значение 2.3·10³⁰. Фраза «на фиксированном луче у K конечный пик» вводит в заблуждение: дальше K снова растёт.
2. **10 M☉.** «max ψℓ² = 0.9994» взято из несошедшейся части (0.971 / 0.977 / 0.999 на трёх сетках). Сошедшееся значение до 44 e-фолдов: 0.9933. Пики на лучах u ≥ 0.2: 4.6·10²⁰ – 9.3·10²⁰ при 29.4 e-фолда, M/M₀ → 12.5.
3. **Связь uu.** Поточечная невязка в его файлах порядка единицы во всех прогонах (0.9–1.0). В отчёте приведена только интегральная, 10⁻⁴. Это артефакт неразрешённого слоя у u = 0, результат он не портит, но сказать об этом было нужно.
4. **Порядок сходимости 2.0** — медиана по всем точкам. Для ln K до 35 e-фолдов в его же файле медиана −3.5: сдвиг выборки по v (одинаковые 0.0078 на всех лучах). Сами значения верны.
5. **Закон роста** exp(4κ₋v)·v^(−2p) верен на фиксированном луче до насыщения. Максимум по сетке после 38 e-фолдов растёт медленнее: exp(2.44κ₋v) для данного профиля включения потока.
6. **Интегралы наблюдателя** оборваны на 44 e-фолдах. К 90 e-фолдам угловой импульс вырастает до 4 раз и сходится. Он обратно пропорционален амплитуде исходящего потока: 180.8 при A = 0.02 и 1805 при A = 0.002. К переднему краю импульсы не ограничены равномерно (радиальный ≈ 8/u, до 7.9·10⁴; угловой до 3.5·10¹⁵). Вторые интегралы ограничены равномерно (−6.7 и 0.0103), вывод «деформация конечна» остаётся.
7. **Излишняя осторожность.** Передние слои, которым он не доверял, совпали с моим расчётом в пределах 10 %.
8. **Не сказано:** и без члена «поток на поток» K ≥ 8S·S = 4ε·K₂, это около 2·10¹⁴ при 35 e-фолдах. Граница O(100) нарушена уже связями uu и vv. Контроль ОТО тем же кодом невозможен в принципе: при ℓ = 0 без заряда нет внутреннего горизонта.

## 6. Что это значит

- C10 = FAIL подтверждён. Утверждение «ℓ⁴K ≤ 24 при любой массе» верно только для вакуума и одного потока.
- Причина общая для любой башни с h″ ≠ 0: кривизна содержит квадрат тензора энергии-импульса встречных потоков.
- Чем слабее возмущение, тем выше пик кривизны и сильнее ударный слой. Предел нулевого возмущения неравномерный.
- Якоря ℓ, M_crit, κ₋/κ₊, sup ℓ⁴K = 24 для вакуума и внешние тесты не затронуты.

## 7. Что я не проверил

- Степенные показатели модели Ори (−1.05, 12.0, 9.9) и интеграл ∫R dv₂.
- Оценку ложного потока от ошибки усечения в коде строителя.
- Полную эволюцию для 62 и 10⁶ M☉.
- Асимптотику роста за фронтом: наклон ещё меняется.
- Времениподобные геодезические, инварианты с производными, продолжение за горизонт Коши.
- Несферические возмущения и четырёхмерную реализацию.
- Литературу: arxiv.org закрыт, утверждения Фролова–Зельникова и Ди Филиппо с соавторами не проверены.
- Общий риск: оба расчёта опираются на двумерное действие кандидата G и на одни и те же координаты и начальные данные.

## Файлы

Все в `/home/user/vmf/research_notes/session_2026_12_new_sector/I_inner_horizon/verify/`:
- `declared_verify.json` — что и как проверяю, записано первым;
- `v1_field_eqs.py` / `.json` — свой вывод уравнений;
- `v2_lib.py`, `v2_static.py`, `v2_dust.py`, `v2_dust_3.json` — свой код эволюции, пыль;
- `v3_scalar.py`, `v3_scalar_3a.json`, `v3_scalar_3b_3c.json`, `v3_scalar_10a_10b.json` — скаляр, 3 и 10 M☉;
- `v4_long.py`, `v4_long.json` — прогон до 90 e-фолдов;
- `v5_thin.py`, `v6_gdtr_thick.py` и их `.json` — тонкие и толстые оболочки;
- `verify_summary.json` — сводка.

Файлов .md не создавал, вне `verify/` ничего не менял, коммитов не делал.

## Пересчитано

PROTOCOL. declared.json: birth = mtime = ctime = 18:10:51; first script born 18:19:31; rule identical to the task rule (plus a stricter tidal clause). Verdict FAIL follows from that rule.

V1 FIELD EQUATIONS (own Euler-Lagrange code, Lagrangians typed from the text of G REPORT_RU, generic symmetric 2D metric, different off-shell background, exact rationals, n = 1..5): ratios of my E-L expressions to the builder's closed forms are -2, -2, -4, -2 for all n (uu, vv, uv, and the DIRECT r-variation, not the Bianchi route). Matter normalisation checked by hand: G_ab = 8 pi G T_ab, G^th_th = 8 pi G T^th_th. On-shell reduction redone by hand: flux-flux term = 2 h''/h'^3 (4 pi G)^2 e^{-2s} T_uu T_vv = 64 pi^2 G^2 ell^2 eps^3 e^{-2s} T_uu T_vv for GH. Covariant form: K2 contains (ell^2 eps^3/2)(8 pi G)^2 T_ab T^ab.

V2 OWN EVOLUTION, DIFFERENT FORMULATION (never uses the angular equation: variables r, b = r_v, nu = ln(-2 e^{-2s} r_u), alpha = ln(-r_u); uu-constraint integrated along u on a log-refined u grid, uv equation along v; vv-constraint only on the first ray). Static test: order 2.000, K against closed form to 1.5e-7.
- Horizons: kappa-/kappa+ = 4.4366 / 23.025 / 162.37 / 2.6827e6; kappa- ell = 0.46616 / 0.84858 / 0.97590 / 1.00000; r-/ell = 1.1920173 / 1.0412292 / 1.0061044 / 1.0000004. Match.
- Dust 3 Msun (eta 1e-2, A 2e-2), max K ell^4 at kv = 15/20/25/30/35/40/45: mine 492 / 1.22e9 / 7.82e15 / 8.89e22 / 1.14e29 / 4.64e34 / 1.24e40; builder 490 / 1.21e9 / 7.83e15 / 8.91e22 / 1.14e29 / 4.62e34 / 1.2e40. Four resolutions. Other two data sets also match to 1 %.
- Per-ray peaks (u = 1.2 / 0.5 / 0.2): mine 3.91e30 / 2.29e32 / 9.63e34 at kv 39.7 / 41.4 / 43.3; builder 3.9e30 / 2.3e32 / 9.5e34.
- K2 from a mixed finite difference of s in my evolution divided by K2 from the builder's formula: median 1.0000-1.0002 for u >= 0.05 (dust and scalar, 3 and 10 Msun). This tests the flux-flux coefficient dynamically.
- vv-constraint residual in the bulk (never imposed): 8e-4 -> 2e-4 -> 5e-5 -> 1.4e-5 (second order).
- Growth rate d ln Kmax/d(kappa- v), kv 22-34: 3.14 / 3.27 / 3.24 (formula 3.26).
- Scalar 3 Msun (0.1; 0.02), kv 15/20/25/30/35/40/43: mine 14.2 / 2.23e7 / 1.75e14 / 2.81e21 / 6.66e28 / 3.50e35 / 7.30e38; builder 14.2 / 2.23e7 / 1.75e14 / 2.79e21 / 6.65e28 / 3.47e35 / 7.29e38. ln K at 35 common points agrees to <= 0.02. max psi 0.9013 (builder 0.9016). M/M0 at end 3.7-3.8 (same).
- Scalar 3 Msun (0.03; 0.005): 250 / 1.11e9 / 1.28e16 / 2.46e23 at kv 20-35 (builder 251 / 1.11e9 / 1.27e16 / 2.47e23). Backscatter only: 7.99e4 / 5.89e11 / 9.50e18 / 2.47e26 (builder 8.0e4 / 5.9e11 / 9.4e18 / 2.5e26).
- Scalar 10 Msun (0.1; 0.02), kv 10/15/20/25/30: mine 50.9 / 3.41e8 / 8.51e15 / 1.50e23 / 9.46e28; builder 50.8 / 3.42e8 / 8.46e15 / 1.50e23 / (9.44e28). Mine stays converged to kv = 43 (|d ln K| <= 0.02 between resolutions).
- Scalar gradient (3 Msun) on my lines, kv 10/20/30/40: 0.27 / 308 / 1.04e6 / 3.8e9 (builder max 0.27 / 3.1e2 / 1.0e6 / 4.1e9).

V4 LONG RUN to kv = 90 (dust, two resolutions agree to 0.01 in ln K, Cv <= 8e-5): grid max K ell^4 at kv 40/50/60/70/80/90 = 4.65e34 / 2.34e45 / 8.12e55 / 3.11e66 / 1.32e77 / 6.0e87 (rate 2.44 per e-fold). Per-ray peak towards the leading edge, u = 0.02 / 0.01 / 3e-3 / 1e-3 / 3e-4 / 1e-4: 1.9e46 / 7.5e49 / 1.2e56 / 4.6e61 / 5.2e67 / 1.5e73. Behind the peak on u = 1.2: ln K = 70.43 / 69.97 / 69.88 / 70.66 / 71.94 / 73.32 / 74.70 at kv 40/45/50/60/70/80/90; d ln K/d ln v = 8.8 / 11.0 / 12.3. M/M0 = 57.5 at kv 90, psi = 0.9928 < 1. Observer integrals (u = 1.2): affine length 2.70 ell, radial impulse 1.24, second integral -2.51, angular impulse 180.8 (1805 for A ten times weaker), second integral 0.0047, fluence 4.27e4 and growing linearly in v.

V5 THIN SHELLS (own mpmath/ODE): gDTR table M_D/M at kv 40/160/1000/10000 = 5.033/148.1/1308/14053 (3), 17.95/132.0/1018/10743 (10), 24.18/138.2/970.9/10052 (62), 17.22/135.1/973.1/9971 (1e6 Msun); K_D = 14.50/23.53/23.95/23.995. Ori slopes 1.3232/6.1267/40.807 against formula 1.3327/6.1701/41.077; saturation kv 34.2 / 52.9 (3 Msun, eta_out 1e-2 / 1e-8), 15.6, 10.7; max K2 23.98. Slope formula also re-derived by hand.
V6 gDTR against my own thick-shell evolution: mismatch 3.68e-3 / 1.84e-3 / 9.2e-4 / 4.6e-4 for widths 0.08/0.04/0.02/0.01; classical relation off by 18-19 %.

## Найденные ошибки

No error that changes the verdict. No sign error, no post hoc change of the decision rule. Found:
1. Post-peak behaviour is not converged in the builder's data and the quoted number is wrong. His K at (u = 1.2, kv = 46) is 3.75e38 / 6.3e26 / 3.4e29 at his three resolutions; my converged value is 2.3e30 (four resolutions). The 'decline by a factor 10 over 6 e-folds' is really a factor 1.7, and after kv ~ 50 K grows again as a power of v (log-slope 8.8 -> 11 -> 12.3 up to kv = 90). 'On a fixed outgoing ray K has a finite peak' is therefore misleading; this makes FAIL stronger, not weaker.
2. 'max psi ell^2 = 0.9994 (10 Msun)' comes from the unconverged late part of his finest run (0.971 / 0.977 / 0.999 at three resolutions). Converged value up to kv = 44: 0.9933. His 10 Msun per-ray peaks and M at kv > 30 are also unconverged (he says so); converged: peaks 4.6e20-9.3e20 at kv 29.4 for u >= 0.2, M/M0 -> 12.5.
3. Pointwise uu-constraint residual in his own json is O(1) in every run from kv >= 10-15 (max Cuu 0.9-1.0, not decreasing with resolution). The report quotes only the integrated value 1e-4. It is an artefact of the unresolved layer next to u = 0 (my code integrates this constraint exactly and reproduces his numbers), but it should have been stated.
4. 'Median convergence order 2.0' is the all-point median. For ln K at kv <= 35 his json gives median -3.5 and only 61 % of entries in [1.5, 2.5]; the cause is a v-sampling offset (the same 0.0078 on all lines). The values themselves are right.
5. Growth law is stated too broadly. exp(4 kappa- v) v^(-2p) holds on a fixed ray before saturation (kv <~ 38 here). After that the grid maximum follows the saturation front and grows as exp(2.44 kappa- v) for this turn-on profile (scaling A^2 v^2p / e(u)^4 with Eu ~ u^3 gives 2.5).
6. Step 4 integrals are truncated at kv = 44. By kv = 90 the angular impulse is up to 4 times larger before it converges, it scales as 1/A (weaker perturbation, stronger shock), and both impulses are not uniformly bounded towards the leading edge (radial ~ 8/u: 7.9e4 at u = 1e-4; angular 3.5e15). Second integrals are uniformly bounded (-6.7 and 0.0103), so 'finite deformation' stands.
7. He was over-cautious in one place: the leading layers he calls untrusted (u <= 0.05, kv >= 25) agree with my resolved calculation within 10 %.
8. Missing remark: even without the flux-flux term K >= 8 S.S = 64 eps^4 e^{-4s} Eu Ev / r^4 = 4 eps K2_flux, about 2e14 at kv = 35. The PASS bound fails from the uu and vv constraints alone; a GR control with the same code is impossible in principle (L2 = 0 has no inner horizon without charge).

## Проверка на подгонку

No fitting found. Inputs are ell = 2.2017 km, G Msun/c^2 = 1.476625 km, p = 12; flux amplitudes are free initial data and three sets were run. Growth rates are compared with 4 - 2p/(kappa- v) without adjustable constants (mine 3.14-3.27 against 3.26). The Ori slope kappa- r-^5/(2|1 - r-^2|) is derived, not fitted (I re-derived it). The peak-height estimate A^2 v^2p/e(u)^4 is order-of-magnitude only and is labelled so. Hidden choices that exist and are disclosed: Price tail imposed inside the hole, outgoing dust flux that starts at the first ray and stays on, smoothstep profiles of width 0.2 ell and 1 ell, v_i = 1/kappa+. None of them is tuned to the result: the scalar runs use a compact outgoing pulse and a backscatter-only case and give the same conclusion. Decision rule was not changed after the results. Common-mode risk that remains: both of us rely on the 2D action of G (checked by G's verifier) and on the same coordinates and initial data.
