# I: внутренний горизонт башни Хейворда при двух встречных потоках (критерий C10)

**Вердикт: FAIL.** При двух гладких встречных потоках инвариант Кречмана не ограничен величиной O(100)/ℓ⁴. В зоне перекрытия потоков он растёт как exp(4κ₋v)·v^(−2p). В сходящихся прогонах ℓ⁴K доходит до 6.7·10²⁸ (3 M☉) и 1.5·10²³ (10 M☉).

Граница ψℓ² < 1 при этом не нарушается. Нарушается утверждение «ℓ⁴K ≤ 24 при любой массе»: оно верно только там, где кривизна зависит от одной переменной u, то есть в вакууме и при одном потоке.

`declared.json` записан в 18:10:51, первый скрипт — в 18:19. Правило решения взято из задания и не менялось. В декларации честно отмечено, что до расчёта у меня было ожидание на бумаге (насыщение на значении де Ситтера); для гладких потоков оно оказалось неверным.

## Почему тонкие оболочки этого не видят

Модели из пунктов (1) и (2) дают ℓ⁴K < 24 за оболочками. Но в уравнении для σ_uv башни есть член, которого нет в ОТО: произведение двух потоков, 64π²G²ℓ²ε³e^(−2σ)T_uu·T_vv, где ε = 1 − ℓ²ψ. Он входит в гауссову кривизну двумерной части метрики линейно, а в K — квадратом. У тонкой оболочки этот вклад спрятан в дельта-функции. У потока конечной ширины он виден.

## Шаг 0. Уравнения (выведено, проверено точно)

Калибровка: ds² = −e^(2σ)du dv + r²dΩ², ψ = (1 + 4e^(−2σ)r_u r_v)/r², M = r³h(ψ)/2.

| Уравнение | Вид |
|---|---|
| uu (и vv) | −(2/r)h′(ψ)(r_uu − 2σ_u r_u) = 8πG T_uu |
| uv | (2/r)h′ r_uv + (e^(2σ)/2)(3h − 2ψh′) = 8πG T_uv |
| масса | ∂_v M = −8πG r² e^(−2σ) T_vv r_u |
| GH, r_uv | ψ r (3ℓ²ψ − 1) e^(2σ)/4 |
| GH, σ_uv | e^(2σ)ψ(1 − 9ℓ²ψ + 9ℓ⁴ψ²)/4 − 4πG ε² φ_u φ_v + 64π²G²ℓ²ε³e^(−2σ)T_uu T_vv |

Проверка против `g_engine2d.py`: отношения выражений Эйлера–Лагранжа к этим формам равны 2, −2, −4, −2 для n = 1…5 на произвольном фоне вне решений (точная рациональная арифметика). Предел ОТО совпал с учебным. Тождество Бьянки выполнено для общей h.

## Шаг 1. Обобщённое соотношение DTR (выведено и посчитано)

Для двух тонких нулевых оболочек, пересекающихся при r₀:

∫ от M_A до M_B dM/f(M, r₀) = ∫ от M_C до M_D dM/f(M, r₀).

В ОТО это даёт классическое f_A f_D = f_B f_C. В башне классическое соотношение неверно: σ в точке столкновения испытывает скачок.

Проверка прямым расчётом двух толстых пылевых оболочек (3 M☉, пересечение при r₋ + 0.047ℓ):

| Ширина оболочек | Ошибка обобщённого DTR | Ошибка классического DTR |
|---|---|---|
| 0.08 | 3.7·10⁻³ | 19 % |
| 0.04 | 1.8·10⁻³ | 19 % |
| 0.02 | 9.2·10⁻⁴ | 18 % |

Ошибка обобщённого соотношения убывает линейно с шириной.

Точка пересечения стремится к r₋ (|f_A| = 0.1·e^(−κ₋v)), входящая оболочка по закону Прайса с p = 12, доли энергии 10⁻² (посчитано):

| κ₋v | M_D/M, 3 M☉ | ℓ⁴K_D, 3 M☉ | M_D/M, 10 M☉ | M_D/M, 62 M☉ | M_D/M, 10⁶ M☉ |
|---|---|---|---|---|---|
| 40 | 5.03 | 14.50 | 17.9 | 24.2 | 17.2 |
| 160 | 148 | 23.53 | 132 | 138 | 135 |
| 1000 | 1308 | 23.95 | 1018 | 971 | 973 |
| 10000 | 14053 | 23.995 | 10743 | 10052 | 9971 |

- Масса расходится, но линейно по v, а не экспоненциально.
- Кривизна за обеими оболочками насыщается: ψℓ² → 1, ℓ⁴K → 24 снизу.
- Результат почти не зависит от силы потоков (проверено для 10⁻⁴ и 10⁻⁶).

## Шаг 2. Модель типа Ори (посчитано)

Входящий Вайдья-GH с хвостом Прайса плюс тонкая исходящая оболочка. Точное условие сшивки: dM₂/f₂ = dM₁/f₁ вдоль оболочки.

| Величина | 3 M☉ | 10 M☉ | 62 M☉ |
|---|---|---|---|
| Поздний наклон dM₂/dv, расчёт | 1.323 | 6.127 | 40.81 |
| То же, формула κ₋r₋⁵/(2\|1 − r₋²/ℓ²\|) | 1.333 | 6.170 | 41.08 |
| Момент насыщения κ₋(v − v₀), доля исходящей 10⁻² | 34 | 15.6 | 10.7 |
| То же, доля 10⁻⁸ | 53 | 34 | 27 |
| ∫R_v₂v₂ dv₂ (конечен) | 0.354 | 0.081 | 0.012 |
| max ℓ⁴K₂ | 23.98 | 23.996 | 23.999 |

Степенные законы за оболочкой: ε₂ ~ v^(−1.05), поток энергии T_v₂v₂ ~ v^(12.0), компонента Риччи R_v₂v₂ ~ v^(9.9). Ожидалось −1, 12, 10.

- Энергия оболочки растёт как e^(κ₋v) до u₂ ~ 1, дальше масса растёт линейно. Наклон не зависит от силы потоков.
- Горизонт Коши достигается при конечном регулярном времени v₂.
- Плотность энергии потока расходится неинтегрируемо. Компонента кривизны в регулярной системе расходится, но интегрируемо.

## Шаг 3. Полная эволюция в двойных нулевых координатах (посчитано)

Код: `i_kernel.c`, схема второго порядка. Статическое решение GH воспроизводится с порядком 2.005 и 2.001. Данные: хвост Прайса (p = 12) на первом исходящем луче, исходящий импульс на начальном входящем луче, оба луча внутри дыры. φ здесь — это √(4πG)·φ.

Максимум ℓ⁴K по сетке; κ₋(v − v_i) — число e-фолдов синего смещения (15.75 мкс для 3 M☉, 8.65 мкс для 10 M☉):

| e-фолды | Скаляр 3 M☉ (0.1; 0.02) | Скаляр 3 M☉ (0.03; 0.005) | Скаляр 3 M☉ (0.1; 0) | Пыль 3 M☉ | Скаляр 10 M☉ (0.1; 0.02) |
|---|---|---|---|---|---|
| 10 | 6.0 | 6.0 | 6.0 | 6.0 | 50.8 |
| 15 | 14.2 | 6.0 | 6.0 | 490 | 3.42·10⁸ |
| 20 | 2.23·10⁷ | 251 | 8.0·10⁴ | 1.21·10⁹ | 8.46·10¹⁵ |
| 25 | 1.75·10¹⁴ | 1.11·10⁹ | 5.9·10¹¹ | 7.83·10¹⁵ | 1.50·10²³ |
| 30 | 2.79·10²¹ | 1.27·10¹⁶ | 9.4·10¹⁸ | 8.91·10²² | не доверяю |
| 35 | 6.65·10²⁸ | 2.47·10²³ | 2.5·10²⁶ | 1.14·10²⁹ | не сошлось |

В скобках амплитуды (входящая; исходящая). Столбец (0.1; 0) — без исходящего импульса, только обратное рассеяние.

Сходимость:

| Проверка | Результат |
|---|---|
| Скаляр 3 M☉, три разрешения, max K при 35 e-фолдах | 6.72·10²⁸ / 6.68·10²⁸ / 6.65·10²⁸ |
| Медианный порядок сходимости (r, φ, M, ψ, ln K) | 2.0 |
| Разность ln K между средним и мелким, до 35 e-фолдов | ≤ 0.008 |
| Скаляр 10 M☉ | сходится до 30 e-фолдов; дальше нет, грубый прогон даёт NaN |
| Пыль, интегральная связь uu | 10⁻⁴ (до 38 e-фолдов), 2·10⁻² (44), убывает вчетверо при удвоении сетки |

Закон роста:

| Прогон | d ln K_max/d(κ₋v), расчёт | Формула 4 − 2p/(κ₋v) |
|---|---|---|
| Пыль 3 M☉, три набора | 3.07 / 3.24 / 3.22 | 3.25 |
| Скаляр 3 M☉, три набора | 3.30 / 3.22 / 3.30 | 3.25 |
| Скаляр 10 M☉, три набора | 3.37 / 3.43 / 3.42 | 3.44 |

Что происходит:
- На каждом исходящем луче кривизна растёт, пока масса на этом луче не насытится (u ~ 1). Потом она падает. Пики для пыли: 3.9·10³⁰, 2.3·10³², 9.5·10³⁴ на лучах u = 1.2, 0.5, 0.2.
- Чем слабее накопленный исходящий поток на луче, тем позже и выше пик. Максимум по сетке поэтому смещается к переднему краю исходящего потока и продолжает расти.
- Слабые возмущения хуже сильных. При амплитудах (0.03; 0.005) насыщение за 44 e-фолда не наступило вовсе (M/M₀ ≤ 1.06), а K дошёл до 6.9·10³⁰.
- ψℓ² остаётся меньше 1: максимум 0.9016 (3 M☉) и 0.9994 (10 M☉).
- Скалярные величины тоже растут (3 M☉, e-фолды 10 / 20 / 30 / 40): |(∇φ)²| = 0.27 / 3.1·10² / 1.0·10⁶ / 4.1·10⁹; ε²|(∇φ)²| = 0.023 / 26 / 8.8·10⁴ / 2.8·10⁸.

Порог 100/ℓ⁴ пройден между 15 и 20 e-фолдами для 3 M☉ (0.24–0.32 мс) и около 10–11 e-фолдов для 10 M☉ (около 0.09 мс).

## Шаг 4. Что испытывает падающий наблюдатель

Числа — вдоль исходящих лучей с аффинным параметром, скаляр 3 M☉, лучи u ≥ 0.1 (посчитано):

| Величина | Значение |
|---|---|
| Аффинное расстояние до горизонта Коши | 2.7–4.9 ℓ, конечно |
| Пик радиальной приливной кривизны ℓ²K₂ | 2.6·10¹⁴ – 7.3·10¹⁷ |
| Радиальный приливной импульс ∫K₂dλ | 2.1–2.7 (фон), 38.6 на луче u = 0.10 |
| Второй интеграл (деформация) | конечен, от −2.5 до −6 |
| Угловой импульс ∫R_λλ dλ | 140–396; второй интеграл 0.013–0.029 |
| Флюенс вещества ∫T_λλ dλ | 2.4·10³ – 6.9·10³, продолжает расти |

- Приливная деформация конечна: особенность слабая в смысле второго интеграла.
- Но это ударный слой. Скачок относительной скорости частей тела — порядка (2–40)·c·ξ/ℓ для размера ξ; для 10 M☉ импульс доходит до 360.
- Плотность энергии излучения и её интеграл расходятся. Гравитация это экранирует (G_eff = ε² → 0), само вещество — нет.
- Метрика продолжается через горизонт Коши только непрерывно. На горизонте M = ∞ и ψℓ² = 1 (полюс h), флюенс бесконечен. Продолжение уравнениями не определено.

## Флаги из декларации

| Флаг | Ответ |
|---|---|
| F1 функция массы | расходится; за тонкой оболочкой линейно по v |
| F2 энергия вещества | расходится, флюенс бесконечен |
| F3 компоненты кривизны в системе наблюдателя | расходятся; импульс и деформация конечны |
| F4 инварианты с производными | не считал |
| F5 проход ψℓ² через 1 | нет в сходящихся прогонах |
| F6 продолжимость | только C⁰, продолжение не определено |

## Что это меняет в мосте

- Оценка «C2 (GH): проход с условиями» сужается: ℓ⁴K ≤ 24 верно для вакуума и одного потока, но не для двух.
- «D9 частично починен» снимается. GH проваливается по тому же признаку, по которому закрыли кандидата B.
- Условие судьи раунда 3 «GH — мост для ядра, если выдержит внутренний горизонт» не выполнено.
- Числа κ₋/κ₊ = 4.44 / 23.0 / 162 / 2.7·10⁶, sup ℓ⁴K = 24 для вакуума, M_crit, ℓ и внешние тесты остаются.

## Что не проверено

- Контрольного прогона ОТО тем же кодом нет. Что GH до насыщения растёт быстрее ОТО — вывод из формулы.
- Судьба кривизны за фронтом насыщения на больших временах. Масштабирование Ори даёт остаточный степенной рост при сохраняющемся исходящем потоке; прогон показывает только спад в 10 раз за 6 e-фолдов. Возврат к 24 не показан.
- Передние слои исходящего потока (u ≤ 0.05 после 25 e-фолдов) испорчены ошибкой усечения: она действует как ложный исходящий поток +2.8·10⁻⁶·(h/0.01)²·e^(κ₋v). Неограниченный рост там — аналитический довод, а не сошедшееся число.
- 10 M☉ после 35 e-фолдов не сошлось. 62 и 10⁶ M☉ есть только в шагах 1–2; для 10⁶ M☉ степенные законы Ори в прогоне не видны.
- Хвост Прайса задан как данные внутри дыры; рассеяние снаружи не считалось.
- Интегралы наблюдателя взяты вдоль нулевых лучей, не вдоль времениподобных геодезических.
- Оценка высоты пика [E_u·(v_s/v_i)^p/e²]² верна только по порядку (расхождение 10¹–10^3.5).
- Литература не прочитана (arxiv.org закрыт). Утверждения Фролова–Зельникова (2601.01861, «нет инфляции массы») и Ди Филиппо–Кубизняка–Шринивасана («нет тонких нулевых оболочек») не проверены; в двумерной теории функция массы растёт без предела.
- Несферические возмущения, вращение, четырёхмерная реализация не затронуты.
- Независимо этот расчёт никто не пересчитывал.

Отступления от декларации (правило решения не менялось): входящие данные — хвост Прайса, а не компактный импульс; исходящий поток начинается с первого луча сетки; ядро кода дважды правилось после статического теста (правило средней точки на рёбрах; переменная e^(−2σ)r_u вместо r_u; калибровка e^(−2σ)r_u = −1/2 на первом луче).

## Файлы

Все в `/home/user/vmf/research_notes/session_2026_12_new_sector/I_inner_horizon/`:
- `declared.json` — правило решения, записано первым;
- `i0_field_equations.py` / `.json` — уравнения и проверка против двумерного действия;
- `i_kernel.c`, `i_lib.py` — код эволюции и начальные данные;
- `i1_tests_static.py` / `.json` — статический тест, горизонты, κ;
- `i2_dtr.py` / `.json` — обобщённое DTR, проверка, таблицы;
- `i3_ori.py` / `.json` — модель Ори;
- `i4_dust_twoflux.py` / `.json`, `i4b_constraint_check.py` / `.json` — два гладких пылевых потока, проверка связей;
- `i5_scalar.py` / `.json` — скалярное поле, 3 и 10 M☉, сходимость;
- `i6_collect.py`, `summary.json` — сводка и вердикт.

Файлов .md не создавал, других каталогов не трогал, коммитов не делал.

## Правило решения

Written in /home/user/vmf/research_notes/session_2026_12_new_sector/I_inner_horizon/declared.json at 18:10:51, before the first script (18:19). PASS: with two crossing fluxes all curvature invariants (K, R, R_mn R^mn, psi, K2) stay bounded by O(100)/ell^4 uniformly in advanced time. FAIL: any curvature invariant grows without bound, growth law stated. OPEN: only steps 1-2 done and inconclusive, or step 3 not convergent. Flags F1-F6 (mass function, matter energy, frame curvature, derivative invariants, psi ell^2 through 1, extendibility) are reported separately; infinite tidal deformation would also give FAIL.

Outcome: FAIL. Steps 1-2 (thin shells) alone would have looked like PASS (K ell^4 < 24 behind the shells). Step 3 (smooth fluxes, convergent) shows K ell^4 growing like exp(4 kappa_minus v) v^(-2p) in the zone where both fluxes overlap and the outgoing one has not yet saturated.

Limits of the FAIL claim: unbounded growth is measured over 20 e-folds only (14 to 6.7e28) and argued analytically beyond that. On a fixed outgoing ray K has a finite peak. The declaration honestly notes that a paper expectation existed before computing; that expectation (saturation at the de Sitter value) turned out wrong for smooth fluxes.

## Якоря

KEPT (not touched by this task):
- A1/B1: rho_c = 1.4292e11 MeV^4, ell = 2.2017 km (inputs).
- B2: M_crit = 1.9369 Msun (static Hayward).
- Horizon numbers of G and its verifier: r_plus/r_minus and kappa_minus/kappa_plus = 4.44 / 23.0 / 162 / 2.7e6, recomputed here.
- sup ell^4 K = 24 for the vacuum and for one flux (Vaidya-GH); re-derived, K(u) = 12 u^2 (2u^4 - 2u^3 + 18u^2 - 4u + 1)/(1+u)^6.
- psi ell^2 < 1 for any finite positive mass function; the pole of h is reached only at M = infinity.
- Exterior tests C3, C5, C6 of GH: unaffected.

WITHDRAWN OR NARROWED:
- "C2 (GH): ell^4 K <= 24 at any mass" holds only where the curvature is a function of u alone, i.e. vacuum and single-flux regions. With two overlapping fluxes it is false: K ell^4 reaches 6.7e28 (3 Msun) and 1.5e23 (10 Msun) in converged runs.
- "D9 inner horizon: partially fixed in GH" is withdrawn. GH fails by the same criterion that closed candidate B (kappa_minus > kappa_plus), and before saturation its two-flux curvature term exp(4 kappa_minus v) is steeper than the GR-type term exp(2 kappa_minus v) contained in the same formula.
- "GH is the bridge for the core" (round-3 judge, conditional on the inner horizon): the condition is not met. C10 = FAIL.
- The classical DTR relation f_A f_D = f_B f_C does not hold in the tower (18-19 % off in the test); it is replaced by Int dM/f.

UNVERIFIED LITERATURE (arxiv.org blocked, not read):
- Frolov-Zelnikov 2601.01861, "no mass inflation": in this 2D theory the mass function does grow without bound, linearly instead of exponentially behind a thin shell. Whether this contradicts the paper cannot be said without reading it.
- Di Filippo-Kubiznak-Srinivasan, "no null thin shells": here thin shells are used only as limits of thick ones; the limit exists for M, while the metric function sigma jumps at the collision.

## Не проверено

- No GR control run with the same code. The statement that GH grows faster than GR before saturation is derived from the formula only.
- Late-time fate behind the saturation front. Ori-type scaling suggests residual power-law growth K2 ~ v^(p-3) if the outgoing flux persists; the runs show only a decline by a factor 10 over 6 e-folds after the peak. Return to the de Sitter value 24 is not demonstrated.
- Leading layers of the outgoing flux (u <= 0.05 for kv >= 25) are dominated by truncation error and are not trusted. Unbounded growth there is an analytic argument, not a converged number.
- 10 Msun is not converged for kv >= 35 (the coarsest run gives NaN). 62 and 1e6 Msun were done only in steps 1-2, not in the full evolution.
- For 1e6 Msun the Ori power laws are not visible within the run (v0 = 1/kappa_plus = 2.7e6 ell); only the linear slope was checked.
- The Price tail is imposed as data on an outgoing ray inside the hole; scattering outside the horizon is not evolved. Both initial rays are inside the black hole.
- Observer quantities are integrated along outgoing null rays with an affine parameter, not along timelike geodesics; a finite boost factor is not included.
- F4 (first-derivative curvature invariants) not computed.
- Extension beyond the Cauchy horizon not constructed.
- Non-spherical perturbations, rotation, and the 4D realisation: nothing. The whole result lives in the 2D spherically reduced action, checked up to n = 5 and by the closed form of the field equations.
- Peak-height estimate [Eu (v_s/v_i)^p/e^2]^2 is order-of-magnitude only (off by 10^1-10^3.5; dependence on eta_in not included).
- Nobody recomputed this task independently.
- Deviations from declared.json (decision rule unchanged): (a) ingoing data is a Price-type tail, not a compact pulse; (b) the outgoing flux starts at the first ray of the grid; (c) the kernel was changed twice after the static test (edge-midpoint rule to fix first-order convergence; variable e^{-2s} r_u instead of r_u; gauge e^{-2s} r_u = -1/2 on the first ray).
