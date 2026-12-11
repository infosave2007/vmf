КАНДИДАТ B: эффективный голономный (полимерный, LQC/AOS) сектор. Единственный масштаб: gamma^2 Delta = ell^2 = 3c^2/(8 pi G rho_c), где rho_c = U_W(0).
Файлы лежат в /home/user/vmf/research_notes/session_2026_12_new_sector/B_polymer/:
- declared.json (записан до расчётов);
- скрипты b1–b5 и их *_results.json;
- summary.json.

1. Космология.
- Из mu-bar гамильтониана символьно выведено H^2 = (8piG/3) rho (1 - rho/rho_c), невязка 0.
- rho_c = 3/(8piG gamma^2 Delta) = U_W(0). Gamma и Delta по отдельности не входят, нового числа нет.
- Численный отскок: rho_max/rho_c = 1 - 1e-5. K на отскоке = 27, 48 и 108 ell^-4 (пыль, излучение, жёсткая материя).
- BBN: dH/H = 1.2e-11. Сегодня rho/rho_c = 2.6e-46.

2. Недра (AOS, точные условия на площадь плакетов, без разложения по большой массе).
- Kretschmann ограничен: K_max = 2.4e3–7e3 ell^-4.
- R_T = (0.37–0.72) M^(1/3).
- Белая дыра сильно асимметрична: M_WH/M = 15, 9.2, 4.3 и 2.2 для 1.5, 3, 15 и 150 Msun.
- db, dc из Frontier 47 нарушают условия AOS: плакет сферы у него 2 pi ell^2. Отсюда K = 146 вместо примерно 3e3–5e3.
- Значит, выбор конвенции плакета — дискретная неоднозначность, она меняет K в 20–30 раз.

3. Внешность.
- AOS: g_tt ~ r^(2 eps), eps = sqrt(1+db^2) - 1.
  - Солнце: eps = 0.108, Cassini нарушен в 4.7e3 раз, добавочное ускорение около 6e4 м/с^2 на 1 а.е.
  - 15 Msun: eps = 0.033.
  - Итог: FAIL (подтверждает Frontier 48).
- mu_0: eps не зависит от массы. Cassini требует d < 6.8e-3, это новое число: FAIL.
- BV mu-bar KS: ell*H_A расходится на любом горизонте. Получаются квантовые эффекты при малой кривизне в слое толщиной около ell: неприемлемо.
- Решение — mu-bar + квантовый Оппенгеймер–Снайдер (qOS), он же вакуум KSWE:
  - f = 1 - 2M/r + 4 ell^2 M^2/r^4. Коэффициент alpha = 4 ell^2 фиксирован, нового числа нет.
  - gamma_PPN = beta = 1 точно.
  - Поправки: 4e-24 на 1 а.е., 7e-23 у Меркурия, 8e-22 для LLR.
  - Сдвиги QNM и тени: 1.7e-3 (10 Msun), 4e-5 (62 Msun).
  - K не больше 360/ell^4 при любой массе.
  - Горизонт есть только при M ≥ 2.30 Msun. Предсказание: чёрных дыр легче 2.3 Msun нет. GW230529 и GW190814 этому не противоречат.

4. Главная проблема — судьба недр неоднозначна.
- (A) Статическое продолжение: отскок внутри r_-, белая дыра во «следующей вселенной», M_WH = M. Риск: неустойчивость горизонта Коши (mass inflation).
- (B) Ударная волна, как у Husain–Kelly–Santacruz–Wilson-Ewing.
  - Время жизни T = 8 pi M^2/(3 ell c), проверено интегралом Ренкина–Гюгонио.
  - 10 Msun: 2.6 мс. Sgr A*: 16 лет. Это исключено наблюдениями сразу.
  - Мой прямой численный расчёт ударной волны сошёлся только для M = 2 ell (около 9.6 M^2). При M ≥ 3 ell он ненадёжен из-за накрутки ветви theta. Поэтому опираюсь на оценку Ренкина–Гюгонио.

5. Устойчивость.
- В подходах dressed metric и hybrid возмущения гиперболичны, гостов нет, c = 1.
- В подходе deformed algebra c_s^2 = 1 - 2rho/rho_c < 0 в течение примерно 7.3 мкс. Это смена сигнатуры.
- Ковариантного устойчивого действия нет: mimetic-реализация LQC нестабильна.
- Полярный гравитационный сектор чёрной дыры не определён.
- В ядрах нейтронных звёзд rho/rho_c = 0.04–0.065, то есть поправки к M-R на уровне нескольких процентов. Это риск, но и тест.

| Критерий | Итог | Кратко |
|---|---|---|
| C1 | PASS | отскок при U_W(0), выведен точно |
| C2 | PASS | K ≤ 360/ell^4 (qOS) или 7e3/ell^4 (AOS); судьба посчитана, но не единственна |
| C3 | OPEN | qOS (A) проходит всё; (B) катастрофа (мс-времена жизни); AOS и mu_0 — FAIL |
| C4 | OPEN | dressed/hybrid OK; deformed — смена сигнатуры; ковариантного действия нет; горизонт Коши |
| C5 | PASS | c_T = 1, или отклонение около 1e-46 |
| C6 | PASS | 1.2e-11 |
| C7 | PASS | для mu-bar + qOS; AOS и mu_0 требуют конвенции или числа |

ВЕРДИКТ: частичный успех. Один и тот же масштаб ell даёт точный космологический отскок при U_W(0), ограниченную кривизну коллапса для любой массы и, в статической ветви qOS, внешность, проходящую все тесты Солнечной системы, EHT и LIGO. Свободных чисел нет. Но сектор не замкнут:
(i) эффективная теория не выбирает между статическим продолжением и ударной волной, а вторая ветвь при ell = 2.2 км исключена с огромным запасом;
(ii) ковариантного устойчивого действия нет, поэтому C4 открыт.
Глобальные внешности AOS, mu_0 и BV исключены. Рабочая конструкция — только mu-bar космология + qOS. Её недоказанные допущения: статическое продолжение физично, а горизонт Коши устойчив.

## Действие

Effective (not covariant) polymer sector, one scale ell^2 = gamma^2 Delta = 3c^2/(8piG rho_c), rho_c = U_W(0) = lambda W0^4/4. (1) Cosmology (mu-bar): H_eff = -(3 v/(8piG ell^2)) sin^2(ell beta/gamma) + rho v, giving H^2 = (8piG/3) rho (1-rho/rho_c). (2) Spherical collapse, KSWE/qOS form in Painleve-Gullstrand gauge: d_t B + d_x[x^3 sin^2(ell B/x^2)/(2 ell^2)] = 0, with dust velocity v = x sin(2 ell B/x^2)/(2 ell). (3) Vacuum: f(r) = 1 - 2GM/(c^2 r) + 4 ell^2 (GM/c^2)^2/r^4 = 1 - 2GM/(c^2 r) + (3/(2pi rho_c)) (GM)^2/(c^4 r^4) in G=c=1 form, i.e. alpha = 4 ell^2. (4) Alternative interior, AOS: b -> sin(db b)/db, c -> sin(dc c)/dc, with 4pi db^2 p_c|_T = ell^2 and 2pi db dc |p_b|_T = ell^2 (gamma absorbed). Rejected because its exterior fails C3.

## Ключевые числа

ell = 2.2017 km; ell/c = 7.344 microseconds; rho_c = 1.4292e11 MeV^4 = 1.86e4 MeV/fm^3 = 3.32e16 g/cm^3 = 124 times nuclear saturation. Bounce K = 27/48/108 ell^-4 for dust/radiation/stiff matter. Horizon only for M >= 2.296 Msun (3.39 km). qOS: K at most 360 ell^-4 = 15.3 km^-4 for every mass, R_b = (2 M ell^2)^(1/3), M_WH = M (fate A); r_+/(2M)-1 = -5.7e-3 at 10 Msun. Shock lifetime T = 8pi M^2/(3 ell c): 0.15 ms at 3 Msun, 2.6 ms at 10 Msun, 0.1 s at 62 Msun, 16 yr for Sgr A*, 3.7e7 yr for M87*. PPN gamma-1 = 0; correction 4.3e-24 at 1 AU. QNM/shadow shift 1.7e-3 (10 Msun), 4.3e-5 (62 Msun). AOS exact: db = 0.26 and dc = 0.12 at 15 Msun; K_max = 2.4e3-7.0e3 ell^-4; M_WH/M = 2.2-15; exterior eps(Sun) = 0.108, Cassini factor 4.7e3. Frontier 47's 146 ell^-4 comes from a 2pi ell^2 sphere plaquette. mu_0 Cassini bound: d < 6.8e-3. BBN dH/H = 1.2e-11. c_T-1 today about 2.6e-46. Deformed-algebra Euclidean window about 7.3 microseconds. Neutron-star cores rho/rho_c = 0.04-0.065, so corrections of a few percent to the M-R relation.

## Независимая проверка (CONFIRMED_WITH_CAVEAT)

I checked everything with my own code in research_notes/session_2026_12_new_sector/B_polymer/verify/ (scripts v1-v4, results v*_results.json, verify_summary.json). I used different methods from the builder: closed-form LQC solutions in place of ODEs, the analytic AOS solution with sympy-derived curvature in place of ODE shooting, and my own Rankine-Hugoniot integral.

C1 PASS (confirmed). Units: ell = 2.20167 km, K_max = 0.6813/km, ell/c = 7.344 us. The exact solutions rho = rho_c/(1 + 6 pi G rho_c (1+w)^2 t^2) satisfy H^2 = (8piG/3) rho (1 - rho/rho_c) and continuity with residual exactly 0. Kretschmann at the bounce is exactly 27, 48 and 108 ell^-4 for w = 0, 1/3, 1. Only gamma^2 Delta enters.

C2 PASS only conditionally. The builder's PASS is too strong; I would call it OPEN.
- Confirmed: the qOS exterior has K(R_b) = 360/ell^4 exactly (sympy) for every M, and K decreases monotonically outward (checked for M = 0.3 to 1e4 ell). R_b = (2 M ell^2)^(1/3). M_min = 8/(3 sqrt 3) ell = 2.2956 Msun. R_b < r_- for M > M_min.
- Problem with fate B (shock): the RH setup has m jumping from 0 to M across the shock, so the whole mass sits in a thin shell. That gives delta-function density and distributional curvature, so Kretschmann is not bounded in fate B.
- Problem with fate A (static continuation): the matter must cross r_-. I computed kappa_- = 0.51, 2.31, 5.86 and 269 per ell for 3, 10, 62 and 4.3e6 Msun, against kappa_+ = 0.10, 0.037, 0.006 and 8.7e-8. So kappa_-/kappa_+ is about 5 to 3e9, and the mass-inflation e-fold time is 14, 3.2, 1.25 and 0.03 us. The only fate that passes C3 is therefore generically unstable.
- AOS: I reproduced the builder's db, dc, R_T, K_T and M_WH/M exactly at M = 1, 2, 10, 100 and 1000 ell. M_WH/M = 14.6, 9.2, 4.33, 2.17 and 1.47. K_T = 2.2e3-6.9e3 ell^-4.

C3 OPEN (agree).
- Static qOS exterior passes everything (all confirmed). g_tt g_rr = -1, and there is no M^2/r^2 term, so gamma = beta = 1. Relative corrections: 4.28e-24 at 1 AU, 7.37e-23 at Mercury, 7.57e-22 for LLR. Shadow / Re(omega) shifts: 1.66e-3 at 10 Msun, 4.3e-5 at 62 Msun, about 1e-14 for Sgr A*. r_+/(2M) - 1 = -5.65e-3 at 10 Msun.
- Shock branch: my RH integral gives T/(8 pi M^2/3) = 0.608, 0.797, 0.960, 0.9967 and 0.99997 for M = 2, 3, 10, 100 and 1e4 ell, identical to the builder. T = 2.6-2.8 ms for 10 Msun and 16 yr for Sgr A*, which is excluded.
- AOS: eps(Sun) = 0.1081 confirmed, so FAIL. The builder's "Cassini x4.7e3" actually understates it: an extra acceleration of about 6e4 m/s^2 at 1 AU is about 1e7 times the Sun's pull there. Strictly, AOS has no transition surface for a star, so applying it to the Sun is an extrapolation.
- mu_0 needs a new number d: FAIL.
- Extra point I found: the known anomaly-free (covariant) holonomy black hole of Alonso-Bardaji, Brizuela and Vera has gamma_PPN - 1 = lam^2/(1+lam^2). Cassini then needs lam^2 < 2.3e-5, a new number; tying r0 to ell for the Sun gives gamma - 1 of about 0.75. So the C3-passing exterior is the non-covariant, gauge-fixed (Painleve-Gullstrand) one.

C4 not passed. The builder's OPEN label is generous; under the declared pass rule it is effectively a FAIL.
- On FLRW, only the dressed-metric and hybrid approaches are healthy, and they are test-field quantizations, not an action.
- In the deformed algebra, c_s^2 = 1 - 2 rho/rho_c gives a Euclidean window of 4/(3(1+w)) ell/c: 1.33 for dust, 1.0 for radiation (the builder's 7.3 us), 0.67 for stiff matter.
- No stable covariant action exists.
- Black-hole perturbations are undefined.
- The inner horizon is mass-inflation unstable on microsecond timescales (numbers above).
- No justified EFT cutoff is given.

C5 PASS (confirmed in dressed/hybrid; deformed c_T - 1 is about -2.6e-46 today).

C6 PASS. rho/rho_c = 2.474e-11 and dH/H = 1.24e-11 at 1 MeV.

C7 PASS with caveat. No continuous number is fitted; alpha = 4 ell^2 follows from Rdot^2 = (2M/R)(1 - rho/rho_c), which I derived independently. But the qOS/KSWE scheme is not in declared.json's schemes_to_test (the BV/CS/AOS variants and mu_0). It was picked after AOS failed C3, which is a post-hoc discrete structural choice. The fate A versus fate B choice is undetermined and decides C3.

### Найденные ошибки

1. b2: the AOS row at M = 1e4 ell (about 14910 Msun) is wrong, probably from inaccuracy in the long ODE integration.
   - Builder: db = 0.03527, dc = 0.006396, M_WH/M = 0.819.
   - Analytic AOS: db = 0.03308, builder-equivalent dc = 0.00727, M_WH/M = 1.206. M_WH/M falls monotonically toward 1.
   - Knock-on: "R_T = (0.37-0.72) M^(1/3)" should start at 0.396; the 0.37 came from that bad row. K_max (about 6.95e3) is unaffected.
   - The headline range (M_WH/M = 15, 9.2, 4.3, 2.2) is correct.
2. b3: the "extra Mercury precession about 7e-29 rad/orbit" carries a spurious extra factor M/r. For a 1/r^4 term with relative size 7.4e-23 the correct figure is 12 pi * 7.4e-23, about 2.8e-21 rad/orbit. Still negligible, so the conclusion stands.
3. C2 is overstated as PASS.
   - In fate B the whole mass ends up in the shock shell, giving distributional curvature, so Kretschmann is not bounded.
   - Fate A crosses a Cauchy horizon with kappa_-/kappa_+ from about 5 (3 Msun) and 63 (10 Msun) up to about 3e9 (Sgr A*): mass inflation on microsecond timescales.
   - "K <= 360/ell^4 for every mass" is true only for fate A, before any inner-horizon instability.
4. The AOS solar failure is understated as "Cassini x4.7e3". The implied acceleration eps c^2/r, about 6e4 m/s^2 at 1 AU, is about 1e7 times the Sun's gravitational pull there.
5. Missing point: covariance. The C3-passing qOS/KSWE vacuum comes from a gauge-fixed (Painleve-Gullstrand) polymerization. The same mu-bar idea in Kantowski-Sachs slicing (the builder's own b5) gives different physics. The known covariant holonomy black hole (Alonso-Bardaji-Brizuela-Vera) needs lam^2 < 2.3e-5, a new number, to pass Cassini.
6. b4: the direct numerical shock lifetime (9.6 M^2 at M = 2 ell) disagrees with RH (5.1 M^2) by a factor of about 1.9. The builder discloses this. The order-of-magnitude exclusion (milliseconds for 10 Msun) is robust.

Everything else was reproduced to all quoted digits:
- ell, BBN, today's rho/rho_c;
- the 27/48/108 bounce curvature;
- K(R_b) = 360 and M_min = 2.2956 Msun;
- PPN and LLR corrections, shadow and QNM shifts;
- the RH ratios;
- eps(Sun) = 0.108;
- the AOS rows at 1-1000 ell;
- the Frontier 47 plaquettes, 2 pi ell^2 for the sphere and 3.9-6.4 ell^2 for x-theta.

### Подгонка

No number was fitted after the fact.
- declared.json (13:45) predates every script (13:53 onward).
- ell comes only from rho_c = U_W(0), as the brief fixes it.
- gamma and Delta enter only as gamma^2 Delta, which I confirmed both in the closed-form cosmology and in the gamma-absorbed AOS rescaling.
- alpha = 4 ell^2 and M_min = (4/3)^(3/2) ell are derived, not chosen.
- AOS db and dc follow from the area-gap conditions; I re-solved them analytically and they agree.
- mu_0 is correctly flagged as needing a new number d < 6.8e-3.

Two post-hoc choices are discrete rather than numerical, and neither was pre-declared.
(a) The qOS/KSWE gauge-fixed scheme is not in declared.json's schemes_to_test. It was adopted after AOS failed C3.
(b) The static-continuation branch (fate A) was selected over the shock branch (fate B) because only fate A passes C3. The effective theory does not fix this choice, and fate A has a mass-inflation-unstable inner horizon.

The brief allows explicit structural assumptions, so C7 passes. But the overall "partial success" stands only under these two unproven assumptions, plus the lack of covariance. Overall verdict: the builder's conclusion is confirmed, namely that the sector is not closed, C3 and C4 are open, the cosmology works and AOS, mu_0 and BV are excluded, but C2 should be downgraded from PASS to conditional and C4 read as effectively failing.

Files are in /home/user/vmf/research_notes/session_2026_12_new_sector/B_polymer/verify/: v1_cosmo_units.py, v2_exterior.py, v3_aos_analytic.py, v4_f47_plaquettes.py, the v*_results.json files and verify_summary.json.
