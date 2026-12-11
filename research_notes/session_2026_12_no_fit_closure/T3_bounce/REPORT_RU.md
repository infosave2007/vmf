# T3_bounce: вердикт NO_GO_PROVED (проверка: CONFIRMED_WITH_CAVEAT)

## Итог исполнителя

Отскок и rho_c из полей NVG не следуют. Это доказано тождествами, перебор только подтверждает. Значит, кускутон в NVG может быть только добавленным сектором. Критерии B1–B6 записаны в declared.json до расчёта и потом не менялись. Главное тождество (sympy, остаток 0): для любой конфигурации бозонных полей T_kk = (k·dW)^2 + W^2 (k·g)^2 + |E_perp + n x B|^2 >= 0. Потенциал U(W) в это выражение не входит. У тепловой и нуклонной жидкости rho+p = Ts + mu n >= 0. Из минисуперпространства с лапсом получено dH/dt = -(Wdot^2 + W^2 g0^2 + (rho+p)_fluid)/(2M^2) <= 0, поэтому в плоской FLRW отскока нет: 300 случайных прогонов, 0 смен знака H, max(dH/dt)/(rho/2M^2) = -0.00116. Кандидат (a): при восстановлении W -> 0 член U(0) входит в H^2 со знаком плюс. Закону отскока нужен член -rho^2/rho_c: при rho = rho_c/2 отношение NVG/закон равно -4.00 для U_W(0) и -1.05 для W0^4. Кроме того, спинодаль T0 = 900.4 МэВ выше T_eq = 290–362 МэВ, а при T0 излучение превышает U(0) в 38–93 раза. Кандидаты (b) и (c): после исключения W получается P(X) = W0^2 X + X^2/lambda с P_X = W^2 >= 0. В общем виде P = sup_s[sX - U(sqrt s)], а такая функция выпукла и не убывает при любых связях и в любом их пределе. Ветвь кускутона -mu2 sqrt(2X) требует P_X < 0, то есть W^2 < 0 (духовый знак). Ветвь +mu2 sqrt(2X) вогнута. Обе вне семейства NVG. Контроль (d), замкнутая Вселенная: у вершины W = 0 усреднённое уравнение состояния даёт универсальный максимальный рост a_max/a_b = 1.0566. Это проверено прямым решением: 1.0355 против 1.0353. Получается колебание около статической вселенной Эйнштейна радиусом c/H_U = 2.20 км (тот же ell, что при rho_c = U_W(0)), а не отскок. Ветвь с большим полем растёт в 10 раз только при W_b >= 5.84 M и rho_b >= 304 M^4. Это планковская плотность, заданная начальными данными. REPORT_RU.md записать не удалось: инструмент Write отклонил файл отчёта для субагента. Полный текст отчёта на русском приведён ниже в open_issues и key_numbers. Оркестратор может сохранить его в T3_bounce/REPORT_RU.md.

## Ключевые числа

Входы: W0 = 859 МэВ, lambda = 1.05, g_s = 1.09304, q_phi = 0.911059, g_omega = 10.12, M_red = 2.4353e21 МэВ, U(0) = 1.4292e11 МэВ^4.
| Величина | Значение |
|---|---|
| Остатки sympy: Фридман, Райчаудхури, T00, NEC | 0 / 0 / 0 / 0 |
| Плоская FLRW: прогонов / смен знака H / max dH/dt/(rho/2M^2) | 300 / 0 / -1.16e-3 |
| Нарушение связи Фридмана / рост плотности | <= 1.6e-8 / до 1e8 rho0, границы нет |
| Тепловая кривизна в нуле, ед. T^2: скаляр / вектор / нуклоны | 0.350 / 0.208 / 0.398 |
| Спинодаль T0 | 900.4 МэВ |
| T_eq (rho_rad = U(0)) при g* = 25.25 / 47.5 / 61.75 | 362 / 309 / 290 МэВ |
| rho_rad(T0)/U(0) | 38 / 72 / 93 |
| 2E/lambda (сила перехода) | 0.115, слабо первого рода |
| Тахионное время / хаббловское время при U(0) / m/H | 7.5e-25 с / 7.34e-6 с / 9.8e18 |
| Поправка NVG / член закона при rho_c/2 | -4.00 (U_W(0)), -1.05 (W0^4) |
| P(X) NVG | W0^2 X + X^2/lambda, P_X = W^2, c_s^2 = (lambda W0^2 + 2X)/(lambda W0^2 + 6X) |
| Окно нарушения SEC в замкнутой Вселенной, rho/U(0) | [0.975, 1.019] |
| Макс. рост a_max/a_b у вершины (универсально) | 1.0566 (проверка 1.0355 против прямого 1.0353) |
| Прямой рост у вершины при dW = 1e-6 и M/W0 = 3 / 10 / 30 | 9.36 / 1.33 / 1.07 (при физическом M/W0 = 2.8e18 стремится к пределу ~1.04) |
| Порог роста в 10 раз для большого поля | W_b/M = 5.83–5.84, rho_b = 304 M^4 = 7.5e76 U(0) |
| P_zeta при W = 2 sqrt2 M | 0.071 (наблюдается 2.1e-9) |
| Петлевая поправка к кривизне при rho = U(0) | 1.0e-76 |

## Открытые вопросы

ТЕКСТ ОТЧЁТА (для T3_bounce/REPORT_RU.md):
# T3. Отскок из полей NVG без добавленного сектора
Вердикт: NO_GO_PROVED. Критерии B1–B6 записаны в declared.json заранее и не менялись.
Теорема. T_kk = (k·dW)^2 + W^2(k·g)^2 + |E_perp + n x B|^2 >= 0 для любых полей. U(W) сюда не входит. У жидкости rho+p = Ts + mu n >= 0. В плоской FLRW dH/dt = -(Wdot^2 + W^2 g0^2 + (rho+p)_fl)/(2M^2) <= 0, поэтому отскока нет.
| Критерий | Итог | Основание |
| B1 плоский отскок | FAIL | тождество, 0 смен знака из 300 |
| B2 rho_c | FAIL | rho >= 0, rho+p >= 0; +U(0) вместо -rho^2/rho_c |
| B3 NEC | FAIL | T_kk есть сумма квадратов |
| B4 k-эссенция/кускутон | FAIL | P_X = W^2 >= 0, P выпукла; -mu2 sqrt(2X) требует W^2 < 0 |
| B5 W -> 0 | FAIL | T0 = 900 МэВ > T_eq = 290–362 МэВ; знак плюс |
| B6 замкнутая Вселенная | FAIL | рост <= 1.057 или rho_b >= 304 M^4 из начальных данных |
Следствие: отскок H^2 = rho(1 - rho/rho_c)/(3M^2) — гипотеза с отдельным сектором. Его rho_c — новый вход, который нельзя вывести из U_W(0) или W0^4. Цифры кольца вселенных (T_max, 4.2 нГц) остаются условными.
Побочный результат: единственное место, где U(0) выступает как плотность поворота, — замкнутая микровселенная радиусом 2.20 км (= ell_NVG). Она колеблется около статической вселенной Эйнштейна с ростом не больше 5.7%.
Изменение метода: оценку M6 по тахионному времени заменило усреднённое уравнение состояния. Причина: поле каждое колебание возвращается к вершине. Критерии не менялись, поэтому declared_v2 не нужен.

ОТКРЫТЫЕ ВОПРОСЫ:
1. Квантовые нарушения NEC (Казимир, сжатые состояния) локальны, ANEC для свободных полей выполняется. Петлевые поправки при U(0) порядка 1e-76. Строгого доказательства для взаимодействующей теории нет.
2. Тензор Дирака поточечно не положителен; теорема использует тепловые или равновесные состояния нуклонов.
3. T0 = 900 МэВ находится вне области применимости адронной эффективной теории (там уже деконфайнмент КХД). Это внутреннее число NVG.
4. Отскок возможен только с добавкой к действию: кускутон с P_X < 0 на ветви отскока, неминимальная связь xi W^2 R (по грубой оценке, не расчёту, нужен |xi| ~ M^2/W0^2 ~ 1e37) или модифицированная гравитация. Ни одна добавка не проверялась.
5. Решение о сохранении REPORT_RU.md остаётся за оркестратором: Write отклонил этот файл.

## Независимая проверка

I recomputed the key results with my own code, using methods different from the worker's: /home/user/vmf/research_notes/session_2026_12_no_fit_closure/T3_bounce/verify/v3_independent.py, output in v3_independent.json in the same folder.

Recomputed results, all matching the worker:

(V1) NEC identity. I built T_mu_nu numerically (the worker used sympy) for 20000 random configurations. U was given either sign, and E, B, dW, g and null k were random. T_kk matches (k.dW)^2 + W^2(k.g)^2 + |E_perp + n x B|^2 to 4e-14 relative, and min T_kk is greater than 0. The T00 check gives 0. The vector sign convention is consistent.

(V2) Thermal coefficient. I rederived it from the mass-matrix trace: O(2) scalar gives 4 lambda W^2, the 3-polarisation vector gives 3 q^2 W^2, and 2 Dirac nucleons give 8 g_s^2 W^2/48. This gives c_T = 0.47787 and T0 = 900.36 MeV. T_eq = 362 / 309 / 290 MeV and rho_rad(T0)/U0 = 38.2 / 71.9 / 93.4. 2E/lambda = 0.1146. H_U = 8.963e-17 MeV, which gives ell = 2.2017 km. m/H = 9.82e18.

(V3) k-essence. A numeric Legendre sup over s reproduces P = W0^2 X + X^2/lambda to 6e-6 for lambda in {0.01, 1.05, 100}. min P_X = 1.001 and P_XX >= 0. The -mu2 sqrt(2X) branch has rho+p = -mu2 sqrt(2X) < 0, which no NVG state can supply.

(V4) Flat FLRW, including the Gauss-eliminated stiff vector and the nucleon term g_s W n_B:
- Over 1e5 random states, max of -(rho+p)/rho is -9.6e-10. It is never positive, so dH/dt <= 0, with equality only for a pure vacuum state.
- In 60 independent contracting ODE runs there were 0 sign changes of H.

(V5) Closed universe:
- I recomputed the averaged equation of state by time-integrating the oscillator, a different method from the worker's quadrature.
- The SEC window edges come out at w(0.975) = -0.334 and w(1.0185) = -0.336.
- Growth from e_b = 1 - 1e-4 is 1.0359 against the worker's 1.0355. The maximum is 1.0563 at e_b = 1.018, against the worker's 1.0566.
- Direct full ODE runs give 1.0350 at M/W0 = 30 and 1.0355 at M/W0 = 100, so the result is universal as claimed.

(V6) Large-field closed threshold. In scale-free units I get W_b/M = 5.829 and rho_b = 303 M^4, against the worker's 5.836 and 304.

(V7) P_zeta = 0.0709 and the loop term = 1.03e-76. The M8 ratios -4.00 and -1.05 are trivially correct, since the ratio is -4 U0/rho_c.

I also checked the M1 minisuperspace Lagrangian by hand (EH sign, lapse, fluid -N a^3 rho_f, Gauss term) and the k-essence algebra, including c_s^2. Both are correct.

No unit or sign errors found. M_red = 2.4353e21 MeV, and U0 = lambda W0^4/4 = 1.4292e11 MeV^4.

The action used matches verification/contracts/source_complete_action.md, which contains no Proca term, cuscuton or non-minimal coupling. The contract also states that at n_B > 0 the homogeneous energy diverges as W^-2, so no finite-energy W = 0 state exists. The worker did not use this point; it further closes candidate (a) at finite density.

T3 made no edits in verification/. The modified verification files all have mtimes of 12:57–12:58, after T3 finished at 12:39, and they belong to the frontier audits, so they are not T3's. They were not rechecked here.

Caveats:

(1) The declared verdict rule overlaps. PARTIAL is defined as "a bounce exists only in a restricted geometry (closed) or only with an initial-data-dependent scale". The worker's own M6 large-field closed solution is exactly that: W_b >= 5.83 M, rho_b ~ 304 M^4, growth of 10x or more on both sides. NO_GO_PROVED holds literally because B6 is defined to require an action-fixed density. The worker did not discuss the PARTIAL overlap. The honest statement is:
- No flat bounce and no rho_c follow from NVG; these are identities.
- The cuscuton/rho_c law is necessarily an added sector.
- Closed-universe GR bounces do exist, but only at Planckian density set by initial data, outside the EFT.

(2) B5 rests mainly on the + sign of U(0) in H^2, which is an identity. The T0 > T_eq part is a one-loop high-T estimate at T ~ 900 MeV, outside hadronic validity; the worker flags this.

(3) The claims hold at the level of classical fields plus an equilibrium fluid. Quantum NEC violations and non-equilibrium Dirac stress are flagged as open, not proved.

Correct statement: within the bound NVG action minimally coupled to GR, dH/dt = -(Wdot^2 + W^2 g0^2 + (rho+p)_fluid)/(2M^2) + k/a^2, and T_kk >= 0 is an identity with U absent from it. Hence there is no flat bounce and no maximal density rho_c, and the repository bounce law requires an added sector.

## Была ли подгонка

Nothing was fitted. All parameters are fixed inputs: W0, lambda, g_s = M_N/W0, q_phi = m_omega/W0, g_omega, G_N. The timestamps are consistent with criteria written first: declared.json 12:28, symbolic 12:30, numeric 12:37, collect 12:39. Thresholds were applied as declared. There are three disclosed or minor deviations made after seeing results, none of which changes a verdict:
(a) The M6 tachyon-time estimate was replaced by an averaged-EOS method after the direct runs. This was disclosed, and the criteria were not changed.
(b) An extra g* = 25.25 radiation value was added beyond the declared [47.5, 61.75]. It is the least severe case, and ratio 38 still fails.
(c) The M5 scale is rho/(2M^2), not H_scale^2. This is a factor 1.5 and irrelevant to the sign test.
In the B6 hilltop runs at small M/W0 (for example M/W0 = 3, giving 9.36x), the large growth comes from unphysical H/m. The worker correctly extrapolated to the physical limit of about 1.04, which I confirmed independently at M/W0 = 100 (1.0355).

## Файлы

/home/user/vmf/research_notes/session_2026_12_no_fit_closure/T3_bounce/declared.json (критерии до расчёта, без изменений)
/home/user/vmf/research_notes/session_2026_12_no_fit_closure/T3_bounce/t3_symbolic.py -> t3_symbolic.json (M1 минисуперпространство, M2 ковариантное NEC, M3 k-эссенция и цели кускутон/DBI)
/home/user/vmf/research_notes/session_2026_12_no_fit_closure/T3_bounce/t3_numeric.py -> t3_numeric.json (M4 восстановление, M5 перебор в плоской FLRW, M6 и M6b замкнутая Вселенная с усреднённым уравнением состояния, M7 оценки, M8 знак и степень)
/home/user/vmf/research_notes/session_2026_12_no_fit_closure/T3_bounce/t3_collect.py -> t3_results.json (сводка и оценка B1–B6, вердикт)
REPORT_RU.md НЕ записан: инструмент Write отклонил файл отчёта от субагента. Текст отчёта приведён в open_issues. verification/ не изменялся.
