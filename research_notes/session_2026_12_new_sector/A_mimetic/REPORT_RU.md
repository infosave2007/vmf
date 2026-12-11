# Кандидат A: миметический сектор с предельной кривизной

**Итог: FAIL.** Сектор даёт точный отскок с ρ_c = U_W(0) без новых чисел. Ядро чёрной дыры он не регуляризует. Возмущения градиентно неустойчивы.

Файлы лежат в /home/user/vmf/research_notes/session_2026_12_new_sector/A_mimetic/. Файл declared.json записан до расчётов. Скрипты a1–a5 сохраняют результаты в .json, сводка — в results.json.

## Действие

S_A = ∫√−g [λ_m (g^{μν}∂φ∂φ + 1) + F(□φ)], сигнатура (−+++).

F = (ρ_c/2)[1 + s²/2 − √(1−s²) − s·arcsin s], где s = □φ/K_max.

Единственный масштаб: ρ_c = λW0⁴/4. Отсюда ℓ = 2.2017 км и K_max = 0.6813/км.

При малых s F ≈ −ρ_c s⁴/48. Члена s² нет, поэтому G не меняется.

## Таблица критериев

| Критерий | Итог | Главное число |
|---|---|---|
| C1 отскок | PASS | закон H² = ρ(1−ρ/ρ_c)/3M² точен; невязка 0 (символьно) и 1.5e−12 (численно) |
| C2 ядро ЧД | FAIL | Кречман ∝ b⁻⁴ → ∞, ядро сингулярно |
| C3 внешние тесты | OPEN | Кассини 4e−17; центр звезды под вопросом |
| C4 устойчивость | FAIL | c_s² = −(2/3)ρ/ρ_c |
| C5 c_T | PASS | c_T = 1 точно |
| C6 BBN | PASS | δH/H = 1.2e−11 |
| C7 новые числа | PASS для базы | любой ремонт C4 требует нового числа |

## C1: отскок

- Удобная параметризация: □φ = K_max sin ψ.
- Тогда ρ/ρ_c = (1 − cos ψ)/2.
- Уравнение для ψ имеет постоянный коэффициент 2K_max/3. Поэтому переход через s = 1 гладкий.
- Две ветви arcsin отличаются на член ∝ □φ. Это полная производная, и действие определено корректно.

## C2: ядро чёрной дыры (Кантовский–Сакс)

- Старт со слоя r = 0.75 r_s. Там χ = 0, и данные ОТО точны.
- След расширения ограничен: |χ| ≤ K_max. Сдвиг (shear) не ограничен ничем.
- χ осциллирует около 3200 раз, и частота осцилляций растёт.
- Радиус сферы b падает до нуля за конечное собственное время. При этом b·θ_b → −1/√3, а a ∝ b⁻².
- Кречман растёт как b⁻⁴, в ОТО — как b⁻⁶. При b = 2.5e−4 км он уже 2.4e17/ℓ⁴.
- Минимального радиуса нет, белой дыры нет, новой области нет.

| M, M☉ | b, где включается предел, км | время от горизонта до сингулярности, с | то же в ОТО, с |
|---|---|---|---|
| 2 | 1.85 | 3.78e−5 | 3.09e−5 |
| 10 | 3.68 | 1.68e−4 | 1.55e−4 |
| 1e6 | 185 | 15.474 | 15.4735 |

Это совпадает с выводом de Cesare, Seahra, Wilson-Ewing (arXiv:2002.11658). Утверждение Чамседдина–Муханова (2017) о несингулярной дыре в вакуумном случае Кантовского–Сакса не подтверждается.

Вторая проблема: у этой конгруэнции χ → +∞ на горизонте. Значит, у горизонта она несовместима с ограничением |χ| ≤ K_max.

## C3: внешнее поле

- Миметическое поле снаружи — собственное время радиального падения из бесконечности.
- Тогда s² = ℓ² r_s / r³, а поправка к массе δr_s/r_s = s²/16.
- Солнце: |γ−1| ≤ 4e−17, запас 5e11. Меркурий: 7e−23. LLR: 4e−24.
- Звон дыры 10 M☉: поправка 1e−4. EHT: 9e−15 и меньше.

**Красный флаг.** В звезде конгруэнция проходит через центр. Там |χ| = K_max в шаре радиусом 12.7 м в Солнце и 3–4.5 км в нейтронной звезде. Плотность энергии сектора в этом шаре около −ρ_c/4, где ρ_c = 3.3e16 г/см³. Статичной регулярной конфигурации нет. Это оценка, полный расчёт не сделан.

## C4: устойчивость

- Квадратичное действие: L = a³ A ζ̇² + a k² ζ², где A = 3 − 2/B и B = F''/M².
- Градиентный член имеет неправильный знак при любой F. Поэтому всегда есть либо дух, либо градиентная неустойчивость.
- Для нашей F духа нет: A = 3ρ_c/(2ρ) > 0.
- Градиентная неустойчивость есть везде: c_s² = −(2/3)ρ/ρ_c. Сегодня это −1.7e−46, в отскоке −2/3.
- Обрезания по k действие не даёт. Пример: время e-фолда для моды 1/фм сегодня 0.25 с.
- Если ввести обрезание k ≤ K_max руками, рост идёт со скоростью 1.22 H. Отскок добавляет 1–2 e-фолда.
- Проверены добавки (D_iK)², δK·δR3, (R3)² и смена коэффициента при R3. Ни один из 336 наборов коэффициентов не устойчив для всех мод.
- Член k⁴ лечит только УФ-моды, и для него нужно новое число q.

## C5 и C6

- c_T = 1 точно: тензорные моды не меняют K.
- BBN: при T = 1 МэВ ρ/ρ_c = 2.5e−11, δH/H = 1.2e−11.

## Вывод

Миметический сектор с предельной кривизной даёт космологический отскок, но не даёт ядро чёрной дыры. Предел на след расширения не ограничивает сдвиг. Для ядра нужен механизм, который ограничивает саму кривизну (Кречман), а не только □φ. Пример — теория предельной кривизны Фролова (arXiv:2204.13220). Здесь она не проверялась.

Источники: [de Cesare, Seahra, Wilson-Ewing, arXiv:2002.11658](https://arxiv.org/abs/2002.11658); [Ben Achour et al., arXiv:1712.03876](https://arxiv.org/pdf/1712.03876); [Frolov, arXiv:2204.13220](https://arxiv.org/pdf/2204.13220).

## Действие

S_A = ∫ d^4x sqrt(-g) { λ_m [g^{μν} ∂_μφ ∂_νφ + 1] + F(□φ) }, signature (-+++), added to M^2 R/2 + NVG + SM, with M^2 = 1/(8πG). F = (ρ_c/2)[1 + s^2/2 - sqrt(1-s^2) - s·arcsin s], s = □φ/K_max = (2ℓ/(3c))·□φ, and K_max^2 = 3ρ_c/(4M^2) = 9/(4ℓ^2). Equivalent parametrisation: □φ = K_max sin ψ, F = (ρ_c/2)(1 + sin^2ψ/2 - cos ψ - ψ sin ψ). The branches differ by -π(ρ_c/K_max)□φ, a total derivative. F ≈ -(ρ_c/48)s^4 + O(s^6), with no s^2 term, so G is not renormalised. Only number: ρ_c = U_W(0) = λW0^4/4 = 1.4292e11 MeV^4, i.e. ℓ = 2.2017 km and K_max = 0.6813/km. Every repair of the gradient instability that keeps c_T = 1 needs at least one extra term with a coefficient not fixed by ρ_c, for example -(q/2)(M^2/K_max^2)(⁽³⁾R)^2 with unknown q.

## Ключевые числа

Bounce law exact (symbolic residual 0; numeric 1.5e-12). c_s^2 = -(2/3)ρ/ρ_c, A = 3ρ_c/(2ρ): no ghost, gradient instability everywhere. c_s^2 is -1.7e-46 today and -2/3 at the bounce; with a cutoff at K_max the growth rate is 1.22 H, and the bounce adds 1.1-2.2 e-folds. KS interior (M = 2, 10, 1e6 Msun): no bounce. Kretschmann ∝ b^-4 and exceeds 1e16 km^-4 (2.4e17/ℓ^4) by b = 2.5e-4 km; b·θ_b → -1/√3, a ∝ b^-2; about 3.2e3 χ oscillations. Limiting curvature sets in at b = 1.85, 3.68, 185 km. Proper time from horizon to singularity: 3.78e-5 s, 1.68e-4 s, 15.474 s (GR: 3.09e-5, 1.55e-4, 15.4735 s). Exterior s^2 = ℓ^2 r_s/r^3: Cassini 4.3e-17, Mercury 7e-23, 10 Msun light ring δr_s/r_s = 1.0e-4. Limiting region at the centre of a star: 12.7 m (Sun), 3-4.5 km (NS), energy density about -ρ_c/4 with ρ_c = 3.3e16 g/cm^3. BBN δH/H = 1.2e-11. c_T = 1 exactly. Healthy-extension scan: 0 of 336 sets healthy.

## Независимая проверка (CONFIRMED_WITH_CAVEAT)

C1 PASS, confirmed by a different method. Fixing N=1 and phi=t, the Lagrangian L = -3a a'^2 + a^3 F(-3a'/a) - a^3 rho(a) has a conserved Noether energy E = a^3[rho + chi F' - F - 3H^2] = -C (the mimetic dust). This gives rho_f = chi F' - F = (K^2/3)(s^2 + 2sqrt(1-s^2) - 2), so x = (1 - sqrt(1-s^2))/2 on sheet 1 and x = (1 + sqrt(1-s^2))/2 on sheet 2. The law H^2 = rho(1-x)/(3M^2) has residual 0 on both sheets. A Radau run of the second-order a-equation (radiation) bounces with x_max = 0.99999995, law residual 9.5e-13 and energy drift 1.9e-12. The psi' coefficient stays at 2 (in units K = 1) and never vanishes. F = -rho_c s^4/48 + O(s^6), so G is not renormalised.

C2 FAIL, confirmed independently. I used my own Euler-Lagrange equations from the reduced KS Lagrangian (a - 2a'bb' - ab'^2) + ab^2 F(chi), with the DOP853 integrator (the builder used fluid-stress equations and LSODA). For M = 2, 10 and 1e6 Msun there is no turning point of b. Kretschmann ~ b^-4.000 (slope), b*H_b -> -0.5773 = -1/sqrt(3), a ~ b^-2.000, and psi winds 3183-3185 times. Proper time from horizon to the stop: 3.7775e-5 s, 1.6826e-4 s and 15.4744 s (GR: 3.095e-5, 1.5474e-4, 15.4739 s). Pushing the stop threshold 10x further (H cap 1e5 K) takes b to 2.5e-5 km, Kretschmann to 7.2e19 km^-4, and psi to 31,832 windings. Still no bounce, so the singularity is real and not a numerical stop. Starting instead from r = 0.9 r_s gives the same end state. Constraint drift is |E|/scale < 5e-11 for M = 2 and 10, and 1e-6 for 1e6 Msun. Dense-output onset of |s| > 0.999 is at b = 1.857 km (M = 2) and 3.72 km (M = 10), which matches the builder's 1.85 and 3.68. The criterion is sensitive to the threshold (0.9 gives 2.14 km). The cause is structural: F depends only on the trace chi, so shear is never bounded.

C3 OPEN, numbers confirmed. I recomputed from CGS constants: rho_c = 3.316e16 g/cm^3, ell = 2.20167 km, K_max = 0.68130/km. The PG expansion theta = -(3/2)sqrt(r_s/r^3) checks numerically to a ratio of 1 + 2e-8. s^2 is 4.25e-17 at R_sun (Cassini margin 5.4e11), 7.4e-23 at Mercury, 4.3e-24 at 1 AU and 1.66e-16 at Earth's surface. Integrating the full rho_f outside the light ring gives delta r_s/r_s = 1.03e-4 (10 Msun) and 1.02e-6 (100 Msun), consistent with the analytic s^2/16. The minimum mass for s < 1 at the horizon is 0.745 Msun. For the solar centre (Lane-Emden n=3), Phi_c = -9.378e-6 c^2 and the limiting ball has r = 12.71 m. Its mass deficit is 3.6e-8 Msun with GM/rc^2 = 4.2e-6, comparable to the Sun's own central potential of 9.4e-6. For a neutron star (e^Phi = 0.62) the deficit is 0.895 Msun with GM/rc^2 = 0.356. OPEN is defensible but leans toward FAIL. A mimetic gradient is always geodesic, so no static configuration exists inside any star.

C4 FAIL, confirmed by a different method. I expanded the full ADM Lagrangian for one plane wave (Z = eps zeta cos kx, shift eps psi cos kx, N = 1) to O(eps^2) and averaged over x. After using the background a-equation, all k-independent zeta^2 terms cancel exactly. The result is A = 3/2 - 1/F'', a gradient term of +1/2 a k^2 zeta^2 (wrong sign, independent of F), and c_s^2 = F''/(2 - 3F''). This matches the CMV result gamma/(2 - 3gamma) exactly. For the candidate F, c_s^2 = -2x/3 and A > 0. I also checked analytically that adding a k-essence/radiation field does not cure this. The shift couples to matter only through a k-independent term, so the zeta gradient term stays +a k^2. Rates confirmed: today's e-fold time at k = 1/fm is 0.255 s; at a cutoff of K_max the rate is 1.2247 H; infall growth index 0.6124 gives 19.24 e-folds from 1 Mpc to R_sun. The action gives no cutoff, so no justified EFT cutoff exists.

C5 PASS. With N = 1 and N^i = 0 for TT modes, delta K = d ln sqrt(h)/dt = 0 exactly (det e^gamma = 1). F therefore drops out of the tensor action and c_T = 1.

C6 PASS. x(1 MeV) = 2.474e-11, so delta H/H = 1.237e-11.

C7 PASS for the base sector. rho_c = lambda W0^4/4 = 1.4292e11 MeV^4 is reproduced. Any C4 repair (a k^4 coefficient q, or sigma/mu) adds a number.

### Найденные ошибки

No error changes a verdict. Minor issues:
(1) The quoted Kretschmann value at the stop is phase-dependent, because K oscillates with the psi windings. The builder gives 1.02e16 km^-4 (2.4e17/ell^4) for all three masses. My runs stop at 8.1e15, 5.6e15 and 5.1e15 km^-4 (1.2-1.9e17/ell^4). This is not a 'max': the curvature is unbounded. Only the order of magnitude and the b^-4 scaling are meaningful.
(2) The onset radius ('b where the limit sets in') depends on the threshold: 1.86 km at |s| > 0.999 versus 2.14 km at 0.9 for M = 2. On coarse step sampling my first pass read 1.11 km, an artifact that dense output fixed.
(3) The 'conservative |gamma-1| <= s^2' is a heuristic, not a derivation. The ~5e11 margin makes it safe, but it should be labelled as an estimate. The exterior result also assumes the E=1 (PG) congruence. A bound-orbit (E<1) congruence leads to shell crossing and caustics, which were not analysed.
(4) C3 is graded OPEN, but the builder's own estimate gives an F-sector mass deficit of ~0.9 Msun with GM/rc^2 ~ 0.36 in a neutron-star core, and a central potential perturbation in the Sun comparable to the Sun's own (4.2e-6 vs 9.4e-6). Inside stars no static mimetic configuration can exist. 'OPEN, likely FAIL' is more accurate.
(5) The healthy-extension scan (0 of 336) is a coarse grid, not a proof. The robust statement is the analytic one: at delta N = 0 the k^2 gradient coefficient is fixed at +a k^2 by sqrt(h) R3, independent of F, and only k^4 terms or a modified R3 coefficient (which changes c_T) can flip it.
(6) I could not check the citations (arXiv:2002.11658, 1712.03876, 2204.13220): arxiv.org is not reachable from this session's network, so they are unverified here. The physics claim attributed to 2002.11658 (bounded expansion, divergent shear, no KS bounce) was reproduced independently.
No post-hoc numbers: declared.json (13:52) predates all computations (13:53 onward). The criteria match the brief, the only scale is rho_c = U_W(0), the F shape comes from a pre-existing repo reconstruction (structural), the KS start slice r = 0.75 r_s is declared as S4 and tested at 0.9 r_s with the same outcome, and the 1e4 K stop threshold is numerical only (tested at 1e5).

### Подгонка

The only physical scale is rho_c = lambda W0^4/4 = 1.4292e11 MeV^4, which gives ell = 2.2017 km and K_max = 0.6813/km. I recomputed these from CGS constants. The F shape is a stated structural choice from the repo's cuscuton Legendre transform. It is reverse-engineered to give the target bounce law, but it contains no free number. The mimetic dust C is initial data. The arcsin sheet continuation is structural, and the two branches differ by a total derivative. No number was tuned after the fact. Every route to fixing C4 (k^4 coefficient q, sigma (D_i K)^2 with mu dK dR3 mixing, or an R3 coefficient change) needs at least one new dimensionless coefficient. An R3 coefficient change would also break c_T = 1. So C4 and C7 cannot both pass in this class. Overall verdict FAIL stands (C2 FAIL, C4 FAIL; C3 OPEN leaning FAIL).
