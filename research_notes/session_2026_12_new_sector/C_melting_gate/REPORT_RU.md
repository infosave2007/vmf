ОТЧЁТ C_melting_gate. Сектор, который включается плавлением конденсата W

Вердикт: FAIL. Гейт g = U(W)/U(0) не открывается там, где он нужен. При сжатии гейтированный член сам возвращает W к W0 и закрывает гейт. Кроме того, в вакуумной области под горизонтом W = W0 является точным решением. Поэтому шварцшильдова сингулярность остаётся.

Порядок работы. Первым записан declared.json: критерии C1–C7, гейты G_U, G_x, G_w и формула из задачи, размещения P_amp и P_scale, допущения S1–S6. Только после этого выполнены c1_symbolic.py, c2_cosmology.py, c3_collapse.py, c4_checks.py и собран summary.json. Подгонки нет: всё задано через rho_c = U(0) и константы NVG.

1. Можно ли вывести гейт без свободного числа?
- Числа нет. g = U(W)/U(0) = (1 - W^2/W0^2)^2 равна 0 в вакууме и 1 при W = 0. Её масштаб — тот же rho_c.
- Но гейт не выводится из действия, это постулированный оператор U(W)·C(K)/U(0). Действие не фиксирует ни степень n, ни размещение. Есть непрерывное семейство rho_c g^(1-4b) Phi(g^b s) с одинаковым ведущим членом -g rho_c s^4/48. Отсутствие складки требует b >= 1/2. Точная форма закона LQC даёт b = 1/2, но это структурное требование, а не вывод.
- Формула из задачи 1 - (1 - W^2/W0^2)^2 инвертирована: в вакууме она равна 1, в расплаве 0.
- Гейт 1 - W^2/W0^2 при коллапсе становится отрицательным, потому что там W > W0.

2. Действие. S = ∫sqrt(-g)[c^4R/16piG + lambda_m(dphi^2 + 1) + L_NVG + L_SM] + S_C.
- P_amp: S_C = ∫ g(W) rho_c Phi(box phi/K_max), то есть U -> U[1 - Phi].
- P_scale: S_C = ∫ (rho_c/g) Phi(sqrt(g) box phi/K_max). При постоянном g это даёт H^2 = (8piG/3) rho (1 - g rho/rho_c).
- K_max = 3c/(2 ell), Phi(s) = (1/2)[1 + s^2/2 - sqrt(1-s^2) - s arcsin s].

3. Главные результаты.
- Связь Фридмана с g(t), проверено в sympy: 3H^2 - (chi f' - f) = rho + C/a^3, члена dg/dt нет.
- P_amp. Вдоль кривой rho_m <= rho_c·max(g, 1/(4(1-g))). Отскок требует rho_m = g rho_c = U(W), а это невозможно, пока есть излучение. Коэффициент при psi-dot равен (2K/3)[(1-g)cos psi + g] и обращается в 0. Значит dH/dt -> бесконечность: это внезапная сингулярность.
- P_scale. Сила гейта на W равна U'(W)·Sigma, где Sigma = 1 - D(psi)/g^2 >= 1 + s^4/48. Конденсат становится жёстче как кривизна^4, и гейт сам себя запирает.
- В обоих размещениях W = W0 остаётся стационарной точкой при любом K, потому что U'(W0) = 0.

| Сценарий | P_amp | P_scale |
|---|---|---|
| Космология, g* = 25/47.5/62 | складка при T = 256/216/204 МэВ, rho ≈ 0.25 rho_c, g ~ 1e-4 | psi_eff ≤ 0.047; g = 8e-10 при 1400 МэВ; отскока нет, остаётся сингулярность ОТО |
| Коллапс, барионы NVG | складка при 12.2 n0 (8.3e15 г/см^3) | psi_max = 0.77 при 67 n0, затем запирание; g = 3e-8 при 3000 n0 |
| Степень гейта n = 1/2, 2 | отскока нет | отскока нет |
| Вакуум под горизонтом | g = 0, K = 12 r_s^2/r^6 -> бесконечность | то же |

Без обратной реакции гейт в коллапсе открывается из-за пережатия: векторное отталкивание поднимает W (W/W0 = 1.21 при 50 n0, g = 1 при 100 n0). Это не плавление. С обратной реакцией гейт закрывается. В космологии W(T) при T_eq почти не тает: g = 2e-3…9e-3 при высокотемпературном разложении и 6e-5…5e-4 при полном однопетлевом счёте.

4. Критерии.

| Критерий | Итог | Основание |
|---|---|---|
| C1 отскок при rho_c | FAIL | amp: складка при rho_c/4; scale: самозапирание |
| C2 коллапс без сингулярности | FAIL | вакуумная область точно шварцшильдова; в веществе складка (amp) или запирание (scale) |
| C3 Солнечная система, EHT, LIGO | PASS | g = 0 в вакууме, в недрах Солнца g ~ 4e-26; это ОТО без предсказаний |
| C4 духи и градиенты | FAIL | мимезис: G = -1, при g > 0 c_s^2 < 0; amp: A -> 0 на складке; среза из действия нет |
| C5 c_T | PASS | тензорный сектор не затронут |
| C6 BBN | PASS | g(1 МэВ) = 1.3e-14, dH/H ~ 1e-25 |
| C7 нет свободного числа | PASS (формально) | гейт постулирован, b и n фиксированы структурным выбором |

5. Сравнение с Frontier 55.
- Гейт S(K) в F55 зависел от самой кривизны и поэтому был круговым. Гейт по W не круговой, но физически провальный.
- Плавление W происходит при T ~ 900 МэВ. Плотность там в 38–93 раза больше rho_c. Поэтому при rho ~ rho_c гейт закрыт: тождество rho_rad/(g rho_c) = rho_rad(T0)/U0 при любом T < T0.
- В звезде W не тает, а растёт, потому что энергия вектора растёт как W^-2.
- Когда гейт хоть немного открывается, гейтированный член стабилизирует W.

6. Оговорки.
- Термодинамика W(T) взята из однопетлевого расчёта вне адронной ЭТП, при T > 155 МэВ.
- Модель Оппенгеймера–Снайдера без кривизны k. Пространственная кривизна даёт поправку ~(rho0/rho)^(1/3).
- W(2.5 n0)/W0 = 0.99896 против 0.99757 в контракте. Расхождение не влияет на выводы.
- Ветвь n = 1/2, amp обрывается при T = 190 МэВ без отскока. Причина обрыва (складка или скачок W) не уточнялась.

Файлы: /home/user/vmf/research_notes/session_2026_12_new_sector/C_melting_gate/declared.json, c1_symbolic.py/.json, c2_cosmology.py/.json, c3_collapse.py/.json, c4_checks.py/.json, summary.json. Других файлов не правил, коммитов нет.

## Действие

S = ∫ d^4x sqrt(-g) [ c^4 R/(16 pi G) + lambda_m (g^{mu nu} d_mu phi d_nu phi + 1) + L_NVG(W, A, N) + L_SM ] + S_C. Here U(W) = rho_c (1 - W^2/W0^2)^2, rho_c = U(0) = lambda W0^4/4, K_max = sqrt(6 pi G rho_c)/c = 3c/(2 ell), Phi(s) = (1/2)[1 + s^2/2 - sqrt(1-s^2) - s arcsin s] (on the arcsin surface s = sin psi), gate g(W) = U(W)/rho_c. P_amp: S_C = ∫ sqrt(-g) g(W) rho_c Phi(box phi / K_max). Equivalently U(W) -> U(W)[1 - Phi(box phi/K_max)]. P_scale (LQC form): S_C = ∫ sqrt(-g) (rho_c/g(W)) Phi(sqrt(g(W)) box phi / K_max). At fixed g this gives exactly H^2 = (8 pi G/3) rho (1 - g rho/rho_c), i.e. rho_c_eff = rho_c/g and ell_eff = ell sqrt(g). Both placements agree at leading order: -g rho_c (box phi/K_max)^4/48. There is no other number: W0, lambda, g_s, q_phi and g_omega come from NVG, and rho_c and ell come from U(0).

## Ключевые числа

rho_c = U(0) = 1.4292e11 MeV^4 = 3.3e16 g/cm^3; ell = 2.2017 km; K_max = 0.6813/km; T0 (spinodal) = 900.4 MeV; T_eq = 362/309/290 MeV (g* = 25.25/47.5/61.75). Gate at T_eq: 8.6e-3/3.4e-3/2.2e-3 (high-T) and 4.8e-4/1.2e-4/6.4e-5 (full one-loop). Identity for the quartic high-T approximation: rho_rad/(g rho_c) = rho_rad(T0)/U0 = 38/72/93 for any T < T0. P_amp fold: rho_max/rho_c = 1/(4(1-g)); cosmology fold at T = 256/216/204 MeV, rho = 0.24-0.25 rho_c, g = 1.3e-4...4.6e-5; ODE: cos psi_end = -g/(1-g) to 1e-6, |dH/dt| grows from 9e-5 to 2e2...1.4e5 K^2. P_scale cosmology: psi_eff_max = 0.047 (T~385 MeV, full, g*=47.5); g(1400 MeV) = 7.9e-10; asymptotically psi ~ 6 sqrt(rho_c/rho_rad(T0)) rho_c/rho. Collapse (NVG mean field): W/W0 = 0.99896 (2.5 n0), 1.0123 (10 n0), 1.207 (50 n0), 1.414 (100 n0). U-gate: 3.9e-6, 6.1e-4, 0.21, 1.0. Without back-reaction eps*g = rho_c is reached at ~55-60 n0. With back-reaction: P_amp fold at 12.2 n0 (eps = 0.245 rho_c = 8.3e15 g/cm^3); P_scale psi_max = 0.77 at 67 n0, psi = 0.033 and g = 3.4e-8 at 3000 n0. Amp fold inside the horizon only for M > 1.49 Msun. Trapped vacuum: Kretschmann = 12 r_s^2/r^6 (at r = ell it is 27/427/4.3e4 K_max^4 for 2.5/10/100 Msun), unbounded. BBN: g(1 MeV) = 1.3e-14, dH/H = 1.6e-25. Sun: g ~ 4e-26. c_s^2 (scale): min -3.7e-4 (cosmology), -0.093 (collapse). Sigma_scale(psi=pi) = 1 + 1/g^2; D(psi) = -(1-cos psi)/2 + psi sin psi/4.

## Независимая проверка (CONFIRMED_WITH_CAVEAT)

Method: my own code throughout. The gated sector is treated as a fluid rho_f = chi f' - f, with H as the variable. Thermal sums use Bessel series instead of quadrature tables. Cosmology is parametrised by the melt fraction u = 1 - W^2/W0^2 and solved for T. Collapse is parametrised by W > W0 and solved for n, with the Fermi integrals done by direct quadrature. Sympy is used with a concrete polynomial f(chi, G(t)).

C1 FAIL, confirmed for both placements.
- Scales: rho_c = 1.42923e11 MeV^4 = 3.3160e16 g/cm^3, ell = 2.20178 km, K_max = 0.68127/km, T0 = 900.36 MeV.
- P_amp, closed form: rho_m(psi) = (1-g) sin^2 psi/4 + g(1 - cos psi)/2, checked on 20001 points. The maximum is 1/(4(1-g)) at cos psi = -g/(1-g), and rho_m(pi) = g.
- P_amp has no bounce. The bounce needs rho_m = U(W), but rho_m = U(W) + rho_rad > U(W).
- P_amp fold along W(T): at T = 255.9/218.6/204.8 MeV (g* = 25.25/47.5/61.75) without back-reaction. With back-reaction the fold is at 252.0/214.9/203.4 MeV (full one-loop) and 254.5/216.8/204.3 MeV (high-T with the cubic term), at rho = 0.233-0.248 rho_c.
- Near the fold |dH/dt| grows like (rho_fold - rho)^(-1/2): 2.47, 27.2 and 274 for 1 - rho/rho_fold = 1e-4, 1e-6, 1e-8 at g = 0.1. That is a sudden singularity, not a bounce.
- P_scale, self-consistent W, full one-loop: psi_max = 0.0791/0.0473/0.0381 at T = 451/388/361 MeV. With high-T plus cubic: psi_max = 0.176/0.115/0.095. At T ~ 1490 MeV, psi falls to about 1e-3, g ~ 4e-10 and rho ~ 540 rho_c. There is no bounce, so the GR singularity remains. This matches the builder's 0.0473 at 385 MeV.
- P_scale analytic check: at small psi, Sigma ~ 1 + x^2/3 for every g, which explains the self-locking.
- Extra point the builder did not report: if the gated force on W is dropped (which is inconsistent with the action), P_scale does bounce, at T = 605/565/549 MeV with rho_b = rho_c/g = 7.9/11.2/12.9 rho_c. That still fails the declared rule that the bounce must be at rho_c within 10%.

C2 FAIL, confirmed.
- W(n) without back-reaction, recomputed by direct minimisation: W/W0 = 0.999016 (2.5 n0), 1.012311 (10 n0), 1.206703 (50 n0), 1.413737 (100 n0), 1.70615 (200 n0). These match the builder to 1e-9.
- P_amp, self-consistent: fold at 12.10 n0 (builder 12.16), eps = 0.243 rho_c, W/W0 = 1.019, g = 1.46e-3. psi never comes near pi.
- P_scale: psi_max = 0.7671 at 68.8 n0 (builder 0.767 at 67 n0). At 3985 n0, psi = 0.025 and g = 1.1e-8. Nowhere does psi come near pi.
- The trapped vacuum region is decisive and robust. W = W0 is an exact solution there because U'(W0) = 0, so g = 0 and the metric is exactly Schwarzschild. Kretschmann at r = ell is 26.7/427/4.27e4 K_max^4 for 2.5/10/100 Msun.
- The junction argument also holds: inside r_s, r is timelike, so a matter surface in vacuum Schwarzschild cannot turn around.
- M_min for the fold to lie inside the horizon is 1.4908 Msun, confirmed.

C3 PASS, confirmed. The exterior is exactly GR (W = W0, g = 0), so EHT and LIGO see Kerr. The candidate therefore predicts nothing for these tests. Gate at the Sun's centre: delta = 1.04e-13, g = 4.4e-26. In a neutron star at 2.5 n0, g = 3.87e-6. W has a Yukawa range of about 2e-16 m, so nothing leaks outside the star.

C4 FAIL, confirmed.
- Sympy: the set {A = 3 - 2/B > 0 and c_s^2 = B/(2-3B) > 0} is empty for every real B.
- For f = gamma chi^2/2 this reproduces the known c_s^2 = gamma/(2-3gamma) (CMR 2014).
- For the CM function: Phi'' = 1/2 - 1/(2 sqrt(1-s^2)), so c_s^2 = (sqrt(1-s^2) - 1)/3 = (cos psi - 1)/3.
- At the P_amp fold A -> 0 and c_s^2 -> infinity. I checked this analytically: at cos psi = -g/(1-g), B = 2/3.
- P_scale: c_s^2 min = -3.7e-4 (cosmology, full one-loop), -2.2e-3 (high-T with cubic), -0.0933 (collapse).
- The action supplies no cutoff.
- The W mass is positive for P_scale (Sigma >= 1).

C5 PASS. f(box phi) has no curvature coupling, so the tensor sector is untouched, and g = 0 today.

C6 PASS. At T = 1 MeV, delta = T^2/(24 W0^2) = 5.65e-8, g = 1.28e-14, x = 2.47e-11, dH/H ~ 1.6e-25.

C7 is only a formal PASS. No new number is introduced, and no number was chosen after the fact:
- declared.json has mtime 14:17:05, before the first script at 14:17:40.
- Every input comes from the NVG contract or T3, including g_omega = 10.12, which the contract keeps.
- Both placements and the powers n = 1/2, 2 were declared in advance.
However, the gate is postulated, not derived. The action fixes neither n nor b. Under the declared rule's strict clause ("a continuous family with an unfixed exponent counts as a free number"), C7 would be FAIL. The builder says this openly. It does not change the overall FAIL.

### Найденные ошибки

No error changes the verdict. These are omissions and imprecisions:

(1) Power sensitivity n = 1/2. The P_scale cosmology trace in c4_checks.json actually stops at T = 200 MeV (x_end = 200, not 1400). summary.json still reports "same result for n = 1/2, 1, 2", and for amp n = 1/2 (stop at 190 MeV) the builder says the cause was not determined. I found the cause (v2b_pinning.json). For n = 1/2, g = |1 - W^2/W0^2| has a kink at W0. The gated term then gives a pinning force (2/3) rho_c x^2/W0 that beats the thermal push above T = 262/203/184 MeV (full one-loop; 320/243/208 MeV high-T). Above that temperature W is pinned exactly at W0, so g = 0: pure GR with its singularity. The conclusion holds, but the termination was not explained.

(2) Not reported: without back-reaction, P_scale would bounce at rho_b = 7.9-12.9 rho_c (T = 549-605 MeV). C1 still fails by the 10% rule. Stating this shows that the C1 failure does not depend on how back-reaction is treated.

(3) BBN and solar-system gate values use a massless Goldstone T^2 term, i.e. Landau-gauge counting. In this gauged U(1) (m_A = q_phi W) the Goldstone is eaten, so the physical low-T gate is Boltzmann-suppressed and even smaller. The quoted values are upper bounds and the PASS only gets stronger.

(4) The gate is not a bounded "fraction released". In collapse U(W)/U(0) exceeds 1 (g = 3.65 at 200 n0, 46 at 1000 n0 without back-reaction). The name and the "0 to 1" description hold only for W <= sqrt(2) W0.

(5) The builder's 'highT2' model drops the cubic term. That favours the gate, so its psi_max of 0.12-0.28 is an overestimate. With the cubic term I get 0.095-0.176. The direction is consistent.

(6) C4 text mentions only FLRW and the BH exterior. Every star with g > 0 (for example a neutron star with g ~ 4e-6) also has c_s^2 < 0 for the mimetic mode, unbounded in k. This only strengthens the FAIL.

(7) C7 is called "PASS (formal)", although by the strict clause of its own declared rule it is arguably FAIL. The builder discloses this.

All headline numbers reproduce within grid resolution:
- rho_c, ell, K_max
- T_eq identities, rho_rad(T0)/rho_c = 38.19/71.85/93.41
- amp fold temperatures and densities
- psi_eff_max = 0.047 at about 385 MeV
- collapse W(n), 12.2 n0 fold and psi_max = 0.77
- Kretschmann 27/427/4.3e4
- M_min = 1.49 Msun
- BBN and Sun gate values
- c_s^2 values

### Подгонка

The user asked for a new sector that gives both the BH regular core and the cosmological bounce. This candidate gives neither. The builder reports FAIL honestly, and the result is robust:

1. The gate opens only when W melts, at T ~ 900 MeV, where rho_rad is already 38-93 rho_c. At rho ~ rho_c the gate is about 1e-4 to 1e-2. P_amp then folds into a sudden singularity near rho_c/4. P_scale closes its own gate through the W back-reaction (Sigma ~ 1 + x^2/3).
2. In collapse W rises, it does not melt. In the trapped vacuum region W = W0 exactly, so g = 0 and Schwarzschild with r -> 0 remains. No interior bounce can be matched to that exterior.
3. The mimetic f(box phi) sector has an empty stability region for every placement.

The only passes are C3, C5 and C6, and only because the sector is switched off wherever it is tested. No post-hoc number was found. The weak point is C7: the gate is postulated, not derived, and that should be stated plainly in the final report.

RU: вердикт builder (FAIL) подтверждён независимым кодом. Гейт U(W)/U(0) закрыт там, где нужен отскок и регулярное ядро. В вакууме под горизонтом W = W0 точно, поэтому остаётся шварцшильдова сингулярность. Сектор mimetic f(box phi) неустойчив (c_s^2 < 0 или дух). Дополнение: без обратной реакции на W размещение P_scale дало бы отскок при 8-13 rho_c, то есть всё равно не при rho_c. Для степени гейта n = 1/2 W жёстко запирается в W0 (излом гейта), остаётся чистая ОТО.
