# Независимая проверка: CONFIRMED_WITH_CAVEAT (исход по проверяющему: OUTCOME_1)

# Задача J, проверка: квадратичное действие 4D метрической реализации башни Хейворда

**Итог проверки: OUTCOME_1 подтверждён, с оговоркой о широте вывода.** Все решающие числа строителя воспроизведены независимым кодом, большинство цифра в цифру. У действия Borissova–Carballo-Rubio нет квадратичного действия возмущений ни на Минковском, ни на радиационной FLRW, ни на внешности Хейворда. Оговорка: вывод «мост закрыт в 4D» доказан расчётом для двух известных подъёмов и доводом для подъёмов без ковариантных производных. Для подъёмов с производными кривизны он не доказан.

Метки: **[С]** прочитано в статье, **[В]** выведено здесь, **[П]** посчитано здесь.

## 1. Что и как проверено

- Статью 2602.16773 я скачал заново и прочёл TeX сам: разд. 2.2–2.5, 3.2 (частично), 4.1, обсуждение. Формулы подъёма (метки eq:ILift, eq:JLift, eq:PsiLift, eq:RLift, eq:SLift) и функции Хейворда строитель переписал верно. [С]
- Авторы называют подъём «exemplary» и «by no means unique». Действие по условию зависит только от кривизны, без ковариантных производных (текст после eq:S). [С]
- Мой метод другой. Строитель брал численные пределы в арифметике 80 знаков. Я считал точные ряды Лорана по ε над рациональными числами. Кривизна считалась по определяющей формуле со смешанными индексами, обратная метрика — рядом Неймана.
- Там, где входы можно было совпасть, я брал направления строителя (те же зёрна) и прогонял их через свой код.
- `declared.json` записан в 18:35:56, загрузки в 18:35:59–18:36:00, первый скрипт в 18:38:25. Это только времена файлов. Коммит e0e05bc сделан другим процессом и содержит всё вместе.
- Имён поставщиков ИИ в файлах строителя нет (поиск по каталогу).

## 2. Шаг 0: редукция — подтверждён

| Проверка | Мой результат |
|---|---|
| 5 нестатических сферических метрик, заданных функциями; 𝒫 = ψ, ℋ = η, 𝒯 = τ, 𝒦 = ℛ; шесть инвариантов; GB = 4(ψℛ + 2(η² − τ)) | [П] остаток ровно 0 |
| Статика (N, f), уравнения Эйлера–Лагранжа в sympy: E_N = (r³H(ψ))′/3, E_f = (r/3)·N′·H′(ψ) | [П] остаток 0 для ОТО, n = 2 (с логарифмом), n = 3, n = 4, Хейворд |
| FLRW с функцией хода и k: E_N = √q·φ²·H(H² + k/a²) | [П] остаток 0, те же случаи |
| Тройка Хейворда из статьи против соотношений H₃ = (2/3)H′, H₂ = H − (2/3)ψH′, H₃ = 4H₄ − 4ψH₄′ | [П] остаток 0 |
| Порядок ℓ² тройки: −2ψ², 8ψ, −ψ − 2ψ ln ψ | [П] совпал с формулой строителя для члена n = 2 |

## 3. (a) Минковский — подтверждён

Направления строителя (зерно 1001), мой код, точные коэффициенты. [П]

| Величина | A | B | A+B | A−B | У строителя |
|---|---|---|---|---|---|
| Рост L₂/ε² за декаду | 12.08955 | −957.2778 | 243.9037 | 37.2578 | 12.0895; −957.28; 243.90; 37.258 |
| L₂/ε² при ε = 10⁻⁷ | 85.455 | −6045.07 | 1293.80 | 227.14 | 85.46; −6045.1; 1293.8; 227.1 |
| L₂/ε² при ε = 10⁻¹¹ | 133.813 | −9874.18 | 2269.42 | 376.17 | 133.81; −9874.2; 2269.4; 376.2 |
| 𝒫/ε | −0.26944 | 14.4081 | 4.34886 | −2.89647 | −0.269; 14.41; 4.349 |
| «Поднятый GB» в единицах GB/4 | −1.524 | 142.99 | −8.554 | −50.15 | −1.52; 143.0; −8.55; −50.2 |
| 𝒵₃/ε³ (действие A) | 6.6018 | −570.47 | −162.38 | 45.998 | 6.60; −570.5; −162.4; 46.0 |

| Свойство | Моё число | У строителя |
|---|---|---|
| Дефект параллелограмма, коэффициент при логарифме | 2.268 | 2.27 |
| То же, остальная часть | 1.4216 | 1.42 |
| Контроль GB | ровно 0 | 1.3·10⁻¹² |
| Неаддитивность 𝒫 в первом порядке | 0.679 | 0.68 |
| Часть ОТО действия B минус R | ровно 0 (ряд) | 9·10⁻⁸¹ |
| 𝒵₃ в порядках ε⁰, ε¹, ε² | ровно 0 | «O(ε³)» |

Новое, чего у строителя нет:

- [В] На линейных вакуумных возмущениях (Ricci = O(ε²)) блоки упрощаются: 𝒫 = ℋ = ω, 𝒦 = 2ω, ℋ² − 𝒯 = ω²/2, где ω = I_C3/I_C2. Тогда член n = 2 равен −ω²(15 + 6 ln ω).
- [П] Проверено на четырёх суперпозициях точных поперечно-бесследовых плоских волн. Остаток ровно 0, с членом ε² и без него.
- [В] Коэффициент при ε² ln ε равен −6ω₁² ≤ 0 в каждой точке. Его интеграл не может быть нулём. Значит, логарифм не уходит как полная производная. Это закрывает оговорку «только поточечно» для Минковского.
- [В] ω нечётна по h. Для одного из знаков возмущения аргумент логарифма отрицателен.
- [П] Одна плоская волна: I_C2 = I_C3 = 0 точно, деление 0/0.

Вывод: предела L₂/ε² нет, квадратичной формы нет. Пропагатора и спектра у действия B на Минковском нет.

## 4. (b) Радиационная FLRW — подтверждён

x = 0.3 точно (координата τ = Ht, все числа рациональны), мои направления. [П]

| Тест | Поднятое ψ | Член n = 2 | Лагранжиан Хейворда |
|---|---|---|---|
| D1: предел равен сферическому значению | точно | да (10⁻¹⁴) | да, 0.863813 |
| D2: первый порядок аддитивен | нет, дефект 0.49 | да (10⁻¹⁶) | да (10⁻¹⁶) |
| D3: дефект параллелограмма у коэффициента при ε² | 2.02 | 2.91 | 2.95 |

x = 1/3 (H = 1/2, Ḣ = −3/8), направления строителя (зерно 2002), оба кода на одном входе. [П]

| Величина | Код строителя | Мой код |
|---|---|---|
| Q[A], Хейворд | −95.28678966856017 | −95.28678966856017 |
| Q[B], Хейворд | −1042.1639154567824 | −1042.1639154567824 |
| Q[A+B], Хейворд | −35.76853423817225 | −35.76853423817226 |
| Q[A−B], Хейворд | −805.8637000516928 | −805.8637000516928 |
| Дефект D3 | — | 1.375 |

Одна тензорная мода A(t, z), x = 0.3, мои струи. [П]

| | Предел лагранжиана Хейворда | Предел поднятого ψ |
|---|---|---|
| Сферическое значение | 0.8638 | 0.2308 |
| Мода T1 без члена ε² | 0.3990 | −0.1619 |
| Мода T1 с двумя разными членами ε² | 1.1140; 0.5402 | −0.0597; 0.4249 |
| Мода T2 без члена ε² | 0.7358 | 0.1440 |

Числа строителя −0.2478 и 0.0848 относятся к другой струе. Я подтвердил их только качественно.

Оговорка «только поточечно» для FLRW. [П] Я масштабировал вторые производные возмущения множителем s. Конечные разности Q(s) до 11-го порядка не равны нулю (контроль на 𝒵₃: разности с 3-го порядка равны нулю точно). По теореме о нулевых лагранжианах (Anderson–Duchamp, Ball–Currie–Olver; цитирую по памяти, не перечитывал) нулевой лагранжиан полиномиален по старшим производным. Значит, Q не есть квадратичная форма плюс дивергенция.

Вывод: G_T, F_T, c_T² для действия B не существуют.

Действие A на FLRW. [П]
- Рациональная часть 𝒵₃ в порядке ε² равна −(9/4)Ḣ·W2 точно. Для 𝒵₄ она равна −(3/2)Ḣ(4WZZ + R̄W2/2) точно.
- Дефекты D2 и D3 равны нулю точно для 𝒵₃ и 𝒵₄. 𝒵₅ я не проверял.
- На одной тензорной моде коэффициент при ε² равен 0.0522, а общая форма даёт −0.1454. Провал на конусе подтверждён.

## 5. (c) Внешность Хейворда, 10 M☉ — подтверждён

M = 6.70675 ℓ = 14.766 км, r₊ = 13.3381 ℓ = 29.366 км. Направления строителя (зерно 4004), мой код. Число — наибольшее относительное отклонение предела лагранжиана от сферического значения. [П]

| r | B, общие / аксиальные | У строителя | A (𝒵₃), общие / аксиальные | У строителя |
|---|---|---|---|---|
| 1.05 r₊ | 3.97 % / 5.95 % | 4.0 % / 6.0 % | 3.81 % / 5.77 % | 3.8 % / 5.8 % |
| 3GM | 0.784 % / 0.951 % | 0.78 % / 0.95 % | 1.32 % / 1.60 % | 1.3 % / 1.6 % |
| 10GM | 8.89·10⁻⁵ / 9.22·10⁻⁵ | 8.9·10⁻⁵ / 9.2·10⁻⁵ | 3.47·10⁻⁴ / 3.60·10⁻⁴ | 3.5·10⁻⁴ / 3.6·10⁻⁴ |

- Мои собственные направления дают то же по порядку: 5.5 % / 7.0 %, 0.72 % / 0.80 %, 8.9·10⁻⁵ / 9.2·10⁻⁵. [П]
- Причина подтверждена: I_R̂3 и знаменатель начинаются с ε² (валентности 2 и 2). Предел — отношение двух квадратичных форм. [П]
- Шварцшильд, r = 3GM: значение определено. Первый порядок неаддитивен для общих возмущений: 6.70·10⁻⁴ (B) и 0.0780 (A). Для аксиальных коэффициент при ε² не квадратичная форма: 1.17·10⁻³ и 2.08·10⁻⁴. Совпало со строителем. [П]
- Оговорка «только поточечно»: при масштабировании вторых производных предел остаётся ограниченным и меняется (поднятое ψ/ψ от 0.99997 до 0.99215). Ограниченная непостоянная функция не полином. [П]

Вывод: аксиального квадратичного действия нет. Мастер-уравнения, знака кинетического члена, скорости и потенциала из этих действий получить нельзя.

Суррогатная мода звона (в решение не входит). Я считал другим методом: эволюция во времени с тем же потенциалом и подгонка затухающей синусоиды. [П]

| | Строитель, ВКБ-3 | Моя эволюция во времени |
|---|---|---|
| Шварцшильд, Mω | 0.37316 − 0.08922i | 0.3736…0.3739 − 0.0887…0.0893i |
| Сдвиг Re для Хейворда | +1.8·10⁻³ | +1.92·10⁻³ … +1.97·10⁻³ |
| Сдвиг Im для Хейворда | −4.0·10⁻³ | −3.5·10⁻³ … −3.66·10⁻³ |

Расхождение в сдвиге около 7 % и 10 %. Это внутри погрешности ВКБ, которую строитель указал.

## 6. Условный тензорный сектор действия A — подтверждён точно для n = 3 и n = 4

Метод: точные коэффициенты квадратичной формы при рациональных (H, Ḣ), точная подгонка полиномами, символьное интегрирование по частям. Формулы приведения строителя я вывел заново, они совпали. [В, П]

| Плотность | c₄₄ | G_T | F_T | g₂ | f₄ |
|---|---|---|---|---|---|
| R | 0 | 1 | 1 | 0 | 0 |
| 𝒵₃ | 0 | −3H⁴ | −3H⁴ − 12H²Ḣ | 12Ḣ | 12Ḣ |
| 𝒵₄ | 0 | −8H⁶ | −8H⁶ − 48H⁴Ḣ | 48H²Ḣ + 84Ḣ² | 48H²Ḣ |

- Это и есть G_T = h′, F_T = h′ + 2Ḣh″ для вкладов −ψ³ и −2ψ⁴ в h.
- По этой формуле таблица строителя воспроизводится: x = 0.1 → 1.0338; 0.7499; 0.7254. x = 0.3 → 1.3437; −1.5046; −1.1197. x = 0.99 → 4.2105; −17.156; −4.0744. [П]
- F_T = 0 при x = 0.19140 (ℓ²H² = 0.18379). Температура 191.6–204.5 МэВ при g* = 61.75–47.5. [П]
- Замкнутые формы g₂ и f₄ для n = 3, 4 дают при x = 0.01 значения 0.2279 и 0.2447. У строителя 0.228 и 0.245. Утверждение строителя «замкнутой формы нет» неточно. [П]
- Для n ≥ 5 формулу G_T, F_T я не проверял. Нуль g₂ при x = 0.1906 и значения p_* не проверял.

## 7. Скорость гравитационных волн

| | Действие B (GH) | Действие A, условно |
|---|---|---|
| c_T − 1 сегодня | не определена | −1.88·10⁻⁹¹ |
| c_T − 1 при 1 МэВ, x = 2.4745·10⁻¹¹ | не определена | −7.35·10⁻²¹ |
| GW170817 | по действию проверить нельзя | выполнено |

[П] ℓH₀/c = 1.6042·10⁻²³; (c_T² − 1)/(ℓH₀)⁴ = −5.67. Совпало со строителем.

## 8. Следует ли исход из объявленного правила

Да. Правило: OUTCOME_1, если основное действие получает UNDEFINED_STRONG или UNDEFINED_ON_CONE хотя бы на одном фоне. Оно получает UNDEFINED_STRONG на всех трёх. Правило после расчётов не менялось; поправки в `declared_addendum.json` касаются только процедуры.

## 9. Оговорки и найденные недочёты

1. **Широта вывода.** Расчёт относится к двум подъёмам: примерному из 2602.16773 и действию 2509.19016. Два других исключения τ из сноски не посчитаны никем.
2. **Общий довод строителя сформулирован шире, чем доказан.** [В] Для подъёмов без ковариантных производных, L(g, Riemann), с разложением по ℓ² (логарифмы допустимы) довод верен и усиливается: часть порядка ℓ² однородна степени 2 по линеаризованной кривизне, не полином, и по теореме о нулевых лагранжианах не сводится к квадратичной форме плюс дивергенция. Проверено: R² и R_ab R^ab дают в связи Фридмана 36(6H²Ḣ + 2HḦ − Ḣ²) и треть этого, члена H⁴ нет. [П] Но для лагранжианов с производными кривизны неаналитичность у Минковского не означает отсутствия квадратичного действия. Пример структуры: R²·φ((∇R)²/R³) имеет полиномиальный коэффициент при ε² почти всюду. Такие подъёмы упомянуты в обсуждении статьи (ссылка Borissova:2026krh). Они ничем здесь не исключены.
3. **Процедура.** В `declared.json` для D1 записано «не менее 6 случайных направлений». Строитель взял по 4 на семейство, из них независимых два. На провальные оценки это не влияет. Оценку «определено в общем положении» для действия A это ослабляет; я подтвердил её другими направлениями и точными тождествами только для n = 3, 4.
4. **«Только поточечно».** Строитель оставил эту оговорку открытой. Здесь она закрыта: аналитически на Минковском, тестом полиномиальности на FLRW и на Хейворде. Теорема о нулевых лагранжианах цитируется по памяти.
5. **Порядок записи** подтверждён только временем файлов.
6. Численных ошибок у строителя я не нашёл.

## 10. Что я не проверял и не читал

- Скалярные моды на FLRW (их не считал никто).
- Скан действия B по x, кроме x = 0.3 и x = 1/3.
- Конкретные числа строителя для тензорной моды (−0.2478; 0.0848; 0.8437; 0.8602).
- Утверждения о 𝒵₅ и рекурсию для n > 5.
- Замечание, что особенность на одной плоской волне устранима.
- Печатные номера уравнений: сверял только метки TeX.
- Из 2602.16773 не читал приложение A и разделы о Дымниковой и других дырах. Из 2509.19016 в этой проверке использованы только формулы плотностей 𝒵₃, 𝒵₄ в записи строителя; TeX скачан, но заново я его не сверял.
- Доказательства отсутствия полиномиальных квазитопологических теорий в D = 4 и работу Borissova:2026krh не читал.

## Файлы

Всё в `/home/user/vmf/research_notes/session_2026_12_new_sector/J_metric_4d/verify/`:
- `v_engine.py` — независимый движок, точные ряды по ε
- `v0_reduction.py` / `.json` — шаг 0
- `v1_minkowski.py` / `.json` — Минковский, вакуумная формула
- `v2_flrw.py` / `.json`, `v2_log.txt` — FLRW, сверка двух движков, тензорная мода
- `v3_hayward.py` / `.json`, `v3_log.txt` — внешность Хейворда и Шварцшильд
- `v4_tensor_A_Z3.py`, `v4b_tensor_A_Z4.py` / `.json` — условный тензорный сектор, n = 3 и 4
- `v5_qnm_timedomain.py` / `.json` — суррогатная мода звона во временной области
- `v6_not_null_lagrangian.py` / `.json` — тест полиномиальности по вторым производным
- `v7_misc.py` / `.json` — нуль F_T, c_T, масштабы
- `lit/2602.16773/`, `lit/2509.19016/` — исходники статей, под правилом `lit/` в `.gitignore`, не коммитить

Писал только в `verify/`. Других файлов не правил, коммитов не делал, .md не создавал. Коммит 12af5df с частью моих рабочих файлов сделан другим процессом во время работы.

## Пересчитано

Independent engine (/home/user/vmf/research_notes/session_2026_12_new_sector/J_metric_4d/verify/v_engine.py): exact truncated Laurent series in eps over the rationals, curvature from the definitional mixed-index formula, inverse metric by Neumann series; no numerical limits. Action re-read from my own download of the TeX of arXiv:2602.16773 (labels eq:ILift, eq:JLift, eq:PsiLift, eq:RLift, eq:SLift, Sec. 4.1 Hayward functions): the builder's transcription is correct; the n=2 term -2P^2-8PH-PK-6(H^2-T)-[2PK+4(H^2-T)]lnP re-derived.
Step 0 (v0): 5 non-static spherical metrics given as explicit functions: P=psi, Hc=eta, T=tau, K=R2d, all six invariants and GB=4(psi R2d+2(eta^2-tau)) with residual exactly 0. Sympy Euler-Lagrange: static E_N=(r^3 H(psi))'/3, E_f=(r/3)N'H'(psi); FLRW with lapse and k: E_N=sqrt(q)phi^2 H(H^2+k/a^2); residual 0 for GR, n=2, 3, 4 and the paper's Hayward triplet. R^2 and Ric^2 give Friedmann constraints 36(6H^2 Hdot+2H Hddot-Hdot^2) and 1/3 of it: no H^4 term.
Minkowski (v1), builder's own directions (seed 1001) through my engine: growth per decade 12.08955/-957.2778/243.9037/37.2578 (builder 12.0895/-957.28/243.90/37.258); L2/eps^2 at 1e-7 and 1e-11: 85.455/133.813, -6045.07/-9874.18, 1293.80/2269.42, 227.14/376.17; P/eps -0.26944, 14.4081, 4.34886; additivity defect 0.679; parallelogram defects 2.268 and 1.4216, GB control exactly 0; liftedGB/(GB/4) -1.524, 142.99, -8.554, -50.15; Z3/eps^3 6.6018, -570.47, -162.38, 45.998; GR part of B minus R = 0 exactly. New (derived and checked exactly): on linearised vacuum perturbations (superpositions of TT plane waves) L_(n=2) = -omega^2(15+6 ln omega), omega=I_C3/I_C2, residual exactly 0 on 4 superpositions, with or without an eps^2 term; log coefficient -6 omega1^2 <= 0, so the logarithm is not a total derivative. Single plane wave: exact 0/0.
FLRW (v2): x=0.3 exactly (tau=Ht), own directions: spherical L_Hayward=0.863813 (builder 0.86381); D1 exact, D2 1e-16, D3 parallelogram defect 2.95 (Hayward) and 2.91 (n=2); lifted psi: D2 defect 0.49. x=1/3, builder's directions (seed 2002) through both engines: Q and L1 agree to 2e-16; D3 defect 1.375. Single tensor mode at x=0.3: limit of L_Hayward 0.399 or 0.736 instead of 0.8638, changes to 1.114/0.540 and 0.783/0.628 with a second-order term (C3 starts at eps^4). Action A: rational part of Z3 at eps^2 = -(9/4)Hdot C2_2 exactly, of Z4 = -(3/2)Hdot(4WZZ_2+Rbar C2_2/2) exactly; D2, D3 defects exactly 0; on a single tensor mode the eps^2 coefficient is 0.0522 versus generic form -0.1454 (cone failure confirmed).
Hayward exterior (v3), M=6.70675 ell, r_plus=13.3381 ell=29.366 km, builder's directions (seed 4004): max relative deviation of the limit of L_Hayward from the spherical value, generic/axial: 3.97%/5.95% at 1.05 r_plus, 0.784%/0.951% at 3GM, 8.89e-5/9.22e-5 at 10GM (builder 4.0/6.0%, 0.78/0.95%, 8.9e-5/9.2e-5); Z3: 3.81/5.77%, 1.32/1.60%, 3.47e-4/3.60e-4. Own directions: 5.5/7.0%, 0.72/0.80%, 8.9e-5/9.2e-5. Schwarzschild 3GM: D1 passes, D2 defect 6.70e-4 (B) and 0.0780 (A) generic, axial D3 defect 1.17e-3 and 2.08e-4.
Loophole 'pointwise only' (v6): FLRW Q(s) under scaling of second derivatives has non-zero exact finite differences up to order 11 (control Z3: orders >=3 exactly 0); Hayward limit value is bounded and non-constant in s (lifted psi/psi from 0.99997 to 0.99215) - not polynomial in second derivatives, hence not a quadratic form plus a null Lagrangian.
Conditional tensor sector of A (v4, v4b), exact symbolic: Z3: c44=0, G_T=-3H^4, F_T=-3H^4-12H^2 Hdot, g2=f4=12Hdot; Z4: c44=0, G_T=-8H^6, F_T=-8H^6-48H^4 Hdot, g2=48H^2 Hdot+84Hdot^2, f4=48H^2 Hdot; i.e. G_T=h', F_T=h'+2Hdot h''. Formula reproduces the builder's table (x=0.1: 1.0338/0.7499/0.7254; x=0.3: 1.3437/-1.5046/-1.1197; x=0.99: 4.2105/-17.156/-4.0744); F_T=0 at x=0.19140. c_T-1: BBN -7.35e-21 (x=2.4745e-11), today -1.88e-91 (ell H0/c=1.6042e-23); GW170817 satisfied only for A's conditional form.
Surrogate QNM (v5), time-domain evolution plus damped-sinusoid fit: Schwarzschild M omega=0.3736..0.3739-0.0887..0.0893i; Hayward shift Re +1.92e-3..+1.97e-3, Im -3.5e-3..-3.66e-3 (builder WKB3: +1.8e-3, -4.0e-3).

## Найденные ошибки

No numerical error found: every decisive number of the builder was reproduced, most of them digit for digit with the same input directions and an independent exact engine. OUTCOME_1 follows from the pre-declared rule (primary action UNDEFINED_STRONG on all three backgrounds).
Caveats and defects:
1. Scope of 'closed in 4D as a metric theory'. Computation covers only the exemplary lift of 2602.16773 and the action of 2509.19016. The builder's 'general argument for every lift' is correct as a statement about non-analyticity, but as written (L depending also on covariant derivatives) it does not imply that the quadratic action on Minkowski is undefined: with derivative-dependent Lagrangians a weight-4 term can be non-C^2 at flat space and still have a polynomial eps^2 coefficient on almost all jets (example structure: R^2 phi((dR)^2/R^3)). I re-derived the argument rigorously only for derivative-free lifts L(g, Riemann) that have an expansion in ell^2 (logs allowed): there the O(ell^2) density is a degree-2 homogeneous non-polynomial function of the linearised Riemann tensor and, by the polynomiality theorem for null Lagrangians (cited from memory, not re-read), cannot be a quadratic form plus a total divergence. Lifts with covariant derivatives (mentioned in the paper's Discussion, Borissova:2026krh) are not excluded by anything computed or derived here.
2. Procedure: declared.json asks for at least 6 random directions in D1; the builder used 4 per family (2 independent plus their sum and difference). This cannot undo a failing grade, but it weakens the 'DEFINED_generic' grade of action A; I confirmed that grade with other directions and exact identities for n=3, 4 only (not n=5).
3. The builder's caveat 'all tests are pointwise' was left open by the builder; it is closed here (v1 analytic sign-definite log coefficient on Minkowski; v6 non-polynomial dependence on second derivatives on FLRW and Hayward).
4. Minor: 'g2, f4 have no closed form' - per density they do: n=3: 12 Hdot both; n=4: g2=48H^2 Hdot+84 Hdot^2, f4=48H^2 Hdot (these reproduce the builder's g2=0.228, f4=0.245 at x=0.01).
5. Minor: surrogate QNM shifts by time-domain differ from WKB3 by about 7% (Re) and 10% (Im) of the shift; inside the WKB error the builder quoted; the surrogate is not a result of the theory.
6. The order 'declared.json first' rests on file times only (declared 18:35:56.158, downloads 18:35:59-18:36:00, first script 18:38:25); the git commit e0e05bc made by another process contains declared.json and the scripts together.
Not verified by me: scalar modes (not computed by anyone); the scan of B over x other than 0.3 and 1/3; the specific tensor-mode numbers -0.2478/0.0848 (reproduced only qualitatively with other jets); Z5 claims; the tower beyond n=4 for G_T, F_T; g2=0 at x=0.1906 and the p_* values; the remark that the plane-wave 0/0 is removable; printed equation numbers (TeX labels only); alternative lifts of the footnote.
