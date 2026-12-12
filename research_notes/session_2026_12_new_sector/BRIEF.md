# Brief: a new sector that gives both the regular core and the bounce (11.12.2026)

User request: add a new sector so that the black-hole core and the cosmological bounce both work.
Rule: NO fitting. The only allowed scale is the one the action already fixes:
rho_c = U_W(0) = lambda W0^4/4 = 1.4292e11 MeV^4 (W0 = 859 MeV, lambda = 1.05), i.e.
ell = sqrt(3 c^2/(8 pi G rho_c)) = 2.2017 km, K_max = 3c/(2 ell) = sqrt(6 pi G rho_c)/c = 0.6813 /km.
A new sector may introduce a structural assumption (stated explicitly) but no new free number.
If a candidate needs a free number, say so and count it as a failure of the no-fit rule.

Repository /home/user/vmf; python: `source /home/user/vmf/.venv-research/bin/activate`.
Write only into research_notes/session_2026_12_new_sector/<candidate>/. Do not edit other files.
Do not commit. Subagents cannot write .md files: put the Russian report text in your returned output.

What is already known (do not redo):
- NVG fields alone cannot bounce: T_kk >= 0 identically (research_notes/session_2026_12_no_fit_closure/T3_bounce).
- W = 0 core is not stable (tachyon 880 MeV, 7.5e-25 s), baryons destroy it, scalar gives no Hayward
  anisotropy (T1_rho_c).
- The repo's cuscuton reconstruction V = -rho_c cos^4 q gives H^2 = rho(1-rho/rho_c)/(3M^2) exactly
  (verification/covariant_bounce_completion_audit.py). Its Legendre transform is
  F(K) = (rho_c/2)[1 + s^2/2 - sqrt(1-s^2) - s arcsin s], s = K/K_max, i.e. the Chamseddine-Mukhanov
  limiting-curvature form (research_notes/session_2026_12_time_thread/LAYERED_TIME_BRIDGE_RU.md).
  The cuscuton is classically stable cosmologically but its layers stall at the BH limit surface and
  it does not regularize collapse (V constant on a layer).
- Frontier 47: an AOS-like polymer (holonomy) interior with area scale ell^2 gives a nonsingular
  KS bounce, K_bounce ~ 146/ell^4, R_min ~ M^(1/3). Frontier 48: the same polymer exterior with
  ell_NVG violates Cassini by 1.5e4 (needs l_poly <= 0.92 mm).
- Mimetic gravity (g^{mu nu} d phi d phi = 1, f(box phi)) is known to have ghost/gradient
  instabilities in its simplest forms (Ijjas-Ripley-Steinhardt 2016; Takahashi-Kobayashi 2017;
  Langlois et al. 2019); check what is known and compute what you can.

Pre-declared acceptance criteria (the same for every candidate):
C1 cosmological bounce at rho_c = U_W(0) with no new free number;
C2 gravitational collapse of any mass ends without curvature singularity (bounded Kretschmann),
   and the fate of the interior (static core, white hole, separate region) is computed;
C3 exterior passes solar-system tests (Cassini |gamma-1| < 2.3e-5, Mercury perihelion, lunar laser
   ranging) and does not contradict EHT shadows or LIGO ringdowns of 10-100 Msun holes;
C4 no ghost and no gradient instability at linear order on FLRW (including through the bounce) and
   on the black-hole exterior, or an explicit, justified EFT cutoff;
C5 GW speed c_T = c within 1e-15 today;
C6 BBN unaffected (correction to H at T = 1 MeV below 1e-3);
C7 no new free number.
Write <candidate>/declared.json with these criteria (and any candidate-specific details) BEFORE
computing.

## Round 3 addendum (bridge search)
Lesson of candidates A-E: a covariant vacuum modification with a fixed length ell is killed by Earth
tests (GP-B, LAGEOS) when it scales like ell^2/r^2; a matter-only trigger leaves the collapsing edge in
vacuum GR and the singularity forms. The loophole: CURVATURE-gated vacuum corrections. Near Earth
ell^4 K ~ 1e-31, at a 10 Msun horizon ell^4 K ~ 4e-4, near the core O(1).
Extra criteria for round 3:
C9 the W = 0 (melted) core must be dynamically stable inside the core (no tachyon on the core timescale);
C8 neutron stars: at least M_max and R(1.4) shifts versus GR for TW99 and Bridge8, and the joint test if feasible.
Coupling constants may be fixed only by self-consistency of the core (bootstrap) or by rho_c, never by data.

## Дополнение раунда 4 (ветвь Хейворда как единый мост)

Итог раунда 3: мост есть как структура (переменная u, одна функция h башни по кривизне), якоря расщепились на ветвь отскока и ветвь Хейворда. Отчёт: `NVG_BRIDGE_SEARCH_ROUND3_2026_12_11_RU.md`.

Раунд 4 проверяет, может ли одна ветвь Хейворда (башня GH, h = ψ/(1−ℓ²ψ), ℓ = 2.2017 км, новых чисел нет) нести и ядро, и отскок.

Три вопроса, для каждого правило решения записывается до расчёта:

- **H (замкнутая Вселенная).** Плоская FLRW на GH не отскакивает. Для k > 0 уравнение H² = x/((1+x)ℓ²) − k/a² даёт H = 0 при радиусе кривизны порядка ℓ. Проверить: существует ли отскок для любой замкнутой Вселенной, при каких плотности и температуре, что это значит для дочерних Вселенных из чёрных дыр и для кольца Вселенных, какие прежние числа снимаются (T_max, M_baby) и какие остаются.
- **I (внутренний горизонт).** По признаку κ₋ > κ₊ закрывали кандидата B. Для GH кривизна вакуума ограничена 24/ℓ⁴, но устойчивость показана только для одного потока. Нужны два встречных потока в сферическом двумерном действии башни.
- **J (четырёхмерная реализация).** Квадратичное действие возмущений чисто метрической 4D-теории с этим сферическим сектором на трёх фонах: Минковский, радиационная FLRW, внешность Хейворда.

Критерии C1–C9 остаются. Добавлен C10: внутренний горизонт (ограниченность кривизны при двух встречных потоках).

## Дополнение раунда 6 (векторно-тензорное действие в четырёх измерениях)

Итог раундов 4 и 5: на ветви Хейворда ядро неустойчиво на внутреннем горизонте (I), у двух известных чисто метрических действий нет квадратичного действия возмущений (J), отскок замкнутой Вселенной неустойчив после разворота (K).

Новый довод со стороны: статья arXiv 2508.00686 (Эйхгорн, Фернандес). В аннотации сказано: метрика Хейворда получена из четырёхмерного действия с векторными полями; регуляризующие константы есть свободные константы интегрирования («волосы»); их можно выбрать так, что чёрные дыры всех масс экстремальны и не подвержены росту массы на внутреннем горизонте. В раунде 4 эта статья не читалась.

Раунд 6 проверяет это по тем же правилам (правило решения до расчёта, независимый проверяющий, подгонки нет).

- **M (векторно-тензорное действие).** Шесть вопросов, каждый получает PASS, FAIL или OPEN:
  - M1. Хейворд есть точное решение уравнений этого действия (прямая подстановка).
  - M2. Масштаб ℓ задан теорией и один для всех объектов. FAIL, если ℓ есть константа интегрирования отдельного объекта и её ничто не фиксирует.
  - M3. Вырожденный внутренний горизонт (κ₋ = 0) получается при одних и тех же константах для всех масс. FAIL, если константы надо подбирать под каждую массу.
  - M4. Векторное поле совместимо с вектором NVG (U(1) с механизмом Хиггса, m_A = 782.6 МэВ) без нового поля. FAIL, если нужен другой вектор.
  - M5. Квадратичное действие возмущений определено и здорово на Минковском (и на FLRW, если теория её допускает). FAIL при 0/0, духе или сильной связи на масштабе выше 1/ℓ.
  - M6. То же действие даёт ограниченную кривизну в космологии (отскок или предельная кривизна) без нового числа.
- Итог по правилу: BRIDGE_CANDIDATE, если M1–M6 все PASS. EXISTENCE_ONLY, если M1 PASS, а M2 или M3 FAIL: действие допускает такую метрику, но не предсказывает ни ℓ = 2.2 км, ни κ₋ = 0. CLOSED, если M1 FAIL или M5 FAIL. Иначе OPEN.
- **N (сверка утверждений).** Проверить по репозиторию и статьям: область применимости запрета из 2404.07058; что именно в наших тестах (277/277, 9/9 спинов, кривая предельного спина) зависит от внутренней области и что отличает модель от ОТО; что известно о росте возмущений при κ₋ = 0 (степенной рост, полуклассическая неустойчивость).
