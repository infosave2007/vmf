# Бриф: можно ли сделать W = 0 устойчивым или метастабильным (декабрь 2026)

## Задача
Ветка с ядрами Хейворда и дочерними вселенными берёт плотность ядра ρ_c = U_W(0). Проверка показала: W = 0 есть вершина дилатонного потенциала, а не ложный вакуум. Тахионная масса 880 МэВ, ядро де Ситтера при этой плотности распадается примерно за 1e-24 с. Файлы: research_notes/session_2026_12_baby_universes/causal/result.json, causal/refute/refute.json, отчёт NVG_BABY_UNIVERSES_AND_COMPUTABLE_PHYSICS_2026_12_04_RU.md.
Найти в действии механизм, который делает W = 0 устойчивым или метастабильным, либо даёт ядру энергию из другого источника. Новых подгоночных параметров не вводить; дискретные выборы перечислять с выводом; если без параметра не выходит, посчитать минимальный параметр и сказать это прямо.

## Окружение
- Репозиторий /home/user/vmf (рабочая ветка). Python: /home/user/vmf/.venv-research/bin/python (numpy 1.26.4, scipy 1.13.1, mpmath, sympy). Запуск: `cd /home/user/vmf && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=verification .venv-research/bin/python -B ...`.
- Один вычислительный процесс на агента; прогон до ~15 минут.
- Писать ТОЛЬКО в /home/user/vmf/research_notes/session_2026_12_w0_vacuum/<подпапка>/. Отслеживаемые файлы не менять, ничего не коммитить. Промежуточные результаты сразу на диск.

## Источники
- Потенциалы автора: verification/nvg_frontier15_baby_universe_israel_larged.py (ρ_c = U_W(0) = 1.429e11 МэВ⁴, ℓ_NVG = 2.2017 км), docs/unified/NVG_PAPER2_TRACE_ANOMALY_DILATON_2026_11_28_RU.md (дилатон следовой аномалии, варианты Мигдала-Шифмана и SVZ), README.md («core formulas»).
- Действие: W0 = 859 МэВ, λ = 1.05, U = λ(W²−W0²)²/4, масса нуклона M* = g_s W (g_s = M_N/W0), масса вектора m_A = q_φ W (q_φ = m_ω/W0), g_ω = 10.12; каскутон: docs/reports/COVARIANT_BOUNCE_COMPLETION_RU.md.
- Ядро Хейворда: verification/nvg_frontier4_hayward_qnm_shadow_lisa.py, nvg_frontier16_kerr_hayward_ergoregion_stability.py, nvg_frontier22_hayward_hawking_page_remnants.py.

## Критерии (объявлены до расчёта)
- (M) Метастабильность: у W = 0 есть локальный минимум эффективного потенциала, и время жизни (баунс-действие B) больше характерного времени задачи: возраст Вселенной для вакуума, время жизни ядра или чёрной дыры для ядра.
- (D) Ядро де Ситтера: уравнение состояния ядра p ≈ −ρ с точностью, достаточной для метрики Хейворда; иначе указать, какая метрика получается.
- (H) Последствия: пересчитать ℓ, порог Хейворда M_crit, порог дочерней вселенной и сравнить с числами автора.
- Валидация на учебном пределе до применения к NVG.

## Выход
result.json в своей подпапке: question, declared_before_compute, derivation, validation, key_results, verdict (stabilizes / metastable_conditional / does_not_stabilize / undecidable), verdict_text, new_parameters (число и список), consequences_for_cores, caveats. Финальный текст: краткая сводка и путь. Только результаты.
