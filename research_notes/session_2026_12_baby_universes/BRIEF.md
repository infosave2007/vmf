# Бриф: связь дочерних вселенных в NVG и что интересного можно посчитать (декабрь 2026)

## Вопрос автора
«Изучи новые наработки и просчитай, будет ли связь у детских вселенных, и что из интересного в физике можно рассчитать из того, что получилось у нас».

## Окружение
- Репозиторий /home/user/vmf (ветка claude/funny-maxwell-upay9q, в неё влит свежий upstream master).
- Python: /home/user/vmf/.venv-research/bin/python (numpy 1.26.4, scipy 1.13.1, mpmath, sympy). Запуск: `cd /home/user/vmf && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=verification .venv-research/bin/python -B ...`.
- Один вычислительный процесс на агента (4 CPU делятся между агентами); каждый прогон до ~15 минут.
- Пиши ТОЛЬКО в /home/user/vmf/research_notes/session_2026_12_baby_universes/<твоя-подпапка>/. Отслеживаемые файлы репозитория не меняй, ничего не коммить (коммитит оркестратор). Промежуточные результаты сохраняй на диск сразу: контейнер может перезапуститься.
- Никогда не передавай --write чужим продюсерам.

## Новые наработки автора (прочитать первыми)
- docs/unified/NVG_CYCLE9_SIX_FRONTIERS_2026_11_30_RU.md, раздел «Frontier 15» (дочерние вселенные в ядре Хейворда, израэлевская сшивка BGG/FMM, древо энтропии против цикла Толмана, предел D→∞, спектральная размерность), раздел «Frontier 16» (эргосфера Керра–Хейворда, порог M_crit = 1.9369 M_sun).
- verification/nvg_frontier15_baby_universe_israel_larged.py и его *_results.json: ρ_c = U_W(0) = 1.429e11 МэВ⁴, ℓ_NVG = 2.2017 км, натяжение стенки γ_QCD = 1.44e-19, порог M̃_baby = 0.5, M_baby = 0.7455 M_sun, S_dS,core = 5.83e76.
- docs/unified/NVG_CYCLE10_FIVE_FRONTIERS_2026_11_30_RU.md (Frontier 22: остатки Хейворда, кривая Пейджа), verification/nvg_frontier22_hayward_hawking_page_remnants.py, nvg_frontier4_hayward_qnm_shadow_lisa.py, nvg_hayward_evaporation.py, nvg_frontier16_kerr_hayward_ergoregion_stability.py, nvg_cyclic_bounce.py, docs/reports/BLACK_HOLES_AND_CYCLES_RU.md, docs/reports/COVARIANT_BOUNCE_COMPLETION_RU.md.
- Итоги нашей работы: NVG_ANCHORS_AND_MISSING_ELEMENT_2026_11_14_RU.md, NVG_CREATIVE_CONVERGENCE_2026_11_06_RU.md (они могли переехать в docs/; найди через `git ls-files | grep`).

## Стандарты
- Сначала проверить валидацией (учебный предел или опубликованное число), потом применять.
- Ноль новых непрерывных параметров, если задача явно не считает их. Дискретные выборы перечислить с выводом.
- Разделять: выведено / подогнано / сравнение с удержанными данными / неблагоприятный результат. Неблагоприятное сообщать как результат.
- Любое утверждение о «связи» вселенных формулировать операционно: какой сигнал, какой наблюдатель, по какой кривой, с какой вероятностью или каким действием.
- Простой язык, числа с единицами и файлом-источником.

## Выход
`result.json` в своей подпапке: question, declared_before_compute, derivation, validation, key_results (список), answer_connection (если относится), verdict_text, caveats, interesting_follow_ups. Финальный текст: краткая сводка результатов и путь. Только результаты.
