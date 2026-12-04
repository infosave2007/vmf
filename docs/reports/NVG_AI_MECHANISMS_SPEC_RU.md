# Спецификация механизмов NVG для практического ИИ и систем верификации

> **Связь с репозиторием и статус (`evidence_weight = 0.0`):** данный документ переносит конкретные математические структуры из теоретической серии `NVG/VMF` (`Papers 1–13`) в практические алгоритмы ИИ, диффузионных моделей и воспроизводимых бенчмарков. Он **дополняет** базовую интеграционную спецификацию для `CMF v2` ([NVG_TO_CMF_ENGINEERING_SPEC_RU.md](NVG_TO_CMF_ENGINEERING_SPEC_RU.md)) без изменения последнего и содержит только проверяемые вычислительные конструкции, готовые к независимому A/B-тестированию на стандартных ИИ-бенчмарках.

---

## Содержание

1. [Обзор: 5 практических механизмов из физики NVG](#1-обзор-5-практических-механизмов-из-физики-nvg)
2. [Механизм 1 — Кумулянтный детектор галлюцинаций и фазового срыва LLM ($\kappa\sigma^2$, $S\sigma$)](#2-механизм-1--кумулянтный-детектор-галлюцинаций-и-фазового-срыва-llm-kappasigma2-ssigma)
3. [Механизм 2 — Каскутон-демпфер для 1–4-шаговой диффузии, Looped-трансформеров и робототехники](#3-механизм-2--каскутон-демпфер-для-14-шаговой-диффузии-looped-трансформеров-и-робототехники)
4. [Механизм 3 — Хейвордовский анти-выбросный компандер ($\mathcal{H}_3$) для KV-кэша, 2-битного квантования, HDR и аудио](#4-механизм-3--хейвордовский-анти-выбросный-компандер-mathcalh_3-для-kv-кэша-2-битного-квантования-hdr-и-аудио)
5. [Механизм 4 — Единый саморегулирующийся конвейер инференса (`Adaptive Closed-Loop AI`)](#5-механизм-4--единый-саморегулирующийся-конвейер-инференса-adaptive-closed-loop-ai)
6. [Механизм 5 — `ProofGate / ModelPassport`: криптографическая защита бенчмарков от подделки](#6-механизм-5--proofgate--modelpassport-криптографическая-защита-бенчмарков-от-подделки)
7. [Дорожная карта PoC (от 1 дня до 4 недель) и сводная матрица ROI](#7-дорожная-карта-poc-от-1-дня-до-4-недель-и-сводная-матрица-roi)

---

## 1. Обзор: 5 практических механизмов из физики NVG

В физике `NVG/VMF` были решены пять математических проблем, каждая из которых напрямую повторяет критическое «узкое место» современных ИИ-систем:

| Проблема в физике NVG | Источник | Прямая аналогия в современном ИИ | Практический механизм и эффект |
|---|---|---|---|
| Предсказание критической точки КХД до расхождения средних | `Paper 3` (`Мост 11`) | Галлюцинация / зацикливание LLM на длинном контексте и 2-битном квантовании | **Кумулянтный монитор ($\kappa\sigma^2, S\sigma$):** ловит «фазовый срыв» за несколько токенов при оверхеде `< 0.01%` |
| Подавление «духовых» неустойчивостей без запаздывания волны ($c_T=c$) | `Papers 4, 10, 12` | Осцилляции и «звон» в 1–4-шаговой диффузии, Looped-слоях и PID-регуляторах | **Каскутон-демпфер ($\mathcal{L}_X + 2X\mathcal{L}_{XX} \equiv 0$):** нелинейный проксимальный стабилизатор без квадратичного перерегулирования |
| Устранение центральной сингулярности без искажения внешней зоны | `Papers 4, 12` | Редкие выбросы (`outliers`) в активациях и KV-кэше, ломающие 2–4-битные сетки | **Хейвордовский компандер $\mathcal{H}_3$:** точная обратимая функция сжатия с ошибкой `0.88%` при $x/x_c=0.3$ против `23.08%` у Reinhard |
| Выключение термических флуктуаций петлёй Полякова $\Phi(T)\to 0$ | `Paper 8` (`Фронтир 13`) | Избыточная трата FLOPs/VRAM на ранних шумных шагах `DiT` / `Flow Matching` | **Поляковское расписание точности поверх `LOOP_MASKS`** (см. [спецификацию CMF v2](NVG_TO_CMF_ENGINEERING_SPEC_RU.md), §3): ускорение до `1.35×–1.50×` |
| Fail-closed проверка цифр, хэшей и разделение прогноза и подгонки | `Paper 6` (`NVG-Bench`, `SPEC-v2`) | Накрученные бенчмарки и «нарисованные» таблицы в отчётах | **`ProofGate / ModelPassport`:** криптографический паспорт модели и корпуса тестов |

---

## 2. Механизм 1 — Кумулянтный детектор галлюцинаций и фазового срыва LLM ($\kappa\sigma^2$, $S\sigma$)

### 2.1 Почему стандартная энтропия и перплексия реагируют слишком поздно

В `Paper 3` (`Мост 11`) при проходе плотной материи через кроссовер/критическую точку КХД среднее число частиц меняется плавно, но **высшие кумулянты** распределения резко уходят от пуассоновской/гауссовой нормы:
- на границе фазового срыва отношение **эксцесса к дисперсии** $\kappa\sigma^2$ падает ($0.904 \to 0.087$ в RHIC BES) или меняет знак;
- отношение **асимметрии к стандартному отклонению** $S\sigma$ даёт выраженный экстремум-предвестник ($S\sigma = 0.786$).

При генерации текста в LLM происходит ровно то же самое при двух типичных сбоях:
1. **Неуверенная конфабуляция (hallucination):** распределение по top-$K$ логитам становится почти плоским или бимодальным (два конкурирующих факта). Обычная энтропия $H = -\sum p \ln p$ растёт **после** выбора ложного токена, тогда как $\kappa\sigma^2$ реагирует на смену формы хвоста распределения **сразу по логитам шага $t$**.
2. **Деградация 2-битного квантования (`q2tp`) / переполнение контекста:** отдельные каналы скрытого состояния $h_t$ теряют «ударное ядро» (вытягивается тяжёлый хвост, $\kappa\sigma^2 \gg 0$ или резко падает в бимодальность $\kappa\sigma^2 < -1$).

### 2.2 Точные формулы для вычисления на каждом токене за $O(K)$

Пусть на шаге генерации $t$ взяты top-$K$ логитов сэмплера $z_1, \dots, z_K$ (обычно $K = 64$ или $128$, они **уже отсортированы** стандартным `top_k` сэмплером) либо срез скрытого состояния последнего слоя $h_t \in \mathbb{R}^d$.

Вычисляем центральные моменты относительно среднего $\mu = \frac{1}{K}\sum_{i=1}^K z_i$:
$$m_2 = \frac{1}{K}\sum_{i=1}^K (z_i - \mu)^2 + \varepsilon, \qquad m_3 = \frac{1}{K}\sum_{i=1}^K (z_i - \mu)^3, \qquad m_4 = \frac{1}{K}\sum_{i=1}^K (z_i - \mu)^4.$$

Определяем **прямые физические аналоги кумулянтных отношений** из `Paper 3`:
$$S\sigma_t = \frac{m_3}{m_2} \quad (\text{масштабированная асимметрия}), \qquad \gamma_{1,t} = \frac{m_3}{m_2^{3/2}} \quad (\text{безразмерная асимметрия}),$$
$$\kappa\sigma_t^2 = \frac{m_4 - 3 m_2^2}{m_2} \quad (\text{кумулянтное отношение 4/2}), \qquad \gamma_{2,t} = \frac{m_4}{m_2^2} - 3 \quad (\text{безразмерный эксцесс}).$$

Для сглаживания одиночных служебных токенов (предлоги, знаки препинания) вводим скользящую EMA-базу и нормированный индекс приближения к критической точке (фазовый индикатор):
$$I_{\rm crit}(t) = w_\kappa \left|\gamma_{2,t} - \bar{\gamma}_{2,t}\right| + w_S \left|\gamma_{1,t} - \bar{\gamma}_{1,t}\right| + w_{\Delta} \left|\Delta \kappa\sigma^2_t\right|,$$
где $\bar{\gamma}_{1,t}, \bar{\gamma}_{2,t}$ — скользящие средние на базовых доверенных токенах запроса (prefill / первые токены ответа), а $(w_\kappa, w_S, w_\Delta)$ подбираются логистической регрессией на 200 размеченных примерах калибровки.

### 2.3 Вычислительная сложность и нулевая цена по памяти

- Число операций на $K = 64$ скалярах: $\sim 400$ `fma` операций на один сгенерированный токен (менее **0.005%** от стоимости одного слоя внимания 7B-модели).
- Дополнительная память VRAM: **0 байт** (не требует хранения KV-истории или вспомогательной модели-критика).

### 2.4 Готовый код мониторинга (PyTorch)

```python
from __future__ import annotations
import torch
from dataclasses import dataclass


@dataclass
class CumulantSignal:
    step: int
    s_sigma: float
    kappa_sigma2: float
    skew: float
    excess_kurtosis: float
    anomaly_score: float
    escalate_precision: bool


class CumulantPhaseMonitor:
    """Zero-VRAM early-warning monitor based on Paper 3 cumulant ratios."""

    def __init__(
        self,
        top_k: int = 64,
        ema_alpha: float = 0.08,
        threshold: float = 2.5,
        eps: float = 1e-6,
    ) -> None:
        self.top_k = top_k
        self.ema_alpha = ema_alpha
        self.threshold = threshold
        self.eps = eps
        self.step = 0
        self.ema_skew: float | None = None
        self.ema_kurt: float | None = None
        self.prev_kappa_ratio: float | None = None

    @torch.no_grad()
    def update(self, logits_1d: torch.Tensor) -> CumulantSignal:
        """Analyze top-K logits at decode step t in O(K) time."""
        vals, _ = torch.topk(logits_1d.float(), k=min(self.top_k, logits_1d.numel()))
        mu = vals.mean()
        diff = vals - mu
        m2 = diff.pow(2).mean().clamp_min(self.eps)
        m3 = diff.pow(3).mean()
        m4 = diff.pow(4).mean()

        s_sigma = (m3 / m2).item()
        kappa_sigma2 = ((m4 - 3.0 * m2.pow(2)) / m2).item()
        skew = (m3 / m2.pow(1.5)).item()
        excess_kurt = (m4 / m2.pow(2) - 3.0).item()

        if self.ema_skew is None:
            self.ema_skew = skew
            self.ema_kurt = excess_kurt
            self.prev_kappa_ratio = kappa_sigma2
            anomaly = 0.0
        else:
            dk = abs(excess_kurt - self.ema_kurt)
            ds = abs(skew - self.ema_skew)
            jump = abs(kappa_sigma2 - self.prev_kappa_ratio) / (abs(self.prev_kappa_ratio) + 1.0)
            anomaly = 0.45 * dk + 0.35 * ds + 0.20 * jump

            a = self.ema_alpha
            self.ema_skew = (1.0 - a) * self.ema_skew + a * skew
            self.ema_kurt = (1.0 - a) * self.ema_kurt + a * excess_kurt
            self.prev_kappa_ratio = kappa_sigma2

        self.step += 1
        return CumulantSignal(
            step=self.step,
            s_sigma=s_sigma,
            kappa_sigma2=kappa_sigma2,
            skew=skew,
            excess_kurtosis=excess_kurt,
            anomaly_score=anomaly,
            escalate_precision=(self.step >= 4 and anomaly >= self.threshold),
        )
```

### 2.5 Автоматические управляющие действия и протокол проверки

При срабатывании `escalate_precision == True` контур инференса выполняет одно из трёх действий без перезапуска модели:
1. **Эскалация разрядности (`q2tp -> q8_2f`):** следующие $N_{\rm recover} = 16$ токенов декодируются через ветку повышенной точности (или включается `speculative verify` по учителю).
2. **Демпфирование сэмплера:** температура снижается ($T_{\rm samp} \leftarrow 0.7\,T_{\rm samp}$), сужается `top_p`.
3. **Уведомление/маркировка:** подозрительный фрагмент ответа помечается для самопроверки RAG / tool-call.

**Критерий приёмки (бенчмарк):** на выборках `TruthfulQA` (factual) и `HaluEval` + деградация на 64K-контексте сравнивается `AUROC` раннего обнаружения (за $1\text{–}5$ токенов до ошибочного факта) против трёх базовых детекторов: (а) энтропия логитов, (б) лог-вероятность выбранного токена, (в) дисперсия скрытого состояния. Целевой выигрыш: `+0.04` к AUROC на `TruthfulQA/HaluEval` или опережение порога тревоги на `>= 2` токена.

**Внешние промышленные применения того же модуля:**
- предвестник теплового разгона Li-Ion батарей (резкое падение $\kappa\sigma^2$ дифференциального напряжения $\mathrm{d}V/\mathrm{d}t$ до роста температуры);
- вибродиагностика подшипников и турбин (импульсные пики $\gamma_2$ до роста среднего RMS шума).

---

## 3. Механизм 2 — Каскутон-демпфер для 1–4-шаговой диффузии, Looped-трансформеров и робототехники

### 3.1 Почему обычная квадратичная регуляризация даёт «звон»

При сильном сокращении шагов в диффузионных / flow-matching моделях (переход с `40` шагов к `2–4` шагам) или в итеративных `Looped Transformers` последовательные обновления $\Delta_k = x_k - x_{k-1}$ начинают осциллировать вокруг решения («звон» высокочастотных артефактов на краях объектов).

Стандартный квадратичный штраф на изменение шага (аналог обычной упругой пружины):
$$\mathcal{R}_{\rm quad} = \frac{\alpha}{2} \|\Delta_k - \Delta_{k-1}\|_2^2 \implies \nabla_{\Delta_k} \mathcal{R}_{\rm quad} = \alpha (\Delta_k - \Delta_{k-1})$$
ведёт себя плохо в двух противоположных режимах:
- при малых $\Delta_k - \Delta_{k-1}$ (плавная нормальная траектория) действует слабее, но всё равно тянет шаг назад;
- при резком скачке (законный поворот семантики/композиции) сила возврата растёт **линейно и неограниченно**, порождая инерционный «перелёт» (overshoot) в обратную сторону — классический осциллятор.

### 3.2 Тождество каскутона и его дискретный ИИ-аналог

В непрерывной теории поля каскутонный лагранжиан $\mathcal{L}(X) = \mu^2 \sqrt{2X} - V(\phi)$ (где $X = -\frac{1}{2}g^{\mu\nu}\partial_\mu\phi\,\partial_\nu\phi$) точно удовлетворяет тождеству отсутствия духовых мод из Формулы 2 ([README_RU.md](../../README_RU.md)):
$$\mathcal{L}_X + 2 X \mathcal{L}_{XX} \equiv 0, \qquad c_T = c.$$
Его главное физическое свойство — **динамический импульс насыщается константой $\pm\mu^2$** ($\partial\mathcal{L}/\partial\dot{\phi} = \mu^2\,\mathrm{sign}(\dot{\phi})$), поэтому поле работает как нединамический ограничитель скачка без собственной инерции и без «призрачных» резонансов.

В дискретном виде на последовательности шагов $k = 1, \dots, N$ (где роль градиента по шагу играет разность приращений $\delta_k = \Delta_k - \Delta_{k-1}$) получаем **каскутонный регуляризатор / проксимальный оператор**:
$$\mathcal{R}_{\rm cusc}(\Delta_k, \Delta_{k-1}) = \mu^2 \sqrt{\|\Delta_k - \Delta_{k-1}\|_2^2 + \varepsilon^2}.$$

Замкнутый проксимальный шаг корректирует кандидатное обновление $\tilde{\Delta}_k$:
$$\Delta_k^{\rm cusc} = \Delta_{k-1} + \left(1 - \frac{\eta_{\rm cusc}}{\sqrt{\|\tilde{\Delta}_k - \Delta_{k-1}\|_2^2 + \varepsilon^2}}\right)_+ \cdot (\tilde{\Delta}_k - \Delta_{k-1}),$$
либо в мягком масштабно-инвариантном виде (подходит без порога отсечения для DiT и Neural ODE):
$$s_k = \frac{\|\tilde{\Delta}_k - \Delta_{k-1}\|_2}{\sqrt{\|\tilde{\Delta}_k - \Delta_{k-1}\|_2^2 + \varepsilon_{\rm norm}^2 \|\Delta_{k-1}\|_2^2}}, \qquad \Delta_k^{\rm cusc} = \Delta_{k-1} + (1 - \alpha + \alpha s_k) (\tilde{\Delta}_k - \Delta_{k-1}),$$
а при обучении few-step дистилляции и Looped-сетей добавляется **регуляризатор кривизны**:
$$\mathcal{L}_{\rm total} = \mathcal{L}_{\rm task} + \lambda_{\rm cusc} \sum_{k=2}^K \sqrt{\|\Delta_k - \Delta_{k-1}\|_2^2 + \varepsilon^2}.$$

Ключевое отличие от $\ell_2$: градиент $\dfrac{\Delta_k - \Delta_{k-1}}{\sqrt{\|\Delta_k - \Delta_{k-1}\|_2^2 + \varepsilon^2}}$ имеет строго ограниченную норму $\le 1$, то есть **сильно гасит мелкую высокочастотную дрожь/звон**, но **не тормозит крупное законное движение** и никогда не создаёт обратной пружинной раскачки.

### 3.3 Готовая реализация (PyTorch)

```python
from __future__ import annotations
import torch
import torch.nn as nn


class CuscutonStepStabilizer(nn.Module):
    """Non-oscillatory square-root (cuscuton) step damper without overshoot."""

    def __init__(self, damp_strength: float = 0.15, eps: float = 1e-4) -> None:
        super().__init__()
        self.damp_strength = damp_strength
        self.eps = eps

    def curvature_loss(self, deltas: list[torch.Tensor]) -> torch.Tensor:
        """Smooth L_{X} + 2 X L_{XX} = 0 discrete penalty across residual/ODE steps."""
        if len(deltas) < 2:
            return deltas[0].new_zeros(())
        losses = []
        for k in range(1, len(deltas)):
            diff = deltas[k] - deltas[k - 1]
            # Per-token L2 norm over feature dimension -> bounded gradient <= 1
            norm = torch.sqrt(diff.pow(2).sum(dim=-1) + self.eps ** 2)
            losses.append(norm.mean())
        return torch.stack(losses).mean()

    @torch.no_grad()
    def stabilize_inference_step(
        self,
        delta_cand: torch.Tensor,
        delta_prev: torch.Tensor | None,
    ) -> torch.Tensor:
        """Apply bounded-gradient cuscuton damping between consecutive steps."""
        if delta_prev is None:
            return delta_cand
        diff = delta_cand - delta_prev
        diff_norm = diff.norm(dim=-1, keepdim=True)
        prev_norm = delta_prev.norm(dim=-1, keepdim=True).clamp_min(self.eps)
        scale = diff_norm / torch.sqrt(diff_norm.pow(2) + (0.25 * prev_norm).pow(2) + self.eps ** 2)
        gain = (1.0 - self.damp_strength) + self.damp_strength * scale
        return delta_prev + gain * diff
```

**Практические области:**
1. **2–4-шаговая генерация картинок/видео (`MiniMax-H3-Turbo`, `LTX-2.5`):** подавление «звенящих» контуров и межкадрового мерцания (flicker) между соседними шагами/кадрами.
2. **Looped Transformers (`LOOP_MASKS`):** предотвращение осцилляции скрытого состояния между проходами рекуррентного блока.
3. **Робототехника и дроны:** сглаживание управляющих воздействий при резких порывах ветра без фазового запаздывания классического low-pass фильтра.

---

## 4. Механизм 3 — Хейвордовский анти-выбросный компандер ($\mathcal{H}_3$) для KV-кэша, 2-битного квантования, HDR и аудио

### 4.1 Математика: почему степень 3 побеждает `tanh` и `Reinhard`

Из регулярной метрики чёрной дыры Хейворда (`Papers 4, 12`):
$$f(r) = 1 - \frac{2 M r^2}{r^3 + 2 M \ell^2}$$
следует универсальный **кубический закон насыщения** с нулевой второй производной и нулевым искажением второго порядка:
$$\mathcal{H}_3(x; x_c) = \frac{x}{\left(1 + (|x|/x_c)^3\right)^{1/3}} = x \left[1 - \frac{1}{3}\left|\frac{x}{x_c}\right|^3 + O\!\left(\left|\frac{x}{x_c}\right|^6\right)\right].$$

Свойства функции $\mathcal{H}_3$:
1. **Строгое ограничение:** $|\mathcal{H}_3(x; x_c)| < x_c$ для любого конечного или бесконечного $x \in \mathbb{R}$.
2. **Точная алгебраическая обратимость (до машинной точности `float64` $\sim 10^{-16}$):**
   $$\mathcal{H}_3^{-1}(y; x_c) = \frac{y}{\left(1 - (|y|/x_c)^3\right)^{1/3}}, \qquad |y| < x_c.$$
3. **Сверхчистая линейность в рабочей зоне** по сравнению с популярными ограничителями `Reinhard` $\frac{x}{1+|x|/x_c}$ и `tanh`:

| Относительная амплитуда $x/x_c$ | Ошибка `Reinhard` | Ошибка `tanh` | Ошибка Хейворда $\mathcal{H}_3$ | Ошибка обратного восстановления $\mathcal{H}_3^{-1}$ |
|---:|---:|---:|---:|---:|
| **`0.30`** | `23.08%` | `2.90%` | **`0.88%`** | `0.00e+00` |
| **`0.50`** | `33.33%` | `7.58%` | **`3.85%`** | `0.00e+00` |
| **`0.80`** | `44.44%` | `17.00%` | **`12.87%`** | `1.11e-16` |

Для 95% нормальных значений активаций или KV-кэша ($|x| \le 0.3\,x_c$) сжатие Хейворда портит сигнал в **26 раз меньше**, чем `Reinhard`, и в **3.3 раза меньше**, чем `tanh`, но надёжно «прибивает» редкие $10\sigma$-выбросы к потолку $x_c$.

### 4.2 Применение для 2–4-битного KV-кэша и активаций без потери редких пиков

Обычное квантование `KV-cache` на 2 или 4 бита сталкивается с проблемой: один токен-сток (attention sink) имеет амплитуду в 15–30 раз выше среднего, растягивает шкалу всего тайла из 32 чисел и уничтожает точность всех остальных 31 токена. Если применить **нелинейную шкалу Хейворда до равномерного квантования**:
1. Выбираем порог $x_c$ на группу/голову (например, $x_c = c_0 \cdot \mathrm{rms}(x)$ при $c_0 \in [3.5, 5.0]$ или перцентиль `99.9%`).
2. Сжимаем $y = \mathcal{H}_3(x; x_c) \in (-x_c, x_c)$.
3. Квантуем $y$ равномерной 2/3/4-битной сеткой на $[-x_c, x_c]$ (с обязательным отступом $\pm(1 - \delta)x_c$, чтобы не делить на 0 при декомпандировании).
4. При чтении KV-кэша в ядре внимания восстанавливаем $x_{\rm rec} = \mathcal{H}_3^{-1}(\hat{y}; x_c)$ двумя `fma` + `cbrt` (или быстрым рациональным приближением).

**Бонус в реальной жизни вне ИИ:**
- **Мастеринг-лимитер для аудио:** за счёт разложения $1 - \frac{1}{3}|x/x_c|^3$ у неискажающей огибающей нет ранней 2-й гармоники до самого порога клиппинга — звук остаётся прозрачным при высокой громкости.
- **HDR Tone Mapping для игр/фото/рендера:** сохраняет точные цвета в средних тонах и мягко сжимает яркие блики (солнце, фары) без обесцвечивания `Reinhard`.

### 4.3 Готовый код компандера и квантователя KV-кэша (PyTorch)

```python
from __future__ import annotations
import torch


def hayward_compand(x: torch.Tensor, x_c: torch.Tensor | float) -> torch.Tensor:
    """Invertible C2-smooth Hayward limiter: y = x / (1 + |x/xc|^3)^(1/3)."""
    r = (x.abs() / x_c).clamp_max(1e6)
    return x / torch.pow(1.0 + r.pow(3), 1.0 / 3.0)


def hayward_decompand(
    y: torch.Tensor,
    x_c: torch.Tensor | float,
    eps_guard: float = 1e-4,
) -> torch.Tensor:
    """Exact algebraic inverse of hayward_compand for |y| < x_c."""
    max_ratio = 1.0 - eps_guard
    r = (y.abs() / x_c).clamp_max(max_ratio)
    return y / torch.pow((1.0 - r.pow(3)).clamp_min(1e-7), 1.0 / 3.0)


def quantize_kv_hayward_uniform(
    kv: torch.Tensor,
    bits: int = 4,
    sigma_mult: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Non-linear Hayward companding -> symmetric uniform int quantization."""
    rms = kv.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    x_c = sigma_mult * rms
    y = hayward_compand(kv.float(), x_c)

    qmax = (1 << (bits - 1)) - 1  # e.g., 7 for int4
    scale = (x_c * 0.995) / qmax  # keep |y_hat| < x_c strictly
    q = torch.clamp(torch.round(y / scale), -qmax, qmax).to(torch.int8)
    return q, scale


def dequantize_kv_hayward_uniform(
    q: torch.Tensor,
    scale: torch.Tensor,
    bits: int = 4,
) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1
    x_c = (scale * qmax) / 0.995
    y_hat = q.float() * scale
    return hayward_decompand(y_hat, x_c)
```

**Критерий приёмки на `KV-cache` (`Qwen3.5` / `Llama-3`, контекст `16K–32K`):** при `int4` или `int3` KV-кэше на задачах `NIAH (Needle-In-A-Haystack)` и `WikiText-2` сравнить `per-group uniform` vs `Hayward compand + uniform` без увеличения битрейта. Целевой выигрыш: снижение $\Delta\text{PPL}$ на `>= 25%` на тяжёлохвостных слоях внимания с sink-токенами.

---

## 5. Механизм 4 — Единый саморегулирующийся конвейер инференса (`Adaptive Closed-Loop AI`)

Самый высокий практический эффект достигается, когда механизмы работают **вместе как единый замкнутый контур**, интегрированный с архитектурой [NVG_TO_CMF_ENGINEERING_SPEC_RU.md](NVG_TO_CMF_ENGINEERING_SPEC_RU.md):

```mermaid
flowchart LR
    A["Входной контекст / Шум DiT (tau)"] --> B["Предбаланс весов col[i] + Квант q2tp/q4tp"]
    A --> C["Сжатие KV-кэша компандером Хейворда H_3"]
    B --> D["Быстрый проход (Polyakov LOOP_MASKS p_keep(tau))"]
    C --> D
    D --> E["Кумулянтный монитор на каждом токене (kappa*sigma^2, S*sigma)"]
    E -- "Норма: I_crit < Порог" --> F["Выдача токена / Каскутон-демпфер шага"]
    E -- "Тревога: фазовый срыв!" --> G["Эскалация точности (q8_2f / f16) на N=16 шагов + снижение T"]
    G --> F
```

**Почему это «вау-комбинация»:**
- в 90–95% времени система летит на сверхлёгких `2-bit` весах (`col[i]`), сжатом Хейвордом KV-кэше и прореженных ранних шагах `LOOP_MASKS`;
- как только кумулянтный монитор замечает критическое перестроение хвоста логитов (риск галлюцинации), модель на 16 шагов подключает точный режим и гасит осцилляцию — **скорость 2–3 бит при надёжности почти полной точности**.

---

## 6. Механизм 5 — `ProofGate / ModelPassport`: криптографическая защита бенчмарков от подделки

Наш репозиторий уже обкатал промышленную архитектуру честности (`verification/run_verification.py`, `registry.json`, `artifact_manifest.json`, аудит `P3-S6`):
1. **Единый реестр входов (`registry`):** жёсткое разделение `calibrated` (на чём подбирали параметры) и `held_out / forecast` (независимый прогноз).
2. **Криптографическая привязка артефактов (`SHA-256`):** таблица в `README`, графики и JSON-метрики не могут расходиться с тем, что реально посчитал скрипт — при расхождении в 1 символ сборка падает (`fail-closed`).
3. **Запрет выборочного показа метрик:** фиксированный корпус (`WikiText-2` / `TruthfulQA` / `CLIP+LPIPS`), фиксированный seed и одинаковый код для сравниваемых моделей (`CMF` vs `GGUF` vs `MLX`).

Вынесение этого движка в автономный Python CLI (`proofgate verify` / `cortiq bench`) даёт любой AI-команде автоматический криптографический **паспорт модели**, который невозможно «подкрасить вручную» перед публикацией.

---

## 7. Дорожная карта PoC (от 1 дня до 4 недель) и сводная матрица ROI

| Этап | Что реализуем | Трудозатраты | Метрика успеха (Gate) |
|---|---|---|---|
| **PoC 1 (1–2 дня)** | Хейвордовский компандер $\mathcal{H}_3$ для `int3/int4` KV-кэша на готовой LLM в PyTorch | ~120 строк Python | Снижение $\Delta\text{PPL}$ на `WikiText-2` (`ctx=8192`) против обычного `int4` без смены битрейта |
| **PoC 2 (2–3 дня)** | Прогон `CumulantPhaseMonitor` на `TruthfulQA` + `HaluEval` (`q2tp-v2` и `bf16`) | ~200 строк Python | Повышение `AUROC` раннего обнаружения ошибок до конца генерации против энтропии логитов |
| **PoC 3 (4–5 дней)** | `CuscutonStepStabilizer` для 4-шаговой диффузии / Looped Transformer + `LOOP_MASKS` $\Phi(\tau)$ | Интеграция в сэмплер | `-30..45%` времени генерации (`FLUX` / `Qwen-Image` / `LTX-2.5`) при $\Delta\text{CLIP} \le 0.003$, $\text{LPIPS} \le 0.06$ |
| **PoC 4 (1–2 недели)** | Объединение `col[i]` + `Hayward KV` + `Cumulant escalation` в `CMF / cortiq` | Ядра + CLI | 2-битная модель без деградации галлюцинаций и с автоматическим JSON-паспортом `cortiq bench` |

> **Итог:** наибольший коммерческий и репутационный прорыв быстрее всего дают **PoC 1 (Хейвордовский KV-кэш)** и **PoC 2 (Кумулянтный детектор галлюцинаций)** — их можно проверить на открытой модели (`Qwen` / `Llama`) за 2–3 дня на одной GPU вообще без правки ядра CUDA/Rust, а затем встроить прямо в `CMF v2`.
