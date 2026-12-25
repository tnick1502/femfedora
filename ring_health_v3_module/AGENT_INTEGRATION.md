# AGENT_INTEGRATION — как встроить модуль Ring Health v3 в приложение

Этот файл написан для агента-разработчика. Задача «добавь модуль ring health» решается по шагам ниже. Справочник полей — `API_REFERENCE.md`; машинные схемы — `schemas/`; типы для фронтенда — `types/ring_health_v3.ts`; примеры вход/выход — `examples/`; тестовые пользователи — `demo_users/`.

Для [3.4](V3_4.md) используйте `POST /v3.4/analyze`, типы `AnalyzeRequest34`, `AnalyzeResponse34` и новый ключ кэша. Получив ответ, заменяйте весь блок прогноза одновременно. Не снимайте `detected` на клиенте по одному полю `late_or_unlogged`.

Для [3.3](V3_3.md) и 3.4 сохраните формат запроса 3.2. Если `fertility.status == "cycle_start_uncertain"`, очистите текущий прогноз и напоминания. Не открывайте диалог и не добавляйте задачу. Если `period_confirmation_required`, сохраните дату вопроса в `pending_starts` до ответа. Не добавляйте предполагаемую дату в календарь автоматически.

Ниже описана [версия 3.2](V3_2.md). [Версии 3.1 и 3.0](V3_1.md) доступны по прежним адресам.

## 0. Что это и чего это НЕ делает

Один вызов `RingHealthV32().analyze(request) -> response` возвращает два независимых блока:
- `fertility` — цикл и фертильность. День и фаза цикла; вероятность фертильного дня сегодня и прогноз на 7 дней; даты окна; оценка овуляции с датой; следующие месячные; история прошлых циклов; качество данных; подсказка подтвердить незалогированные месячные.
- `menopause` — менопаузальный переход. Стадия STRAW+10; вероятность последней менструации (FMP) в течение 6–60 мес и медианное время; ночные приливы.

НЕ делает: не даёт рекомендаций и диагнозов, это не контрацепция и не вероятность зачатия. Каждый ответ содержит `clinical_validation: "not_established"`, `mode: "demonstration"`, `recommendations: []` — показывай пользователю дисклеймер (раздел 6).

## 1. Установка

```bash
# из корня модуля (папка, где лежит этот файл)
python3.12 -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements.txt pytest httpx  # scikit-learn строго 1.9.1
python -m pytest tests -q                # 44 теста
python scripts/run_demo.py               # версия 3.0, 10 демо-профилей и 16 примеров
python scripts/run_demo.py --v32         # профили, паузы и менопауза
python scripts/replay_v32.py
```

Если модуль положен внутрь другого репозитория, импортируй пакет как `src.ring_health_v3`, запуская из корня модуля. Либо добавь корень модуля в `PYTHONPATH`. Если артефакты лежат отдельно, задай `RING_HEALTH_V3_ROOT=/путь/к/корню_модуля` — там должны быть `models/exported/ring_health/v3/` и `models/registry/ring_health_v3.json`.

## 2. Три способа вызова

### 2.1 Python (рекомендуется для бэкенда)

```python
from src.ring_health_v3.engine import RingHealthV32

ENGINE = RingHealthV32()          # создать ОДИН раз при старте: проверяет SHA256 артефактов и грузит модели (~1 с)

def analyze_user(request: dict) -> dict:
    """request — dict по схеме schemas/request-v3.2.schema.json. Потокобезопасно, без состояния между вызовами."""
    try:
        return ENGINE.analyze(request)
    except ValueError:
        return {"error": "invalid_input"}
```

### 2.2 HTTP-сервис

```bash
export RING_HEALTH_API_KEY=$(openssl rand -hex 32)
uvicorn src.ring_health_v3.api:app --host 127.0.0.1 --port 8790 --no-access-log
# или Docker: docker build -f deployment/Dockerfile -t ring-health-v3 . && docker compose -f deployment/compose.yaml up -d
```

- `POST /v3.2/analyze`, заголовок `Authorization: Bearer <ключ>`, тело — request JSON → 200 с response JSON.
- Ошибки: 401 — неверный ключ; 413 — тело больше 3 МБ; 422 — вход не прошёл проверку (`{"error":"invalid_input","details":[...]}`).
- `GET /health/ready` возвращает версию и SHA реестра. OpenAPI — `schemas/openapi.json`.
- Тело запроса не логируется. Ключ хранится только на бэкенде, в мобильный клиент его не класть.

### 2.3 Ядро femfedora (карточка, режим SHADOW)

```python
from src.ring_health_v3.adapter_core import RingFertilityComponent32, RingMenopauseComponent32
# Вымышленный пример. Для приложения возьмите реальные ответы из анкеты.
answers = {"pregnant": False, "breastfeeding": False, "hormonal_contraception": False,
           "menopausal_hormone_therapy": False, "hysterectomy": False, "bilateral_oophorectomy": False}
values = {"nights": [], "period_starts": ["2026-10-22"], "pending_starts": [], "denied_starts": []}
# вместо "nights" можно передать "oura": {"sleep": [...], "daily_readiness": [...]}
ctx = {"as_of": "2026-11-09", "profile": {"age": 24, **answers}}   # лишние ключи профиля игнорируются
card = RingFertilityComponent32().compute(values, ctx)
# card = {"component": "ring.fertility.v3.2", "mode": "SHADOW", "status": "ok|insufficient_data|not_applicable|MANUAL_REVIEW|COMPONENT_ERROR", "result": {...}}
```

## 3. Как собрать request из данных приложения

| Данные приложения | Поле request | Правило |
|---|---|---|
| сегодняшняя локальная дата пользовательницы | `as_of` | YYYY-MM-DD в её часовом поясе. Ничего после `as_of` передавать нельзя (422) |
| какие экраны нужны | `modules` | `["fertility"]`, `["menopause"]` или оба. Цикл — 18–50 лет, менопауза — 35+ |
| профиль | `profile` | Обязателен возраст `age`. Для расчёта нужны шесть явных ответов из [раздела 2.2](V3_2.md#profile). Отсутствие и `null` означают ожидание. Дополнительные `smoker`, `bmi`, `parous`, `college_education` могут оставаться неизвестными. |
| отметки начала месячных в календаре | `cycle.period_starts` | Все известные даты, без дублей. Можно старше истории кольца |
| подтверждение начала | `cycle.pending_starts`, `cycle.period_starts`, `cycle.denied_starts` | Храните открытые вопросы отдельно от отметок и отказов. После ответа пересчитайте прогноз по [правилам перехода](V3_2.md). |
| вопрос онбординга «когда начались последние месячные?» | `cycle.last_period_date` | Особенно важно для 40+ и для тех, кто не ведёт календарь |
| пользовательница подтвердила, что отмечает все месячные | `cycle.period_logs_complete` | true только при явном подтверждении |
| с какой даты ведёт календарь в приложении | `cycle.logging_since` | Помогает модели менопаузы отличить «не было месячных» от «не отмечала» |
| средняя длительность кровотечения | `cycle.menses_length` | Для фазы «менструация»; по умолчанию 5 |
| LH-тесты | `lh_tests` | `[{"date", "result": "positive"|"negative"}]` |
| дневник симптомов | `symptoms` | `logging_enabled: true`, если она ведёт дневник (тогда «нет отметки» = «не было»); `hot_flash_dates`, `night_sweat_dates` |
| анализы | `labs.fsh_iu_l`, `labs.amh_pg_ml` | `{"value", "date"}`, ФСГ в МЕ/л, АМГ в пг/мл |
| данные кольца | `nights` ИЛИ `oura` | `nights` — одна строка на локальную ночь, null = нет данных. `oura` — сырые документы Oura API v2 `sleep` и `daily_readiness`, всё за последние до 800 дней |

Пример сборки (Python):

```python
def build_request(user, today, ring_nights, period_starts, lh, symptoms, labs, modules):
    return {
        "as_of": today.isoformat(),
        "modules": modules,
        "profile": {"age": user.age, "pregnant": user.pregnant, "breastfeeding": user.breastfeeding,
                    "hormonal_contraception": user.on_pill, "menopausal_hormone_therapy": user.on_hrt,
                    "hysterectomy": user.hysterectomy, "bilateral_oophorectomy": user.ovaries_removed,
                    "smoker": user.smoker, "bmi": user.bmi, "parous": user.has_children, "college_education": user.higher_education},
        "cycle": {"infer_unlogged": False, "pending_starts": [d.isoformat() for d in user.pending_starts],
                  "denied_starts": [d.isoformat() for d in user.denied_starts],
                  "period_starts": [d.isoformat() for d in period_starts], "last_period_date": iso_or_none(user.onboarding_last_period),
                  "period_logs_complete": user.confirms_all_periods_logged, "logging_since": iso_or_none(user.calendar_started)},
        "lh_tests": [{"date": t.date.isoformat(), "result": "positive" if t.positive else "negative"} for t in lh],
        "symptoms": {"logging_enabled": user.symptom_diary_on, "hot_flash_dates": [...], "night_sweat_dates": [...]},
        "labs": {"fsh_iu_l": {"value": labs.fsh, "date": labs.fsh_date.isoformat()} if labs.fsh else None},
        "nights": [{"date": n.date.isoformat(), "temperature_deviation": n.temp_dev, "resting_hr": n.lowest_hr, "hrv_ms": n.avg_hrv,
                    "respiratory_rate": n.avg_breath, "sleep_minutes": n.total_sleep_min, "sleep_efficiency": n.efficiency,
                    "awake_minutes": n.awake_min} for n in ring_nights],
    }
```

Когда вызывать: после каждой синхронизации кольца, после изменения календаря, LH или симптомов, и раз в сутки утром. Ответ привязан к `as_of` — не переиспользуй его на следующий день. Типичное время 20–60 мс, до ~0,3 с.

## 4. Как показывать ответ

### 4.1 Статусы

| Блок | `status` | Что показать |
|---|---|---|
| любой | `profile_required` | Очистите прежний результат. Запросите все ответы из `needed` и пересчитайте. |
| fertility | `period_confirmation_required` | Уберите прошлый прогноз, сохраните даты вопросов в `pending_starts` и спросите «Менструация началась в этот день?». До ответа не показывайте виджеты 4.2. |
| fertility | `ok` | Экран цикла (4.2) |
| fertility | `anchor_required` | «Укажите дату начала последних месячных» + поле даты |
| fertility | `anchor_stale` | «Последняя отмеченная менструация была больше 100 дней назад — укажите дату последних месячных» |
| fertility | `out_of_scope` | «Прогноз цикла недоступен при {reason}» (контрацепция, беременность, ГВ, операция, ЗГТ) |
| fertility | `not_applicable_age` | Скрыть экран цикла |
| menopause | `ok` | Экран перехода (4.3) |
| menopause | `insufficient_data` | «Укажите дату последних месячных или носите кольцо хотя бы 3 недели». Поле `needed` содержит список; можно показать `stage.age_only_reference` с пометкой «по возрасту» |
| menopause | `out_of_scope`, `not_applicable_age` | Скрыть или пояснить `reason` |
| любой | HTTP 422 / `ValueError` | Ошибка данных на стороне приложения: дубль даты, дата в будущем, NaN, строка вместо числа — исправить сборку request |

### 4.2 Фертильность → UI (как в Oura Cycle Insights)

| Виджет | Поля |
|---|---|
| Главная карточка: «День цикла N · фаза» | `cycle_day`, `phase` (подписи в 4.4) |
| Плашка «Фертильное окно» | `fertile_window.in_window_today`, `today_probability`. `window.start`…`window.end`, `window.status`: past / now / upcoming |
| Мини-график на 7 дней | `fertile_window.forecast_7d[].fertile_probability` (0–1) |
| Бейдж овуляции | `ovulation.status`: predicted → «Ожидается ~{date}»; detected → «По данным кольца овуляция могла быть {date}»; likely_passed_not_confirmed → «Вероятно, прошла ~{date}, ждём подтверждения»; not_detected_possible_anovulatory_cycle → «В этом цикле подъём не обнаружен». Интервал — `interval_80` |
| Следующие месячные | `next_period.date`, `days_until`, `interval_80`. Если `late_or_unlogged` — «Месячные задерживаются или не отмечены» |
| Вопросы о прошлых циклах | При `status: ok` предложения относятся к истории. Текущий день отсчитывается от внесённой даты. |
| Инсайты | `insights`: медиана и диапазон длины цикла, `regularity`, `luteal_length_median`, `possible_anovulatory_cycles`, `short_luteal_cycles` |
| История | `history[]`: старт, длина, `ovulation_detected` + `ovulation_date` (если false — можно показать `ovulation_date_estimate` с пометкой «оценка»), `luteal_length`, `temperature_shift_c` |
| Качество данных | `data_quality.confidence = high` → «Данных достаточно». При `possible_illness_nights_last14 > 0` можно предупредить о необычных показаниях. Не утверждайте, что женщина болела. |

Цвета календаря: менструация (дни 1…`menses_length` от `cycle_start` и окно `next_period.interval_80`), фертильное окно (`window`), день овуляции (`ovulation.date`), лютеиновая фаза — после овуляции.

### 4.3 Менопауза → UI

| Виджет | Поля |
|---|---|
| Стадия | `stage.grouped.label` (reproductive / transition / postmenopause) крупно; подстадия `stage.label_ru`. Вероятности `stage.probabilities` можно дать полоской. При `stage.basis` STRAW — «Подтверждено: 12 месяцев без менструаций» |
| Признаки | `stage.straw10_criteria`: `interval_ge60` → «был перерыв ≥ 60 дней»; `persistent_diff7` → «длина циклов меняется на ≥ 7 дней» |
| Прогноз FMP | `final_menstrual_period.probability_by_months` — шкала 6/12/24/36/48/60 мес; `median_months` — «ожидаемо через ~N мес» (строки `<6` и `>60` бывают); `already_confirmed` |
| Приливы | `vasomotor.self_reported_symptom_days_last30` — по дневнику; `vasomotor.index_last30` — оценка по ночам кольца (слабый сигнал, подавать как «ночи с признаками приливов») |
| Сигналы | `signals.lnhrv_age_resid` (HRV относительно возрастной нормы, ln), `eff_mean_30`, `awake_mean_30`, `ring_ovulatory_fraction` |
| Доверие | `data_quality.confidence`, `input_pattern`, `labs_used` |

### 4.4 Подписи фаз (RU)

menstruation — «Менструация»; follicular — «Фолликулярная фаза»; fertile_window — «Фертильное окно»; ovulation — «Овуляция»; luteal — «Лютеиновая фаза»; late_luteal — «Скоро месячные»; luteal_expected — «Вероятно, лютеиновая фаза».

## 5. Типы и схемы

- `types/ring_health_v3.ts` — TypeScript-интерфейсы запроса и ответа с комментариями.
- `schemas/request-v3.2.schema.json` — JSON Schema запроса (из pydantic, авторитетная).
- `schemas/response-v3.2.schema.json` — JSON Schema ответа, включая ожидание ответов и подтверждения даты.
- `schemas/openapi.json` — OpenAPI HTTP-сервиса.

Пример клиента (TypeScript):

```ts
import type { AnalyzeRequest32, AnalyzeResponse32 } from "./ring_health_v3";
export async function analyze(req: AnalyzeRequest32): Promise<AnalyzeResponse32> {
  const r = await fetch(`${process.env.RING_HEALTH_URL}/v3.2/analyze`, {
    method: "POST", headers: { "Content-Type": "application/json", Authorization: `Bearer ${process.env.RING_HEALTH_API_KEY}` },
    body: JSON.stringify(req),
  });
  if (r.status === 422) throw new Error("ring-health: invalid input");
  if (!r.ok) throw new Error(`ring-health: HTTP ${r.status}`);
  return r.json();
}
```

## 6. Обязательный дисклеймер в UI

«Оценка по данным кольца и вашему календарю. Модель обучена на синтетических данных и не проверена клинически. Не является диагнозом, методом контрацепции или вероятностью зачатия.»

## 7. Проверка интеграции (чек-лист агента)

1. Выполните `python -m pytest tests -q`.
2. `python scripts/run_demo.py` → `26 identical, 0 different`.
3. Выполните `python scripts/run_demo.py --v31` и `python scripts/run_demo.py --v32`. Проверьте `/v3.2/analyze`, версию и SHA реестра. Подстановка ответов в скрипте допустима только для его вымышленных примеров.
4. Проверить UI на всех статусах. Готовые входы для них: `examples/fertility_new_user_*` (мало данных), `examples/fertility_calendar_only_*` (нет кольца), `examples/fertility_out_of_scope_*`, `examples/menopause_insufficient_*`, `demo_users/03_*` (подсказка о незалогированных месячных), `demo_users/05_*` (ночи болезни).
5. Не отправлять в API файлы `_ground_truth_for_qa.json` — это скрытая «истина» генератора только для QA.
