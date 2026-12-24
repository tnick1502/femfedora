# Ring Health 3.1 — анализ цикла и менопаузы по данным умного кольца

Самодостаточный модуль: код, обученные модели, контракт входов и выходов, документация для агента-интегратора, примеры и 10 тестовых пользовательниц.

Для новой интеграции выбирайте `RingHealthV31()` или `POST /v3.1/analyze`. Исходные `RingHealthV3()` и `POST /v3/analyze` воспроизводят 3.0. Веса и реестр общие. [Условия перехода и результаты проверок](V3_1.md).

## Что внутри

| Путь | Что это |
|---|---|
| `AGENT_INTEGRATION.md` | **Пошаговая интеграция**: установка, вызов (Python / HTTP / ядро), сборка запроса из данных приложения, статусы → UI, виджеты, код |
| `API_REFERENCE.md` | Все поля входа и выхода, единицы, статусы |
| `TECHNICAL_DESCRIPTION.md` | Как устроены модели, на чём обучены, качество, ограничения, переобучение |
| `types/ring_health_v3.ts` | TypeScript-типы запроса и ответа |
| `schemas/` | JSON Schema запроса и ответа, OpenAPI |
| `src/ring_health_v3/` | Python-пакет (точка входа `engine.RingHealthV3`) |
| `models/` | Артефакты (параметры модели цикла, модели менопаузы) + реестр с SHA256 |
| `examples/` | 16 пар `*_input.json` / `*_output.json`: все режимы и статусы |
| `demo_users/` | 10 реалистичных тестовых женщин (24–53 года, разные цели, привычки и профили) + `README_AGENT.md` |
| `tests/` | 24 исходных теста и 20 проверок нового контракта, включая HTTP и карточки ядра |
| `scripts/run_demo.py` | Прогон всех примеров и демо-пользовательниц со сверкой ответов |
| `deployment/` | Dockerfile + compose |
| `reports/` | Полный исследовательский отчёт, метрики, графики, доказательная база |

## Быстрый старт

```bash
# Из корня ring_health_v3_module/
python3.12 -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements.txt pytest httpx
python -m pytest tests -q
python scripts/run_demo.py           # 3.0, 26 identical, 0 different
python scripts/run_demo.py --v31     # 3.1, проверка профиля, статусов и менопаузы
OMP_NUM_THREADS=1 python scripts/check_v31.py
python -c "
import json; from src.ring_health_v3.engine import RingHealthV31
q = json.load(open('demo_users/10_tatiana_31_sparse_data/input.json'))
r = RingHealthV31().analyze(q)
print(r['fertility']['phase'], r['fertility']['fertile_window']['today_probability'], r['fertility']['ovulation'])"
uvicorn src.ring_health_v3.api:app --host 127.0.0.1 --port 8790 --no-access-log
```

Для запуска используйте Python 3.12, NumPy **2.3.5** и scikit-learn **1.9.1**. Версия NumPy 2.5.3 в реестре отражает окружение создания артефактов. Полный список зависимостей приведён в `requirements.txt`.

## Важно

Модели обучены на синтетике, откалиброванной по опубликованным исследованиям (Oura, SWAN, InterLACE, Ava, WHOOP) и реальным открытым данным (FedCycleData, NHANES). Клиническая точность на пользователях кольца не установлена. Это не диагноз, не контрацепция и не вероятность зачатия. Каждый ответ несёт `clinical_validation: "not_established"`. Дисклеймер для UI — в AGENT_INTEGRATION §6.
