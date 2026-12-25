# Ring Health 3.2 — анализ цикла и менопаузы по данным умного кольца

Самодостаточный модуль: код, обученные модели, контракт входов и выходов, документация для агента-интегратора, примеры и 10 тестовых пользовательниц.

Версия [3.2.0](V3_2.md) ждёт ответа на вопрос о текущем цикле и проверяет шесть ответов профиля. Выберите `RingHealthV32()` или `POST /v3.2/analyze`. До обновления клиента остаются доступны [3.1 и 3.0](V3_1.md). Все три версии используют один реестр и одни веса.

## Что внутри

| Путь | Что это |
|---|---|
| `AGENT_INTEGRATION.md` | **Пошаговая интеграция**: установка, вызов (Python / HTTP / ядро), сборка запроса из данных приложения, статусы → UI, виджеты, код |
| `API_REFERENCE.md` | Все поля входа и выхода, единицы, статусы |
| `TECHNICAL_DESCRIPTION.md` | Как устроены модели, на чём обучены, качество, ограничения, переобучение |
| `types/ring_health_v3.ts` | TypeScript-типы запроса и ответа |
| `schemas/` | JSON Schema запроса и ответа, OpenAPI |
| `src/ring_health_v3/` | Python-пакет (точка входа `engine.RingHealthV32`) |
| `models/` | Артефакты (параметры модели цикла, модели менопаузы) + реестр с SHA256 |
| `examples/` | 16 пар `*_input.json` / `*_output.json`: все режимы и статусы |
| `demo_users/` | 10 реалистичных тестовых женщин (24–53 года, разные цели, привычки и профили) + `README_AGENT.md` |
| `tests/` | Проверки всех трёх версий, HTTP, карточек ядра и повторной синхронизации |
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
python scripts/run_demo.py --v32     # сравнение с 3.1 при одинаковых явных ответах
python scripts/replay_v32.py         # один и тот же пример до и после
OMP_NUM_THREADS=1 python scripts/check_v31.py
OMP_NUM_THREADS=1 python scripts/check_v32.py
uvicorn src.ring_health_v3.api:app --host 127.0.0.1 --port 8790 --no-access-log
```

Для полной сборки используйте Python 3.12, NumPy **2.3.5** и scikit-learn **1.9.1**. Версия NumPy 2.5.3 в реестре отражает окружение создания артефактов. Полный список зависимостей приведён в `requirements.txt`.

В режиме проверки только цикла `python scripts/replay_v32.py` не импортирует scikit-learn и joblib. Ему нужны NumPy, pandas, SciPy и Pydantic. Проверка контрольных сумм всех четырёх файлов остаётся включённой.

## Важно

Модели обучены на синтетике, откалиброванной по опубликованным исследованиям (Oura, SWAN, InterLACE, Ava, WHOOP) и реальным открытым данным (FedCycleData, NHANES). Клиническая точность на пользователях кольца не установлена. Это не диагноз, не контрацепция и не вероятность зачатия. Каждый ответ несёт `clinical_validation: "not_established"`. Дисклеймер для UI — в AGENT_INTEGRATION §6.
