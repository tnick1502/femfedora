# Синтетический стенд трёх модулей

Контур `fem-ml-stage` независим от действующего EMO. Временный сервер запускает отдельный PostgreSQL 16 с разными ролями и БД, три API, фоновую очистку EMO и внутренний Node BFF из репозитория приложения. Не указывать здесь Supabase, ключи провайдеров, настоящие профили, анкеты, речь, тексты и анализы. Порты опубликованы исключительно на loopback. У BFF нет опубликованных портов.

У стенда закреплена [инженерная версия EMO](../../emo_core/docs/PILOT_2026_12.md). В emo.env задать PILOT_RELEASE=2026-12-12.1, в stage.env включить ML_RING_MANUAL_ENABLED, ML_RING_ANALYZE_ENABLED и ML_RING_DISPLAY_ENABLED. Внешний импорт с устройства остаётся выключенным. BFF стенда обслуживает внутренние вызовы и задания. Полный интерфейс ручного ввода запускается из сборки приложения с тестовой авторизацией. Не добавлять публичные маршруты к служебному BFF.

## Развёртывание с нуля

1. Создать каталог `/opt/fem-ml-stage` с правами 0700. Перенести туда файлы этого каталога. Внутри однократно запустить `python3 configure.py` на Linux с OpenSSL 3. Скрипт создаёт новые локальные пароли, RSA и случайные идентификаторы. Не перезаписывать файлы на существующем томе. Указать в закрытом `.env` теги `RELEASE`, `RING_RELEASE` и `BFF_RELEASE`. Тег RELEASE объединяет Reasoning и EMO. Проверять ID образов и фиксировать их для отката.
2. В каталог `src` передать из проверенного коммита только `core`, `src/__init__.py`, `src/clinical_rules`, `emo_core` и автономный `ring_health_v3_module` через git archive. Исключить рабочие env и локальные артефакты. Сборка из корня архива выполняется следующими командами, с экспортированными тегами.

```sh
docker build -f core/Dockerfile -t fem-stage-reasoning:"$RELEASE" .
docker build -t fem-stage-emo:"$RELEASE" emo_core
docker build -f ring_health_v3_module/deployment/Dockerfile -t fem-stage-ring:"$RING_RELEASE" ring_health_v3_module
```

3. В корне стенда запустить `docker compose up -d --wait pg`. Затем `docker compose run --rm --no-deps reasoning python -m pregnancy_core.migrate` и `docker compose run --rm --no-deps emo alembic upgrade head`. Включить `docker compose up -d --wait reasoning emo ring retention`. Проверить версии БД 5 и dc94f731cfe1. Фоновая очистка выполняет `emo-config prune` при старте и раз в сутки. При сбое повтор через 10 минут. Отправка инициативных сообщений выключена.
4. Создать SSH-туннель к тому же loopback для портов 18543 (PG), 18780 (Reasoning), 18781 (EMO), 18790 (Ring). Передать только сгенерированные файлы стенда `integration.env`, `test_*.env`, `bff.env` в закрытый локальный каталог приложения. Не передавать на стенд параметры рабочей базы. Запустить `node --env-file=.claude/integration.env --import tsx scripts/migrate-ml.ts` из приложения. Пустую фикстуру `scripts/ml-stage/fixture.sql` подавать из каталога стенда на вход `docker compose exec -T pg psql -X -U integration -d integration -v ON_ERROR_STOP=1`.
5. Для внутренней проверки собрать в приложении `node_modules/.bin/esbuild scripts/ml-stage/server.ts --bundle --platform=node --target=node22 --outfile=server.cjs --external:pg-native`. Передать только сборку и файлы Dockerfile, compose.yaml из scripts/ml-stage в подкаталог `bff`. Собрать `docker build -t fem-stage-bff:"$BFF_RELEASE" bff`. Скопировать bff/compose.yaml в compose.override.yaml, выполнить `docker compose up -d --wait bff`. Разрешены только JWKS и проверка разрешения. Воркер запускает четыре задания, канал уведомлений отсутствует. Для нового сквозного теста заменить оба значения EMO_TEST_USER_ID и ML_SYNTHETIC_USERS одним свежим UUID локально и в bff.env стенда, пересоздать BFF. Не удалять старые запреты повторного создания.

## Проверка и откат

- Контролировать `docker compose ps`, ожидаемые ID контейнеров, нагрузки, время последнего успеха и failures в ml.worker_status на integration. После перезапуска повторить проверку readiness и дождаться следующего цикла. Общий проект рассчитан на несколько последовательных синтетических сценариев, без гарантии производственной нагрузки.
- Перед обновлением остановить писателей, сохранить прежние теги и Compose. `./backup-check.sh` проверяет имя PG-контейнера, создаёт три локальных архива в закрытом каталоге, восстанавливает каждый в отдельной временной БД, сверяет версию миграций и контрольные суммы файлов. Удаляются только созданные проверкой временные БД. Базы тестов одноразовые. Архивы разных БД не гарантируют единого момента времени. Внешнего резервирования здесь нет.
- При отказе остановить BFF и retention, вернуть совместимые с новой схемой образы и конфигурацию. Не запускать старый BFF, который не учитывает приватное хранение Ring или отзывы. Для восстановления использовать отдельный закрытый экземпляр. Перед подключением повторить удаления, изменения разрешений и блокировки, сверить очереди, запустить проверки прав и недоступности удалённого. Не включать выдачу при расхождении. Нельзя восстанавливать поверх действующего тома или сбрасывать его.
- Эталон проверки Ring — образ с тем же родительским слоем, pytest 8.4.2 и httpx2 2.18.1 только в тестовом слое, примонтированные read-only tests, examples, demo_users, schemas под /app. Выполнить `python -m pytest -q -p no:cacheprovider tests` без сети. Сверить 26 ответов запущенного API с файлами через scripts/check-ring-contract.ts в приложении.
