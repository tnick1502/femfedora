"""Assemble the standalone v1.1 logic document and a reproducible agent handoff bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCUMENT = ROOT / "docs/FemFedora_Core_Logic_v1.1.md"
RECEIPT = ROOT / "research/reports/pregnancy_timeline_validation_2026_12_06.json"
BUNDLE = ROOT / "output/FemFedora_Core_v1.1_agent_package.zip"


def sha256(path: Path) -> str:
    """Compute an artifact checksum.

    :param path: existing artifact
    :return: hexadecimal SHA-256
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cell(value: object) -> str:
    """Escape a complete value for one Markdown table cell.

    :param value: value to display
    :return: single-line Markdown text
    """
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return text.replace("|", "&#124;").replace("\n", " ")


def build_document() -> dict:
    """Build the complete document from the historical logic and canonical new timeline.

    :return: document integrity metadata
    """
    base = (ROOT / "docs/FemFedora_Core_Logic_v1.0.md").read_text(encoding="utf-8")
    base = base.replace("Версия логики: 1.0.", "Версия логики: 1.1.", 1)
    base = base.replace("все 89 пунктов имеющегося пакета плана", "все 89 исходных пунктов плана в историческом приложении C", 1)
    notice = (
        "**Обновление v1.1 — приоритет временной шкалы.** Действующая целевая спецификация календаря "
        "находится в разделе 27 и в `core/knowledge/timeline.yaml` (формат `pregnancy-timeline/1.1`). "
        "Она содержит 89 подробно описанных позиций: 76 базовых и 13 новых; ещё 13 прежних риск-модулей "
        "сохранены отдельно как решения миграции. Прежняя сумма 76+13 в приложении C — другой, исторический набор. "
        "При расхождении сроков, применимости, методов или доказательств выполнения применяются раздел 27 и новый YAML. "
        "Описания фактически выполненных проверок в разделах 3 и 26 относятся к предыдущему срезу; "
        "исходный протокол проверки спецификации приведён в разделе 27.18. "
        "Адаптер рассчитывает недельное состояние по 89 позициям для приложения, зоны и консилиума. "
        "Внутренний API v2 возвращает полную врачебную проекцию в режиме preview.\n\n"
    )
    base = base.replace("## Как пользоваться этим файлом\n\n", "## Как пользоваться этим файлом\n\n" + notice, 1)
    base = base.replace("26. Источники и протокол выполненной проверки\n", "26. Источники и протокол выполненной проверки\n27. Полная временная шкала v1.1 и договор внедрения\n", 1)
    base = base.replace("## Приложение C. Все 89 пунктов имеющегося пакета плана", "## Приложение C. Исторический реестр 89 исходных пунктов плана")

    handoff = (ROOT / "docs/Pregnancy_Timeline_Implementation_v1.1.md").read_text(encoding="utf-8")
    handoff = handoff.split("\n", 1)[1].lstrip()
    handoff = re.sub(r"^## (\d+)\. (.+)$", r"### 27.\1. \2", handoff, flags=re.MULTILINE)
    timeline_text = (ROOT / "core/knowledge/timeline.yaml").read_text(encoding="utf-8")
    spec = yaml.safe_load(timeline_text)
    parts = [base.rstrip(), "\n## 27. Полная временная шкала v1.1 и договор внедрения\n", handoff.rstrip(),
             "\n### 27.14. Сверка всех строк предоставленных изображений\n",
             "| ID | Исходный пункт | Решение | Позиции календаря | Обоснование |\n|---|---|---|---|---|"]
    for row in spec["photo_reconciliation"]:
        parts.append("| " + " | ".join(cell(row[key]) for key in ("id", "image_claim", "decision", "item_ids", "correction")) + " |")
    parts.extend(["\n### 27.15. Полный каталог нового календаря\n",
                  "| ID | Назначение | Категория | Точное расписание | Доказательства |\n|---|---|---|---|---|"])
    for item in spec["items"]:
        parts.append("| " + " | ".join(cell(value) for value in (item["id"], item["title"], item["category"], item["schedule"], item["evidence"]["codes"])) + " |")
    parts.extend(["\n### 27.16. Полный канонический YAML\n",
                  "Это содержимое `core/knowledge/timeline.yaml`. Редактируется канонический файл, затем документ пересобирается. Совместимые поля прежнего движка включены в конце и явно помечены.\n",
                  "```yaml\n" + timeline_text.rstrip() + "\n```",
                  "\n### 27.17. Полная JSON Schema\n", "```json\n" + (ROOT / "core/knowledge/timeline.schema.json").read_text().rstrip() + "\n```",
                  "\n### 27.18. Фактический протокол проверки нового среза\n",
                  "Протокол описывает выполненные проверки. Он не подтверждает клиническое качество на пациентках, работу живой LLM или приёмку целевой PostgreSQL/pinned-сборки.\n",
                  "```json\n" + RECEIPT.read_text().rstrip() + "\n```",
                  "\n### 27.19. Передача агенту\n",
                  "Архив `output/FemFedora_Core_v1.1_agent_package.zip` фиксирует срез на дату его сборки. В пакет входят полный документ, YAML, JSON Schema, код ядра, библиотека форм, регрессии, первичные материалы и инструменты сборки. Начальная инструкция — `AGENT_START_HERE.md`; `PACKAGE_MANIFEST.json` связывает каждый включённый файл с SHA-256. В архиве сохранены относительные пути проекта.\n",
                  "При технической приёмке запустите проверку YAML и контрольных сумм PDF, затем тесты расчёта через журнал и API v2. Клиническое переключение требует медицинского выпуска пакета.\n"])
    body = "\n\n".join(parts).rstrip() + "\n"
    json_blocks = re.findall(r"^```json\n(.*?)^```", body, re.DOTALL | re.MULTILINE)
    yaml_blocks = re.findall(r"^```yaml\n(.*?)^```", body, re.DOTALL | re.MULTILINE)
    for block in json_blocks:
        json.loads(block)
    for block in yaml_blocks:
        yaml.safe_load(block)
    DOCUMENT.write_text(body, encoding="utf-8")
    return {"document": str(DOCUMENT.relative_to(ROOT)), "sha256": sha256(DOCUMENT),
            "json_blocks_parsed": len(json_blocks), "yaml_blocks_parsed": len(yaml_blocks)}


def build_bundle() -> dict:
    """Package the complete development handoff without credentials or runtime databases.

    :return: archive integrity metadata
    """
    paths: set[Path] = set()
    for folder in ("core", "src/clinical_rules", "clinical", "research/sources/clinical_rules", "tests/unit/clinical_rules"):
        for path in (ROOT / folder).rglob("*"):
            if (path.is_file() and not path.is_symlink() and "__pycache__" not in path.parts
                    and ".pytest_cache" not in path.parts and path.suffix not in {".pyc", ".db", ".sqlite", ".sqlite3"}
                    and (not path.name.startswith(".env") or path.name == ".env.example")):
                paths.add(path)
    for name in (
        "src/__init__.py", "docs/FemFedora_Core_Logic_v1.0.md", "docs/FemFedora_Core_Logic_v1.1.md",
        "docs/Pregnancy_Timeline_Implementation_v1.1.md", "docs/core_reasoning_audit_2026_12_06.md",
        "docs/core_weekly_audit_2026_12_07.md", "docs/core_expert_followup_2026_12_07.md",
        "docs/Pregnancy_Reasoning_Engine_RU.md", "tools/build_core_spec_v1_1.py",
        "tools/build_pregnancy_timeline_spec.py", "tools/validate_pregnancy_timeline.py",
        "tools/deep_audit_clinical_rules.py", "tools/mutation_check_clinical_thresholds.py",
        "research/reports/pregnancy_timeline_validation_2026_12_06.json",
        "research/reports/core_independent_validation_2026_12_06.json",
        "research/reports/core_reasoning_validation_2026_12_06.json",
        "research/reports/clinical_deep_audit_checks_2026_11_03.json",
        "research/reports/clinical_threshold_mutations_2026_11_03.json",
    ):
        path = ROOT / name
        if not path.is_file():
            raise FileNotFoundError(name)
        paths.add(path)
    start = """# FemFedora Core v1.1: начало работы агента

Полная логика: `docs/FemFedora_Core_Logic_v1.1.md`. Новая временная шкала: `core/knowledge/timeline.yaml`.
Сначала прочитать раздел 27 полного документа и `docs/Pregnancy_Timeline_Implementation_v1.1.md`.
Архив — комплект для реализации и технического развёртывания в среде разработки.
Адаптер рассчитывает одно недельное состояние для приложения и врача. Полный врачебный расчёт доступен через `GET /v2/episodes/{id}/state`.

Из корня распакованного архива:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install PyYAML==6.0.3
.venv/bin/python tools/validate_pregnancy_timeline.py --verify-source-files
.venv/bin/python -m pip install -r core/requirements-dev.txt
.venv/bin/python -m pytest core/tests tests/unit/clinical_rules -q
```

На целевой машине проверить все тесты, включая локальный HTTP-тест. В исходной ограниченной среде он был исключён.
Версии реально использованных пакетов и границы проверки — в `research/reports/pregnancy_timeline_validation_2026_12_06.json`.
Установку и проверку закреплённой production-сборки нужно выполнить на целевой машине.

Порядок разработки: occurrence-модель и точные дни; реальные визиты; повторы и назначения;
трёхзначная применимость/RhD; распределение evidence; переходы эпизода; API-проекции; уведомления.
Переиспользовать pure-функции и регрессии из `core/pregnancy_core/timeline_spec.py` и `core/tests/test_timeline_spec.py`.
Preview не является готовым клиническим планом. Подпись врача и права доступа проверяются вне preview.
Не включать неутверждённые медицинские пакеты и не трактовать `allow_draft` как клинический допуск.
Сохранить историю 53 форм; мужские и специальные формы остаются за отдельными продуктовыми профилями.
Наличие исходных бланков в архиве не даёт прав на их распространение или клиническое использование.

Для пересборки из уже проверенных источников:

```bash
.venv/bin/python tools/build_pregnancy_timeline_spec.py
.venv/bin/python tools/validate_pregnancy_timeline.py --verify-source-files
.venv/bin/python tools/build_core_spec_v1_1.py --bundle
```

Перед пересборкой документа после изменения кода обновить фактический протокол тестов: сборщик не проводит их повторно.
Все payload-файлы связаны с SHA-256 в `PACKAGE_MANIFEST.json`; сам manifest не хеширует себя.
"""
    manifest = {"package": "FemFedora_Core_v1.1_agent_package", "prepared_on": "2026-12-06",
                "clinical_activation_approved": False, "weekly_calendar_preview_runtime_implemented": True,
                "files": {str(path.relative_to(ROOT)): sha256(path) for path in sorted(paths)},
                "generated_files": {"AGENT_START_HERE.md": hashlib.sha256(start.encode()).hexdigest()}}
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(BUNDLE, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(paths):
            archive.write(path, str(path.relative_to(ROOT)))
        archive.writestr("AGENT_START_HERE.md", start)
        archive.writestr("PACKAGE_MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    with ZipFile(BUNDLE) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive CRC validation failed")
        for name, expected in manifest["files"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError(f"Archive checksum mismatch: {name}")
        for name, expected in manifest["generated_files"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError(f"Generated checksum mismatch: {name}")
    return {"archive": str(BUNDLE.relative_to(ROOT)), "bytes": BUNDLE.stat().st_size,
            "sha256": sha256(BUNDLE), "payload_files": len(paths) + 2, "crc_and_sha256_verified": True}


def main() -> None:
    """Build the self-contained document and optionally the verified agent archive.

    :return: None
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", action="store_true")
    args = parser.parse_args()
    result = build_document()
    if args.bundle:
        result.update(build_bundle())
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
