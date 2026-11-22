"""Исходный каталог сайта; сохранение материала не означает клинического допуска."""

from __future__ import annotations

import json
from pathlib import Path

from ..common.validation import choice


def list_fomin_tools() -> tuple[dict, ...]:
    """Вернуть все 34 раздела исходного сайта, включая таблицы и визуальные шкалы.

    :return: новые словари с идентификаторами, названиями и исходными URL
    """
    records = json.loads(Path(__file__).with_name("fomin_catalog.json").read_text())
    return tuple({"id": name, "title": record["title"],
                  "url": "https://calculator.fomin-clinic.ru" + record["route"], "kind": record["kind"]}
                 for name, record in records.items() if record.get("listed_in_main_catalog", True))


def get_fomin_reference(tool_id: str) -> dict:
    """Вернуть текст, первичные ссылки и локальные материалы выбранного раздела.

    Таблицы контрацептивов, дифференциального диагноза холестаза и доз НМГ остаются
    справочниками, а не универсальными автоматическими назначениями.

    :param tool_id: идентификатор из list_fomin_tools, без /tools/;
        также доступны скрытые компоненты caro, homa, quicki, qol, pelvis-pain
    :return: отдельный словарь; local_assets — пути относительно корня проекта
    """
    registry = json.loads(Path(__file__).with_name("fomin_catalog.json").read_text())
    selected = choice(tool_id, "tool_id", tuple(registry))
    record = registry[selected]
    source_url = ("https://calculator.fomin-clinic.ru" + record["route"] if record["route"]
                  else "https://calculator.fomin-clinic.ru/assets/js/app.js")
    return {**record, "source_url": source_url,
            "local_assets": ["research/sources/clinical_rules/fomin" + path for path in record["assets"]],
            "snapshot_date": "2026-11-03", "clinical_use_approved": False}
