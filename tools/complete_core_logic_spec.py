"""Append complete project registries to the unified core implementation specification."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "src/clinical_rules"
TARGET = ROOT / "docs/FemFedora_Core_Logic_v1.0.md"
MARKER = "\n## Приложение A. Решение по всем 53 формам\n"


def cell(value: object) -> str:
    """Encode a value in one Markdown table cell without hiding structured values.

    :param value: source value
    :return: safe one-line Markdown cell
    """
    if isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    else:
        text = "—" if value is None else str(value)
    return text.replace("|", "&#124;").replace("\n", " ")


def append_registries() -> None:
    """Append exact inventories and evidence references after the authored core logic.

    :return: None
    """
    text = TARGET.read_text(encoding="utf-8").split(MARKER)[0]
    selection = json.loads((BASE / "forms/selection.json").read_text())
    forms = json.loads((BASE / "forms/index.json").read_text())
    by_id = {row["id"]: row for row in forms}
    source_registry = json.loads((BASE / "evidence/sources.json").read_text())
    assert len(forms) == len(selection["forms"]) == 53
    assert len({row["id"] for row in selection["forms"]}) == 53
    assert set(by_id) == {row["id"] for row in selection["forms"]}
    chunks = [text, MARKER]
    chunks += ["\n| ID формы | Профиль | Этап/область | Обоснование |\n|---|---|---|---|\n"]
    for row in selection["forms"]:
        chunks.append("| " + " | ".join(cell(row[k]) for k in ("id", "profile", "stage", "reason_ru")) + " |\n")
    chunks.append("\nИсходные библиотечные формы сохраняют собственный clinical_status и software_clinical_approval. Отбор не повышает ни один из этих статусов.\n")
    chunks.append("\n## Приложение B. Входы и все документированные ветви 20 основных форм\n")
    used_sources = set()
    for row in selection["forms"]:
        if row["profile"] != "pregnancy":
            continue
        form = yaml.safe_load((BASE / by_id[row["id"]]["path"]).read_text())
        folder = (BASE / by_id[row["id"]]["path"]).parent
        result = yaml.safe_load((folder / "results.yaml").read_text())
        chunks.append(f"\n### B. {row['id']}\n\n{form['title']}. Применимость: {row['reason_ru']}\n\n")
        chunks.append("Расчёт: " + result["formula_ru"] + "\n\n")
        chunks.append("Единицы результата: " + result.get("unit_ru", "определяются контрактом функции") + ".\n\n")
        chunks.append("Недостающие данные: " + result.get("missing_data_ru", "по контракту функции") + "\n\n")
        chunks.append("Функция: `" + form["function"]["import_path"] + "`. Фиксированные аргументы исходной формы: `" + cell(form["function"]["fixed_arguments"]) + "`. Они описывают эту редакцию формы; новую редакцию протокола нельзя выбрать молча.\n\n")
        chunks.append("| Поле | Точная схема ответа | Единица | Условие видимости |\n|---|---|---|---|\n")
        for field in form["fields"]:
            unit = (field.get("unit") or {}).get("code")
            chunks.append("| " + " | ".join(cell(v) for v in [field["id"], field["answer"], unit, field.get("visible_when")]) + " |\n")
        bindings = {field["id"]: field.get("binding") for field in form["fields"]}
        chunks.append("\nПолная привязка ответов и межполевые проверки этой редакции:\n\n```json\n" + json.dumps({"function": form["function"], "bindings": bindings, "rules": form["rules"]}, ensure_ascii=False, indent=2) + "\n```\n")
        chunks.append("\n| Условие исходной функции | Код результата | Интерпретация | Срочный признак |\n|---|---|---|---|\n")
        for rule in result["rules"]:
            chunks.append("| " + " | ".join(cell(rule.get(k)) for k in ["condition_ru", "code", "conclusion_ru", "urgent"]) + " |\n")
        if result.get("notes_ru"):
            chunks.append("\nОграничения: " + result["notes_ru"] + "\n")
        sources = result.get("source_ids", [])
        used_sources.update(sources)
        chunks.append("\nИсточники этой реализации: " + ", ".join("`" + sid + "`" for sid in sources) + ". Версия Python-реализации и формы закрепляется хешем пакета.\n")
    chunks.append("\n## Приложение C. Все 89 пунктов имеющегося пакета плана\n\nНиже — точный перенос имеющихся данных проекта, а не вновь утверждённый универсальный календарь. Для каждого сохранены ID, исходное окно, условие, доказательство и источник. До clinical-release требуется сверка актуальной редакции, допустимости окна, метода закрытия и пациентского текста. Отсутствие evidence в исходнике означает незавершённый входной контракт, а не автоматическое выполнение.\n\n")
    plan_paths = ["clinical/rules/kr_normal_pregnancy_2023.yaml", "clinical/rules/femfedora_risk_assessments.yaml"]
    all_items = []
    for relative in plan_paths:
        payload = yaml.safe_load((ROOT / relative).read_text())
        items = payload["items"]
        all_items.extend(items)
        chunks.append("\n### C. Пакет `" + relative + "`\n\n")
        chunks.append("| ID | Назначение | Исходное окно | Условие применимости | Evidence | Источник |\n|---|---|---|---|---|---|\n")
        for item in items:
            chunks.append("| " + " | ".join(cell(v) for v in [item["id"], item.get("what") or item.get("title") or item.get("label"), item.get("when"), item.get("who"), item.get("evidence"), item.get("source")]) + " |\n")
    assert len(all_items) == 89 and len({item["id"] for item in all_items}) == 89
    chunks.append("\n### C. Все 12 ограничений исходного пакета\n\nЭто исходные draft-ограничения. Они подлежат тому же контролю версии, популяции и утверждения, что и назначения.\n\n")
    constraints = yaml.safe_load((ROOT / plan_paths[0]).read_text())["constraints"]
    for rule in constraints:
        chunks.append("```json\n" + json.dumps(rule, ensure_ascii=False, indent=2) + "\n```\n\n")
    chunks.append("\n## Приложение D. Все 16 исходных тревожных правил\n\nУсловия приведены без изменения смысла из текущего проектного пакета. Каждый порог следует проверить по своему первоисточнику перед активацией. Пакет не становится активным из-за наличия этой таблицы. Поле `todo` и source=todo блокируют clinical-release такого правила.\n\n")
    alerts = yaml.safe_load((ROOT / "clinical/rules/red_flags.yaml").read_text())["rules"]
    assert len(alerts) == 16
    for rule in alerts:
        chunks.append("```json\n" + json.dumps(rule, ensure_ascii=False, indent=2) + "\n```\n\n")
    chunks.append("\n## Приложение E. Реестр источников основных функций\n\nЭто реквизиты ранее собранного локального аудита. Дата checked_on отражает тот аудит; её нельзя представлять как новую сверку всех первоисточников 6 декабря. Внешняя повторная проверка текущего прохода перечислена отдельно в разделе 26.\n\n")
    for sid in sorted(used_sources):
        record = source_registry[sid]
        chunks.append(f"\n### E. {sid}\n\n")
        chunks.append("```json\n" + json.dumps(record, ensure_ascii=False, indent=2) + "\n```\n")
    chunks.append("\n## Приложение F. Манифест полноты и контрольные суммы\n\n")
    watched = ["docs/Pregnancy_Reasoning_Engine_RU.md", "docs/core_reasoning_audit_2026_12_06.md", "src/clinical_rules/forms/selection.json", "src/clinical_rules/forms/index.json", "clinical/rules/kr_normal_pregnancy_2023.yaml", "clinical/rules/femfedora_risk_assessments.yaml", "clinical/rules/red_flags.yaml", "core/pregnancy_core/ingest.py", "core/pregnancy_core/ga.py", "core/pregnancy_core/conditions.py", "core/pregnancy_core/state.py", "core/pregnancy_core/risk.py", "core/pregnancy_core/core.py", "core/tests/test_independent_audit.py"]
    manifest = {"logic_version": "1.0", "form_count": 53, "profile_counts": dict(Counter(r["profile"] for r in selection["forms"])), "primary_form_contracts": 20, "plan_items": 89, "legacy_safety_rules": 16, "legacy_constraints": 12, "all_clinical_rules_approved": False, "full_new_runtime_implemented": False, "source_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in watched}}
    chunks.append("```json\n" + json.dumps(manifest, ensure_ascii=False, indent=2) + "\n```\n")
    chunks.append("\n## 26. Источники и протокол выполненной проверки\n\n")
    chunks.append("**Предоставленные материалы.** «Reasoning.pdf», 7 страниц; «femfedora-ядро-простыми-словами (1).pdf», 12 страниц. Использованы текущий код core, клиническая библиотека, оба набора YAML, предыдущий reasoning-аудит и относящиеся к логике файлы EMO Core. Архитектурный документ не подтверждает, что нарисованный в нём компонент уже реализован.\n\n")
    chunks.append("**Внешние источники.**\n\n")
    chunks.append("- S-RU-288: [Минздрав, «Нормальная беременность», профиль 288_2](https://cr.minzdrav.gov.ru/view-cr/288_2). Проверено наличие индексируемой редакции 2023 с указанием пересмотра не позднее 2025. Через доступный текстовый интерфейс не подтверждено, что это единственная актуальная редакция на дату внедрения. Вводить её в production как автоматически свежую нельзя.\n")
    chunks.append("- S-WHO-HB: [WHO, Guideline on haemoglobin cutoffs, 5 March 2024](https://www.who.int/publications/i/item/9789240088542), таблицы 2–3 и контекст интерпретации. Повторно подтверждены различия порога по триместрам; причина анемии этим не устанавливается.\n")
    chunks.append("- S-NICE-AN: [NICE NG201, antenatal care, 1.2.12–1.2.18](https://www.nice.org.uk/guidance/ng201/chapter/Recommendations). Сверены примеры точных окон и контекст переоценки ВТЭО. Эти сроки не подставляются вместо российского профиля.\n")
    chunks.append("- S-NICE-BP: [NICE NG133, hypertension in pregnancy](https://www.nice.org.uk/guidance/ng133/chapter/recommendations). Сверено наличие самостоятельного маршрута тяжёлых гипертензивных проявлений и связанных симптомов; лечение не переносилось в автоматические советы.\n")
    chunks.append("- S-NICE-MH: [NICE CG192, 1.5.4–1.5.8 и 1.6](https://www.nice.org.uk/guidance/cg192/chapter/Recommendations). Основание для разграничения шкалы и полной оценки.\n")
    chunks.append("- S-CDC: [CDC HEAR HER, maternal warning signs](https://www.cdc.gov/hearher/maternal-warning-signs/index.html). Контроль полноты тем, с сохранением потребности в конкретном локальном клиническом протоколе.\n\n")
    chunks.append("**Программная проверка повторного аудита.** На зафиксированном рабочем срезе после исправлений: 842 passed, 1 deselected. В этом проходе добавлены 25 независимых регрессий поверх 817 успешных тестов предыдущего прохода. Проверка выполнялась на SQLite и TestClient с доступными системными Pydantic/FastAPI; это не подтверждает целевую production-сборку с точными pinned-версиями. Исключён прежний тест с bind локального TCP-порта из-за запрета среды. PostgreSQL, реальные Jev/LLM, HealthBench-114 и клиническое исследование этим проходом не выполнялись.\n\n")
    chunks.append("Самостоятельная спецификация содержит все определения и реестры, необходимые для постановки реализации. Готовность работающего нового ядра к clinical-release устанавливается только по критериям раздела 22; наличие этого файла её не заменяет.\n")
    TARGET.write_text("".join(chunks), encoding="utf-8")
    print(json.dumps({"file": str(TARGET), "bytes": TARGET.stat().st_size, "forms": 53, "primary_contracts": 20, "plan_items": 89, "safety_rules": 16}, ensure_ascii=False))


if __name__ == "__main__":
    append_registries()
