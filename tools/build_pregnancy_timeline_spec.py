"""Build the complete, source-tagged pregnancy schedule and photograph reconciliation."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "core/knowledge/timeline.yaml"


def ga(text: str) -> int:
    """Convert a complete gestational literal to days without rounding.

    :param text: weeks+days, with day remainder from zero to six
    :return: nonnegative number of days
    """
    match = re.fullmatch(r"(\d{1,2})\+([0-6])", text)
    if not match:
        raise ValueError(f"Invalid gestational age: {text}")
    return int(match[1]) * 7 + int(match[2])


def fact(code: str, value: object = True) -> dict:
    """Create a typed comparison in the common condition language.

    :param code: registered concept identifier
    :param value: exact comparison value
    :return: comparison node
    """
    return {"fact": code, "eq": value}


def window(start: str, end: str, *, strict: bool = True) -> dict:
    """Create an inclusive window with explicit clinical late-result semantics.

    :param start: first permissible day
    :param end: last permissible day
    :param strict: whether missed timing requires a different clinical pathway
    :return: exact day schedule
    """
    return {"kind": "ga_window", "start": start, "end": end, "start_day": ga(start),
            "end_day": ga(end), "bounds": "inclusive", "early_tolerance_days": 0,
            "late_tolerance_days": 0, "late_policy": "missed_window_review" if strict else "overdue_review"}


def schedule(old: dict) -> dict:
    """Translate the former schedule into one closed, explicit scheduling vocabulary.

    :param old: original when expression
    :return: normalised schedule
    """
    if "window" in old:
        a, b = old["window"]
        if b == "delivery":
            return {"kind": "ongoing", "start_day": ga(a), "stop_event": "delivery.completed"}
        return window(a, b)
    if "at" in old:
        return {"kind": "first_visit", "anchor_event": "antenatal.booking.completed",
                "operational_due_after_days": 14, "due_offset_is_clinical_window": False,
                "late_policy": "overdue_review", "late_booking": "perform_applicable_baseline_without_recreating_t1_screen"}
    if "trimester" in old:
        tri = old["trimester"]
        a, b = {1: (0, 97), 2: (98, 195), 3: (196, 293)}[tri]
        return {"kind": "trimester", "trimester": tri, "start_day": a, "end_day": b,
                "stop_event": "delivery.completed", "late_policy": "overdue_review"}
    if "each_visit" in old:
        return {"kind": "each_visit", "anchor_event": "antenatal.visit.completed",
                "start_day": ga(old["each_visit"]["from"]), "stop_event": "delivery.completed",
                "occurrence_key": "visit_id", "late_policy": "review_visit_gap"}
    if "every" in old:
        return {"kind": "repeat_interval", "start_day": ga(old["from"]), "end_day": 293,
                "interval_days": int(old["every"].removesuffix("d")), "stop_event": "delivery.completed",
                "occurrence_key": "anchor_day_and_episode", "late_policy": "overdue_review"}
    if "ongoing" in old:
        end = old["ongoing"]["to"]
        return {"kind": "ongoing", "start_day": 0, "end_day": ga(end) if end != "delivery" else 293,
                "stop_event": "delivery.completed"}
    return {"kind": "on_indication", "anchor_event": "indication.confirmed",
            "deadline_from": "clinician_order", "late_policy": "overdue_review"}


def source_pages(text: str, needle: str) -> list[int]:
    """Find physical text-extraction pages supporting a source anchor.

    :param text: form-feed separated primary document
    :param needle: exact search phrase in the archived primary text
    :return: physical page numbers, counted from one
    """
    return [i for i, page in enumerate(text.split("\f"), 1) if needle.casefold() in page.casefold()][:4]


def build() -> None:
    """Build the full source specification without enabling clinical deployment.

    :return: None
    """
    old = yaml.safe_load((ROOT / "clinical/rules/kr_normal_pregnancy_2023.yaml").read_text())
    existing_timeline = yaml.safe_load(OUTPUT.read_text())
    legacy_projection = {key: existing_timeline[key] for key in ("weeks", "trimesters", "periods")}
    primary = (ROOT / "research/sources/clinical_rules/russian_guidelines/ru_normal_pregnancy.txt").read_text()
    registry = json.loads((ROOT / "src/clinical_rules/evidence/sources.json").read_text())
    sources = {}
    for key, existing in [("ru_normal_2023", "ru_normal_pregnancy_2023"), ("ru_icn_2024", "ru_icn_2024")]:
        record = registry[existing]
        path = ROOT / record["local_path"]
        sources[key] = {"title": record["title"], "year": 2023 if key == "ru_normal_2023" else 2024,
                        "publisher": "Российское общество акушеров-гинекологов",
                        "official_registry_url": "https://cr.minzdrav.gov.ru/view-cr/288_2" if key == "ru_normal_2023" else "https://cr.minzdrav.gov.ru/",
                        "publisher_index_url": "https://roag-portal.ru/recommendations_obstetrics",
                        "publisher_document_url": record["url"], "local_primary_pdf": record["local_path"],
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "verified_on": "2026-12-06", "verification_scope": "publisher_link_and_archived_primary_full_text",
                        "latest_revision_guaranteed": False, "clinical_activation_approved": False}
    sources["ru_rhd_2024"] = {
        "title": "КР РФ: Резус-изоиммунизация. Гемолитическая болезнь плода", "year": 2024,
        "publisher": "Российское общество акушеров-гинекологов",
        "official_registry_url": "https://cr.minzdrav.gov.ru/view-cr/596_3",
        "publisher_document_url": "https://drive.google.com/file/d/1PQhB5yRhNCVoG2wGmRq8B7owVZf7nhhC/view",
        "verified_on": "2026-12-07", "verification_scope": "publisher_index_and_primary_document_sections_2_3_5_2",
        "latest_revision_guaranteed": False, "clinical_activation_approved": False,
    }
    sources["ru_gdm_2024"] = {
        "title": "КР РФ: Гестационный сахарный диабет", "year": 2024,
        "publisher": "Российская ассоциация эндокринологов и РОАГ",
        "official_registry_url": "https://cr.minzdrav.gov.ru/view-cr/841_1",
        "verified_on": "2026-12-07", "verification_scope": "official_registry_diagnostic_section",
        "latest_revision_guaranteed": False, "clinical_activation_approved": False,
    }
    sources["submitted_images"] = {"title": "Два изображения пользователя: обследования по триместрам",
                                    "year": None, "publisher": "not_identified",
                                    "verification_scope": "request_material_cross_checked_against_primary_guidelines",
                                    "latest_revision_guaranteed": False, "clinical_activation_approved": False}
    concepts: dict[str, dict] = {}

    def register(code: str, kind: str = "clinical_record", **extra: object) -> None:
        concepts.setdefault(code, {"type": kind, "default": "unknown", **extra})

    def convert(node: dict | None) -> dict:
        if not node:
            return {"const": True}
        if "all" in node or "any" in node:
            op = "all" if "all" in node else "any"
            return {op: [convert(item) for item in node[op]]}
        if "not" in node:
            return {"not": convert(node["not"])}
        if "manual" in node:
            raise ValueError("Manual clauses must be assigned a named clinician indication")
        code = node.get("fact") or node.get("latest")
        register(code, "typed_fact")
        op = next((name for name in ("is", "gte", "gt", "lte", "lt", "in") if name in node), None)
        if not op:
            raise ValueError(node)
        return {"fact": code, "eq" if op == "is" else op: node[op]}

    items = []
    for raw in old["items"]:
        identifier = raw["id"]
        condition = raw.get("who")
        if condition and "manual" in condition:
            name = "indication." + identifier
            register(name, "tri", writer="clinician", meaning_ru=condition["manual"])
            applicability = fact(name)
        else:
            applicability = convert(condition)
        title = raw["what"]
        audience = "both" if raw.get("patient") else "clinician"
        category = "routine" if not condition else "indicated"
        evidence_codes = list(raw.get("evidence") or ["completion." + identifier])
        item = {"id": identifier, "concept": raw["concept"], "title": title, "kind": raw["kind"],
                "category": category, "audience": audience,
                "phase": "antenatal", "population": "ru_normal_singleton_or_explicit_specialist_plan",
                "schedule": schedule(raw["when"]), "applies_if": applicability,
                "source_refs": [{"source": "ru_normal_2023", "section": raw["source"]["loc"]}],
                "evidence": {"codes": evidence_codes, "require": "all", "confirmed": True,
                             "quality_required": True, "same_episode": True,
                             "positive_or_negative_report_both_count_as_performed": True,
                             "empty_payload_counts_as_completed": False},
                "completion": {"result_is_not_clinical_normality": True,
                               "one_result_per_occurrence": True, "automatic_reuse_across_repeat_occurrences": False},
                "status": "source_checked_pending_clinical_activation",
                "patient_title": raw.get("patient"), "notes": []}
        if raw.get("note"):
            item["notes"].append(raw["note"])
        if identifier == "kr288.history":
            item["evidence"]["codes"] = ["proc.history_taken"]
            item["notes"].append("Наличие proc.visit не подтверждает полноту сбора анамнеза.")
        if identifier == "kr288.vte_assess":
            item["evidence"]["codes"] = ["assessment.vte.completed"]
        if identifier == "kr288.weight_height":
            item["evidence"]["codes"] = ["anthro.weight_kg", "person.height_cm"]
            item["notes"].append("Одной массы тела недостаточно для составного пункта. ИМТ рассчитывается из подтверждённых массы и роста; текущий ИМТ и исходный до беременности хранятся раздельно.")
        if identifier == "kr288.bp_pulse":
            item["evidence"]["codes"] = ["vital.bp_systolic", "vital.bp_diastolic", "vital.pulse_bpm"]
            item["notes"].append("Давление без измерения пульса не подтверждает весь пункт. Приём составного bp требует явного извлечения трёх полей в адаптере.")
        if identifier == "kr288.abo_rh":
            item["evidence"]["codes"] = ["lab.abo_group", "lab.rh_d"]
        if identifier == "kr288.rubella":
            item["evidence"]["codes"] = ["lab.rubella_igg", "lab.rubella_igm"]
        if identifier == "kr288.tsh_tpo":
            item["evidence"]["codes"] = ["lab.tsh", "lab.tpo_antibodies"]
        if identifier == "kr288.biochem":
            item["evidence"]["codes"] = ["lab.total_protein", "lab.urea", "lab.creatinine", "lab.bilirubin_total",
                                             "lab.bilirubin_direct", "lab.alt", "lab.ast", "lab.glucose_fasting_venous"]
            item["notes"].append("Компоненты одного валидированного лабораторного отчёта; Hb или одна глюкоза не закрывают всю панель.")
        if identifier == "kr288.cytology":
            register("indication.cervical_cytology_due", "tri", writer="clinician",
                     meaning_ru="Дата/результат прошлой цитологии, возраст и ВПЧ оценены по отдельному профилю")
            item["category"] = "indicated"
            item["applies_if"] = fact("indication.cervical_cytology_due")
            item["notes"].append("Жидкостная цитология — допустимый метод, но не обязательная единственная технология.")
        if identifier.startswith("kr288.anti_rh") or identifier == "kr288.anti_d":
            register("derived.rh_control_required", "tri", writer="rules",
                     meaning_ru="RhD матери отрицательный; подтверждённый отрицательный RhD плода/партнёра может исключать ветвь; неизвестный партнёр не исключает")
            item["applies_if"] = fact("derived.rh_control_required")
            if identifier != "kr288.anti_rh.1":
                item["applies_if"] = {"all": [item["applies_if"], fact("lab.anti_rh_antibodies", "not_detected")]}
            if identifier == "kr288.anti_rh.3":
                item["schedule"] = {"kind": "target_day", "target_day": 196, "label": "28+0",
                                     "late_policy": "review_before_anti_d", "has_automatic_clinical_expiry": False}
            item["notes"].append("Положительные антитела переводят в специализированный маршрут, а не в обычное повторение по календарю.")
        if identifier == "kr288.ogtt":
            register("derived.ogtt_eligible", "tri", writer="rules",
                     meaning_ru="Нет установленного нарушения углеводного обмена; показания/противопоказания и условия проведения уточнены")
            item["applies_if"] = fact("derived.ogtt_eligible")
            item["evidence"]["required_metadata"] = ["load_g", "specimen_type", "preparation_valid", "measurement_timepoints"]
            item["notes"].append("75 г; венозная плазма; точки 0/60/120 мин. Ветка завершения по диагностическому критерию определяется профилем ГСД, пропуски не заполняются нормой.")
        if identifier == "kr288.us_t1":
            item["evidence"]["codes"] = ["proc.us_screening_t1", "us.uterine_artery_pi"]
        if identifier == "kr288.us_t2":
            item["evidence"]["codes"] = ["proc.us_screening_t2", "us.cervical_length_mm"]
        if identifier == "kr288.gbs":
            item["evidence"]["required_metadata"] = ["vaginal_and_rectal_sampling", "method_culture_or_validated_pcr"]
            item["notes"].append("Один влагалищный образец не подтверждает автоматически предусмотренный источник двух зон забора.")
        if identifier in {"kr288.cbc.1", "kr288.cbc.2", "kr288.cbc.3"}:
            item["evidence"]["required_metadata"] = ["validated_complete_cbc_report"]
            item["notes"].append("Один гемоглобин не подтверждает выполнение полного ОАК.")
        if identifier == "kr288.urine_culture":
            item["notes"].append("Антибиотикочувствительность — при выделении возбудителя и по протоколу; отсутствие роста является результатом, не пропуском.")
        if identifier in {"kr288.doppler.2", "kr288.doppler.3"}:
            item["notes"].append("Допплер по группе высокого акушерского/перинатального риска, а не универсально всем.")
        if identifier == "kr288.fetal_movements":
            register("fact.movement_perception_established", "tri", writer="clinician_or_patient")
            item["applies_if"] = fact("fact.movement_perception_established")
        if identifier == "kr288.flu":
            register("context.influenza_season", "tri", writer="clinic_policy")
            register("indication.influenza_vaccination", "tri", writer="clinician")
            item["applies_if"] = {"all": [fact("context.influenza_season"), fact("indication.influenza_vaccination")]}
            item["category"] = "indicated"
            item["notes"].append("Отдельная врачебная ветвь для I триместра у группы риска; источник не превращается в универсальный запрет до 14 недель.")
        if item["kind"] == "medication":
            item["audience"] = "clinician"
            item["category"] = "clinician_review"
            item["patient_title"] = None
            item["notes"].append("Только проверка врачебного назначения; ядро не назначает препарат, дозу или схему.")
        for code in item["evidence"]["codes"]:
            register(code, "clinical_record")
        items.append(item)

    def add(identifier: str, title: str, kind: str, category: str, timing: dict, condition: dict,
            evidence: list[str], notes: list[str], source: str = "ru_normal_2023", section: str = "2.3") -> None:
        template = deepcopy(items[0])
        template.update(id=identifier, concept=identifier, title=title, patient_title=title,
                        kind=kind, category=category, audience="both", schedule=timing,
                        applies_if=condition, source_refs=[{"source": source, "section": section}], notes=notes)
        template["evidence"]["codes"] = evidence
        for code in evidence:
            register(code)
        items.append(template)

    for tri in (1, 2, 3):
        ferritin_indication = f"indication.iron_deficiency_assessment.t{tri}"
        register(ferritin_indication, "tri", writer="clinician", scope="one_confirmed_order_in_this_trimester")
        add(f"ru.ferritin.t{tri}", "Ферритин при уточнении дефицита железа", "lab", "indicated",
            {"kind": "trimester", "trimester": tri, "start_day": {1: 0, 2: 98, 3: 196}[tri],
             "end_day": {1: 97, 2: 195, 3: 293}[tri], "late_policy": "overdue_review"},
            fact(ferritin_indication), ["lab.ferritin"],
            ["На картинках перечислен всем; КР связывает с подтверждением дефицита железа, без обязательного трёхкратного графика."])
    register("consent.nipt", "tri", writer="patient")
    add("ru.nipt.offer", "Обсуждение дополнительного НИПТ", "assessment", "optional",
        {"kind": "ongoing", "start_day": 70, "end_day": 293, "stop_event": "delivery.completed"},
        {"const": True}, ["counseling.nipt"],
        ["Дополнительный скрининг после 10 недель, не диагноз и не замена УЗИ/инвазивной диагностике.",
         "Информирование не равно согласию; не выполненный опциональный тест не становится просроченным обязательным."])
    add("ru.nipt.test", "НИПТ по информированному выбору", "lab", "optional",
        {"kind": "by_order", "minimum_ga_from": "laboratory_assay_profile", "stop_event": "delivery.completed"},
        fact("consent.nipt"), ["lab.nipt.report"],
        ["Чувствительность, фетальная фракция, область хромосом и неполученный результат зависят от валидированного теста.",
         "Обследование не считается необходимым всем только на основании списка с картинки."])
    register("indication.fetal_rhd_test", "tri", writer="clinician")
    add("ru.fetal_rhd", "Неинвазивное определение RhD плода", "lab", "optional",
        {"kind": "by_order", "minimum_ga_from": "laboratory_assay_profile", "stop_event": "delivery.completed"},
        fact("indication.fetal_rhd_test"), ["lab.fetal_rhd"],
        ["Применимо в RhD-отрицательной ветви; минимальный срок задаётся валидированным методом, не угадывается как срок НИПТ.",
         "Только валидированный подтверждённый отрицательный результат может изменить дальнейшую RhD-ветвь."])
    register("indication.earlier_ptb_or_late_miscarriage", "tri", writer="clinician")
    add("ru.cervical_length.serial", "Серийная УЗ-цервикометрия в группе риска", "us", "indicated",
        {"kind": "individual_repeat", "start_between_days": [105, 112], "end_day": 168,
         "permitted_interval_days": [7, 14], "selected_interval_from": "clinician_plan",
         "selected_start_from": "clinician_plan", "selected_end_from": "clinician_plan",
         "stop_event": "delivery.completed",
         "late_policy": "overdue_review"},
        fact("indication.earlier_ptb_or_late_miscarriage"), ["us.cervical_length_mm"],
        ["С 15–16 до 24 недель, 1 раз в 1–2 недели по выбранному плану; не автоматически всем.",
         "Метод выбора трансвагинальный. Не превращать диапазон 7–14 дней в обязательные еженедельные визиты для всех."],
        source="ru_icn_2024", section="2.4")
    for identifier, title, codes in [
        ("local.biochemistry.t3", "Биохимия III триместра по показаниям", ["lab.total_protein", "lab.urea", "lab.creatinine", "lab.bilirubin_total", "lab.bilirubin_direct", "lab.alt", "lab.ast"]),
        ("local.glucose.t3", "Повторная глюкоза III триместра по показаниям", ["lab.glucose_fasting_venous"]),
        ("local.us28_30", "Дополнительное УЗИ 28–30 недель по назначению", ["proc.us_extra"]),
        ("local.hematologist", "Гематолог по показаниям", ["proc.consult/hematologist"]),
        ("local.gastroenterologist", "Гастроэнтеролог по показаниям", ["proc.consult/gastroenterologist"]),
    ]:
        register("indication." + identifier, "tri", writer="clinician")
        timing = {"kind": "by_order", "deadline_from": "clinician_order", "stop_event": "delivery.completed"}
        add(identifier, title, "us" if "us28" in identifier else "consult" if "ologist" in identifier else "lab",
            "local_order", timing, fact("indication." + identifier), codes,
            ["Пункт из пользовательской схемы не подтверждён как универсальный рутинный график КР-288.",
             "Создаётся только подтверждённым назначением врача; локальные клинические показания и окно приходят в назначении."],
            source="submitted_images", section="реестр расхождений; только назначение врача")
    add("ru.t1_combined.completed", "Завершённый комбинированный скрининг I триместра", "assessment", "routine",
        window("11+0", "13+6"), {"const": True},
        ["proc.us_screening_t1", "lab.papp_a_mom", "lab.free_bhcg_mom", "screen.t1.risk_report"],
        ["Родительское составное требование; общий occurrence/reuse_group=t1_combined разрешает использовать компоненты для его дочерних пунктов без повторного исследования."])
    by_id = {i["id"]: i for i in items}
    assert len(by_id) == len(items)

    # The supplied photographs are request material, not clinical authority.
    photo_rows: list[dict] = []

    def photo(tri: int, number: int, text: str, refs: list[str], decision: str, note: str) -> None:
        photo_rows.append({"id": f"IMG-T{tri}-{number:02d}", "trimester": tri, "row": number,
                           "image_claim": text, "item_ids": refs, "decision": decision, "correction": note})

    first = [
        ("ОАК", ["kr288.cbc.1"], "confirmed", "При первом визите; полный отчёт ОАК."),
        ("ВИЧ-1/2 Ag/Ab", ["kr288.hiv.1"], "confirmed", "Первый визит; повтор в III триместре отдельной occurrence."),
        ("HBsAg", ["kr288.hbsag.1"], "confirmed", "HBsAg не подменять anti-HBs."),
        ("anti-HCV суммарные", ["kr288.hcv.1"], "confirmed", "По методу лаборатории и КР."),
        ("T. pallidum антитела", ["kr288.syphilis.1"], "confirmed", "Подтверждённое выполненное исследование."),
        ("Rubella IgG", ["kr288.rubella"], "confirmed", "Самостоятельный компонент пары IgG/IgM."),
        ("Rubella IgM", ["kr288.rubella"], "confirmed", "IgG не закрывает отсутствующий IgM в выбранном профиле."),
        ("Группа крови", ["kr288.abo_rh"], "confirmed", "AB0 и RhD нужны отдельно."),
        ("Резус-принадлежность", ["kr288.abo_rh"], "confirmed", "Положительный результат считается выполненным, не пропуском."),
        ("Аллоиммунные антитела", ["kr288.anti_rh.1"], "conditional", "КР-288 задаёт RhD-отрицательную ветвь; произвольная широкая панель не становится обязательной всем."),
        ("Белок, креатинин, мочевина, билирубин", ["kr288.biochem"], "confirmed", "Все компоненты панели; единицы по каждому аналиту."),
        ("АЛТ, АСТ, глюкоза, ферритин", ["kr288.biochem", "ru.ferritin.t1"], "partly_corrected", "Ферритин отделён как исследование по показаниям."),
        ("ТТГ и АТ-ТПО", ["kr288.tsh_tpo"], "confirmed", "Один ТТГ не закрывает оба компонента."),
        ("Комбинированный скрининг 11–14 недель", ["ru.t1_combined.completed", "kr288.us_t1", "kr288.screen_t1_bio"], "corrected_window", "Точное окно 11+0–13+6; отчёт рассчитанного риска отдельно от биомаркеров."),
        ("НИПТ", ["ru.nipt.offer", "ru.nipt.test"], "optional", "Дополнительный выбор после информирования; не обязательный тест всем."),
        ("Неинвазивный RhD плода", ["ru.fetal_rhd"], "conditional", "Отдельный тест и своя область применимости; не считать вариантом НИПТ на анеуплоидии."),
        ("ОАМ", ["kr288.ua.1"], "confirmed", "Первый визит."),
        ("Посев мочи и чувствительность", ["kr288.urine_culture"], "partly_corrected", "Чувствительность уместна при выделении возбудителя, отрицательный посев не требует такой таблицы."),
        ("Жидкостная цитология/PAP", ["kr288.cytology"], "conditional", "Зависит от прошлой цитологии, возраста/ВПЧ; жидкостный метод не универсально обязателен."),
        ("Микроскопия отделяемого", ["kr288.smear.1"], "confirmed", "Не подменять автоматически многокомпонентной ПЦР-панелью."),
        ("Терапевт", ["kr288.therapist.1"], "confirmed", "Первый визит и III триместр — разные назначения."),
        ("ЭКГ", ["kr288.ecg.1"], "confirmed", "Первый визит и III триместр."),
        ("Стоматолог", ["kr288.dentist.1"], "confirmed", "Первый визит и III триместр."),
        ("Офтальмолог", ["kr288.ophthalmologist"], "confirmed", "Однократно при первом визите в выбранном профиле."),
        ("Психолог", ["kr288.psychologist.1"], "confirmed", "Медицинский психолог; не дублировать как прохождение EPDS."),
        ("Генетик", ["kr288.geneticist"], "conditional", "По факторам риска/результатам, а не каждой пациентке автоматически."),
        ("Гематолог", ["local.hematologist"], "local_order", "Показания должен указать врач."),
        ("УЗИ беременности", ["kr288.us_early"], "conditional", "Уточнить клиническую цель раннего УЗИ; не дублировать скрининговое УЗИ без основания."),
        ("Гастроэнтеролог", ["local.gastroenterologist"], "local_order", "Показания должен указать врач."),
    ]
    second = [
        ("ОАК к 28-й неделе", ["kr288.cbc.2"], "confirmed", "Один раз во II триместре, 14+0–27+6; не переносить в 28+6."),
        ("Ферритин", ["ru.ferritin.t2"], "conditional", "Для уточнения дефицита железа, а не универсальная повторная панель."),
        ("ПГТТ 24–28 недель", ["kr288.ogtt"], "confirmed", "24+0–28+0 по КР-288; применимость уточняется по профилю ГСД."),
        ("Антитела 18–20 недель", ["kr288.anti_rh.2"], "conditional", "18+0–20+0 в закреплённой версии; RhD-ветвь и прошлые антитела обязательны."),
        ("УЗИ и цервикометрия 19–20 недель", ["kr288.us_t2"], "corrected_window", "КР-288: 18+0–20+6, более узкое окно картинки не становится единственным."),
        ("Серийная цервикометрия 15–16 до 24 недель", ["ru.cervical_length.serial"], "conditional", "Только группа риска, выбранный интервал 7 или 14 дней по КР ИЦН 2024."),
        ("Допплер в группе риска", ["kr288.doppler.2"], "conditional", "18+0–20+6, высокий риск ПЭ/ПР/ЗРП."),
        ("ОАМ", ["kr288.ua.2"], "confirmed", "Один раз во II триместре в базовом профиле; чаще по показаниям."),
        ("Белок мочи с 22 недель", ["kr288.urine_protein"], "confirmed", "На каждом визите после порога профиля; анализ может быть лабораторным или полоской."),
    ]
    third = [
        ("Антитела в 28 недель", ["kr288.anti_rh.3"], "conditional", "Целевая дата 28+0; перед анти-D, положительные антитела — отдельный маршрут."),
        ("ОАК", ["kr288.cbc.3"], "confirmed", "Один раз в III триместре, не каждые две недели."),
        ("ВИЧ", ["kr288.hiv.3"], "confirmed", "Повтор в III триместре."),
        ("HBsAg", ["kr288.hbsag.3"], "confirmed", "Повтор в III триместре."),
        ("anti-HCV", ["kr288.hcv.3"], "confirmed", "Повтор в III триместре."),
        ("T. pallidum", ["kr288.syphilis.3"], "confirmed", "Повтор в III триместре."),
        ("Биохимия", ["local.biochemistry.t3"], "local_order", "В КР-288 общая панель рутинно при первом визите; повтор — по назначению."),
        ("Глюкоза", ["local.glucose.t3"], "local_order", "Повтор по клиническим показаниям и профилю ГСД, не безусловно всем."),
        ("Ферритин", ["ru.ferritin.t3"], "conditional", "Уточнение дефицита железа, отдельное основание."),
        ("ОАМ", ["kr288.ua.3"], "confirmed", "Один раз в III триместре в базовом профиле."),
        ("Белок мочи", ["kr288.urine_protein"], "confirmed", "На каждом визите после 22 недель, а не только один анализ в III триместре."),
        ("Микроскопия отделяемого", ["kr288.smear.3"], "confirmed", "Один раз в III триместре."),
        ("СГБ 35–37 недель", ["kr288.gbs"], "confirmed", "35+0–37+0; влагалищная и ректальная зоны, посев или валидированная ПЦР."),
        ("Терапевт", ["kr288.therapist.3"], "confirmed", "Повтор в III триместре."),
        ("ЭКГ", ["kr288.ecg.3"], "confirmed", "Повтор в III триместре."),
        ("Стоматолог", ["kr288.dentist.3"], "confirmed", "Повтор в III триместре."),
        ("Психолог", ["kr288.psychologist.3"], "confirmed", "Медицинский психолог, а шкала имеет отдельную попытку."),
        ("УЗИ 28–30 и 34–35,6 недель", ["local.us28_30", "kr288.us_t3"], "partly_corrected", "34+0–35+6 подтверждено; 28–30 — только отдельное назначение, не универсальная норма КР."),
        ("Допплер 30–33,6 недель в группе риска", ["kr288.doppler.3"], "conditional", "Точно 30+0–33+6; десятичная 33,6 не используется в вычислении срока."),
        ("КТГ с 32 недель", ["kr288.ctg"], "confirmed", "С 32+0, один раз в две недели в закреплённом профиле; дополнительные исследования по показаниям."),
    ]
    for tri, rows in [(1, first), (2, second), (3, third)]:
        for number, (text, refs, decision, note) in enumerate(rows, 1):
            photo(tri, number, text, refs, decision, note)
    assert len(photo_rows) == 58

    aliases = {"lab.hb": "lab.hemoglobin", "person.rh": "lab.rh_d", "bp.sys": "vital.bp_systolic",
               "bp.dia": "vital.bp_diastolic", "weight": "anthro.weight_kg",
               "us.t2": "proc.us_screening_t2", "lab.ogtt": "lab.ogtt_75g"}
    for alias, canonical in aliases.items():
        register(canonical)
    for item in items:
        for node in walk_conditions(item["applies_if"]):
            if "fact" in node:
                register(node["fact"], "typed_fact")
    spec = {
        "schema_version": "pregnancy-timeline/1.1", "id": "femfedora-pregnancy-timeline-ru",
        "version": "1.1.2", "prepared_on": "2026-12-07", "language": "ru", "jurisdiction": "RU",
        "status": "complete_implementation_specification",
        "clinical_activation_approved": False,
        "default_population": "normal_singleton_pregnancy_with_explicit_risk_branches",
        "implementation": {"current_v05_binding": "compatibility_projection_only",
                           "deployment_mode": "development_until_acceptance_gates_pass",
                           "old_engine_must_not_silently_claim_full_schedule_support": True,
                           "reference_validator": "tools/validate_pregnancy_timeline.py"},
        "sources": sources,
        "time": {"unit": "gestational_day", "format": "weeks+days", "supported_days": [0, 293],
                 "trimester_ranges": {1: [0, 97], 2: [98, 195], 3: [196, 293]},
                 "default_window_bounds": "inclusive", "week_clamping_allowed": False,
                 "global_7_day_tolerance_allowed": False, "delivery_stops_antenatal_occurrences": True,
                 "unknown_ga": "needs_dating_without_disabling_independent_safety"},
        "condition_language": {"operators": ["const", "all", "any", "not", "eq", "gte", "gt", "lte", "lt", "in"],
                               "values": ["true", "false", "unknown"], "unknown_default": "needs_info",
                               "missing_is_false": False, "shadow_dependencies_allowed": False},
        "fact_catalog": concepts, "legacy_aliases": aliases,
        "derived_rules": {
            "derived.bmi_current": {"inputs": ["anthro.weight_kg", "person.height_cm"],
                "algorithm": "confirmed finite positive kg / (confirmed finite positive cm / 100)^2; otherwise unknown; retain both input IDs and measurement time",
                "unit": "kg/m2", "substitutes_pre_pregnancy_bmi": False},
            "derived.rh_control_required": {"inputs": ["lab.rh_d", "partner.rh_d", "lab.fetal_rhd", "quality.fetal_rhd_valid"],
                "algorithm": "maternal RhD unknown -> unknown; maternal RhD positive -> false; confirmed partner RhD negative -> false; validated confirmed fetal RhD negative -> false; otherwise maternal RhD negative -> true",
                "unknown_partner_or_missing_fetal_test_excludes_followup": False},
            "derived.ogtt_eligible": {"inputs": ["dx.carb_metabolism_disorder", "indication.ogtt_contraindication", "lab.glucose_fasting_venous", "lab.ogtt_75g"],
                "algorithm": "clinical diabetes pathway resolves eligibility; established disorder or contraindication -> false; confirmed eligible -> true; unresolved -> unknown",
                "raw_high_glucose_is_automatically_diagnosis": False}},
        "completion_contract": {"required_fields": ["result_id", "subject_id", "episode_id", "code", "observed_at", "ga_days_at_observation", "value", "performed", "confirmation", "quality", "status"],
                                "only_confirmed_valid_results": True,
                                "absence_of_positive_result_is_not_completion": True,
                                "same_specimen_for_biochemical_panel": True,
                                "late_result_cannot_close_a_different_clinical_window": True,
                                "composite_reuse_group": {"t1_combined": ["ru.t1_combined.completed", "kr288.us_t1", "kr288.screen_t1_bio"]}},
        "status_axes": {"applicability": ["applicable", "not_applicable", "needs_info", "manual_review"],
                        "timing": ["unscheduled", "future", "due", "overdue", "missed_window", "closed"],
                        "fulfillment": ["not_done", "partial", "performed", "performed_late", "satisfied", "declined", "deferred"]},
        "order_contract": {"required_fields": ["order_id", "episode_id", "item_id", "issuer_id", "indication", "created_at", "schedule", "expected_method"],
                           "require_clinician_signature": True, "unverified_image_entry_creates_order": False,
                           "cadence_selection": "explicit_values_within_source_range"},
        "items": items, "constraints": old["constraints"],
        "photo_reconciliation": photo_rows,
        "excluded_image_reference_tables": [
            {"id": "IMG-reference-uterine-size", "decision": "not_used_as_normative_threshold", "reason": "Размер матки не заменяет ВДМ/УЗИ и не создаёт самостоятельное клиническое заключение по такой таблице."},
            {"id": "IMG-reference-cervix-ranges", "decision": "not_used_as_normative_threshold", "reason": "Оценка шейки зависит от метода, срока, анамнеза и профильных критериев ИЦН; усреднённые диапазоны не диагноз."},
            {"id": "IMG-reference-progesterone", "decision": "not_used_as_routine_test_or_treatment_threshold", "reason": "Источник и метод не указаны; из картинки не выводятся рутинный анализ прогестерона и его назначение."}],
        "acceptance_gates": ["schema_and_references_valid", "all_58_photo_rows_resolved", "exact_day_boundary_tests_pass", "unknown_and_negative_distinguished", "completion_requires_all_components", "optional_and_local_items_never_auto_overdue", "validated_rhd_branch_tests_pass", "approved_source_revision_selected", "clinical_activation_manifest_signed", "target_database_and_runtime_validated"],
    }
    # Inputs of deterministic derived rules are ordinary registered concepts as well.
    for rule in spec["derived_rules"].values():
        for code in rule["inputs"]:
            register(code, "typed_fact")
    quantities = {"lab.total_protein": "g/L", "lab.urea": "mmol/L", "lab.creatinine": "umol/L",
                  "lab.bilirubin_total": "umol/L", "lab.bilirubin_direct": "umol/L",
                  "lab.alt": "U/L", "lab.ast": "U/L", "lab.glucose_fasting_venous": "mmol/L",
                  "lab.ferritin": "ug/L", "lab.tsh": "mIU/L", "lab.tpo_antibodies": "IU/mL",
                  "us.cervical_length_mm": "mm", "lab.hemoglobin": "g/L"}
    quantities.update({"anthro.weight_kg": "kg", "person.height_cm": "cm",
                       "vital.bp_systolic": "mm[Hg]", "vital.bp_diastolic": "mm[Hg]",
                       "vital.pulse_bpm": "/min", "us.uterine_artery_pi": "1"})
    for code, unit in quantities.items():
        register(code)
        concepts[code].update(type="quantity", canonical_unit=unit, finite_required=True,
                              reference_interval_from="validated_laboratory_or_imaging_method")
    for item in items:
        item["evidence"]["unit_requirements"] = {code: quantities[code] for code in item["evidence"]["codes"] if code in quantities}
    for constraint in spec["constraints"]:
        legacy_source = constraint.pop("source")
        constraint["source_refs"] = [{"source": "ru_normal_2023", "section": legacy_source["loc"]}]
        register(constraint["concept"], "policy_target")
    legacy_modules = yaml.safe_load((ROOT / "clinical/rules/femfedora_risk_assessments.yaml").read_text())["items"]
    spec["legacy_module_migration"] = [
        {"id": row["id"], "legacy_definition": row,
         "migration_status": "separate_protocol_review_required",
         "target_item_id": "ru.cervical_length.serial" if row["id"] == "fr.cervicometry_risk" else None,
         "auto_activate": False,
         "reason": "Риск-расчёты и врачебная тактика требуют собственного утверждённого протокола; старые Fomin-пороги не активируются этим календарём."}
        for row in legacy_modules
    ]
    # Clarify ambiguous natural-language starts without inventing a medical cutoff.
    by_id["kr288.presentation"]["schedule"] = {
        "kind": "each_visit", "anchor_event": "antenatal.visit.completed",
        "start_day": 238, "start_range_days": [238, 252],
        "selected_start_from": "clinician_plan", "stop_event": "delivery.completed",
        "occurrence_key": "visit_id", "late_policy": "review_visit_gap"}
    by_id["kr288.presentation"]["notes"].append("КР содержит диапазон начала после 34–36 недель; конкретизация начала относится к клиническому профилю, не к универсальному порогу 34+0.")
    booking_latest = {"kr288.hcg_t1": 97, "kr288.us_early": 97, "kr288.cbc.1": 97, "kr288.ua.1": 97,
                      "kr288.anti_rh.1": 139, "kr288.rubella": 195, **{f"kr288.{name}.1": 195 for name in
                      ("hiv", "hbsag", "hcv", "syphilis", "smear", "dentist", "therapist", "psychologist")}}
    for identifier, last_day in booking_latest.items():
        by_id[identifier]["schedule"]["booking_latest_day"] = last_day
    by_id["kr288.anti_rh.1"]["schedule"]["late_booking_rhd_profile"] = True
    by_id["kr288.anti_rh.1"]["notes"].append("По КР-596 при позднем первом визите без предыдущего подтверждённого анализа создаётся отдельное исходное вхождение в том же пункте.")
    by_id["kr288.anti_rh.3"]["notes"].append("Поздний образец оценивается по связи с действующим назначением профилактики; исходная целевая дата не сдвигается.")
    by_id["kr288.abo_rh"]["evidence"]["allow_confirmed_preconception_report"] = True
    by_id["kr288.ogtt"]["source_refs"].append({"source": "ru_gdm_2024", "section": "2.3"})
    by_id["kr288.ogtt"]["schedule"]["clinician_late_order_days"] = [197, 223]
    by_id["kr288.ogtt"]["notes"].append("В отдельном маршруте ГСД по показаниям возможен подписанный поздний план строго до 32+0; основное окно КР-288 сохраняется.")
    by_id["kr288.glucose_repeat"]["source_refs"].append({"source": "ru_gdm_2024", "section": "2.3"})
    for identifier in ("kr288.anti_rh.1", "kr288.anti_rh.2", "kr288.anti_rh.3", "ru.fetal_rhd"):
        by_id[identifier]["source_refs"].append({"source": "ru_rhd_2024", "section": "2.3"})
    by_id["kr288.anti_d"]["source_refs"].append({"source": "ru_rhd_2024", "section": "2.3; 5.2"})
    by_id["kr288.anti_d"]["evidence"]["required_metadata"] = ["anti_rh_sample_before_prophylaxis", "clinician_order_id", "anti_rh_result_id"]
    by_id["kr288.anti_d"]["schedule"]["late_policy"] = "review_before_anti_d"
    by_id["ru.nipt.test"]["schedule"]["absolute_min_day"] = 70
    by_id["ru.fetal_rhd"]["applies_if"] = {"all": [fact("indication.fetal_rhd_test"), fact("derived.rh_control_required")]}
    by_id["ru.t1_combined.completed"]["notes"].append("Итоговый отчёт содержит ссылки на фактические результаты компонентов этого скрининга.")
    spec["derived_rules"]["derived.rh_control_required"]["conflict_policy"] = "contradictory_confirmed_partner_or_fetal_results -> unknown_and_manual_review"
    spec.update(legacy_projection)
    spec["compatibility_projection"] = {
        "fields": ["weeks", "trimesters", "periods"], "consumer": "pregnancy_core_v0.5",
        "is_full_v1_1_schedule_execution": False,
        "reason": "Историческое сравнение через legacy=True; маршруты v1 и v2 рассчитывают сроки по items."
    }

    class TimelineDumper(yaml.SafeDumper):
        """Keep short primitive sequences legible and preserve legacy test readability."""

    def sequence(dumper: yaml.SafeDumper, values: list) -> yaml.SequenceNode:
        """Render short scalar sequences inline.

        :param dumper: YAML dumper
        :param values: sequence values
        :return: safe sequence node
        """
        compact = len(values) <= 8 and all(isinstance(value, (str, int, float, bool)) or value is None for value in values)
        return dumper.represent_sequence("tag:yaml.org,2002:seq", values, flow_style=compact)

    TimelineDumper.add_representer(list, sequence)
    OUTPUT.write_text(yaml.dump(spec, Dumper=TimelineDumper, allow_unicode=True, sort_keys=False, width=110), encoding="utf-8")
    print(json.dumps({"file": str(OUTPUT), "items": len(items), "photo_rows": len(photo_rows), "concepts": len(concepts)}, ensure_ascii=False))


def walk_conditions(node: dict) -> list[dict]:
    """Collect condition nodes to register all referenced concepts.

    :param node: one condition tree
    :return: all nodes including the root
    """
    nodes = [node]
    for value in node.values():
        if isinstance(value, dict):
            nodes.extend(walk_conditions(value))
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    nodes.extend(walk_conditions(item))
    return nodes


if __name__ == "__main__":
    build()
