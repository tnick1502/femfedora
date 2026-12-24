"""Typed observation payloads for the v1.1 calendar."""

from __future__ import annotations

from datetime import date
import json
import math
from typing import Annotated, Literal

from pydantic import AwareDatetime, Field, JsonValue, StrictBool, StrictInt, StringConstraints, ValidationError

from .ga import ga_on, local_date
from .model import Model

Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160,
                                             pattern=r"^\S+$")]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
Day = Annotated[StrictInt, Field(ge=0, le=293)]

RHD_CODES = {"lab.rh_d", "partner.rh_d", "lab.fetal_rhd"}


def clinical_history(facts, *, edd: date | None, tz: str):
    """Keep clinician-confirmed positive history and multiples until a clinician revises them.

    Both projections consume the same chronologically ordered journal. A later
    self-report can add a risk factor, but cannot clear a confirmed one.
    """
    protected = set()
    for fact in facts:
        concept, value = fact["concept"], fact["value"]
        # A previous gestation's count cannot establish or protect this episode's plurality.
        if concept == "pregnancy.plurality" and edd and ga_on(edd, local_date(fact["observed_at"], tz)) < 0:
            continue
        if concept.startswith("anamnesis.") or concept == "pregnancy.plurality":
            if fact["source"] == "doctor":
                if value is True or (concept == "pregnancy.plurality" and value > 1):
                    protected.add(concept)
                else:
                    protected.discard(concept)
            elif concept in protected:
                continue
        yield fact


class EpisodePayload(Model):
    subject_id: Identifier
    episode_id: Identifier
    fetus_id: Identifier | None = None


class Result(EpisodePayload):
    result_id: Identifier
    code: Identifier
    value: JsonValue
    performed: StrictBool
    confirmation: Literal["confirmed", "candidate"]
    quality: Literal["valid", "invalid", "unknown"]
    status: Literal["active", "cancelled"] = "active"
    unit: str | None = None
    specimen_id: Identifier | None = None
    reported_at: AwareDatetime | None = None
    visit_id: Identifier | None = None
    order_id: Identifier | None = None
    study_id: Identifier | None = None
    method: Text | None = None
    metadata: dict[str, JsonValue] = {}


class ClinicalFact(EpisodePayload):
    code: Identifier
    value: StrictBool | Identifier
    valid_until: date | None = None


class Visit(EpisodePayload):
    visit_id: Identifier
    booking: StrictBool = False


class OrderSchedule(Model):
    start_day: Day
    end_day: Day
    interval_days: StrictInt | None = None
    assay_min_day: Day | None = None


class Order(EpisodePayload):
    order_id: Identifier
    item_id: Identifier
    issuer_id: Identifier
    indication: Text
    signature_verified: StrictBool
    dating_revision: Identifier
    schedule: OrderSchedule
    expected_method: Text
    status: Literal["active", "cancelled"] = "active"


class Disposition(EpisodePayload):
    item_id: Identifier
    occurrence_id: Text
    action: Literal["declined", "deferred"]
    until: date | None = None


class Delivery(EpisodePayload):
    delivery_id: Identifier
    kind: Literal["delivery", "pregnancy_loss"] = "delivery"


PAYLOADS = {
    "timeline.result": Result,
    "timeline.fact": ClinicalFact,
    "timeline.visit": Visit,
    "timeline.order": Order,
    "timeline.disposition": Disposition,
    "timeline.delivery": Delivery,
}

PATIENT_FACTS = {"consent.nipt", "fact.movement_perception_established"}


def normalize_payload(concept: str, payload, spec: dict, source: str) -> dict:
    try:
        row = PAYLOADS[concept].model_validate(payload)
    except ValidationError as error:
        fields = ", ".join(".".join(map(str, e["loc"])) for e in error.errors())
        raise ValueError(f"{concept}: неверные поля: {fields}") from None
    catalog = spec.get("fact_catalog", {})
    if isinstance(row, Result):
        _validate_result(row, catalog, source)
    if isinstance(row, ClinicalFact):
        _validate_fact(row, catalog, source)
    if isinstance(row, (Order, Disposition)):
        item = next((i for i in spec.get("items", ()) if i["id"] == row.item_id), None)
        if item is None:
            raise ValueError("неизвестный item_id таймлайна")
        if isinstance(row, Order):
            _validate_order(row, item)
    if isinstance(row, Disposition) and (row.action == "deferred") != (row.until is not None):
        raise ValueError("для переноса нужна дата until, для отказа дата не принимается")
    normalized = row.model_dump(mode="json")
    json.dumps(normalized, allow_nan=False)
    return normalized


def _validate_result(row: Result, catalog: dict, source: str) -> None:
    code = catalog.get(row.code)
    if not code or code["type"] not in {"quantity", "clinical_record"}:
        raise ValueError("код результата отсутствует в каталоге таймлайна")
    if source == "lab" and not row.code.startswith("lab."):
        raise ValueError("лабораторный источник записывает результаты lab.*")
    if any(type(row.metadata.get(k, False)) is not bool for k in ("critical", "abnormal")):
        raise ValueError("лабораторные отметки critical и abnormal должны быть логическими значениями")
    if row.code in ("proc.us_t3", "proc.doppler") and type(row.metadata.get("uteroplacental_doppler", False)) is not bool:
        raise ValueError("uteroplacental_doppler должен быть логическим значением")
    if row.code in RHD_CODES and row.value not in (None, "positive", "negative", "unknown"):
        raise ValueError("неизвестное значение RhD")
    if row.code == "lab.anti_rh_antibodies" and row.value not in (None, "detected", "not_detected", "unknown"):
        raise ValueError("неизвестное значение антирезусных антител")
    if code["type"] == "quantity" and row.value is not None and row.value != "unknown":
        if type(row.value) not in (int, float) or not _finite(row.value) or row.unit != code["canonical_unit"]:
            raise ValueError(f"ожидается конечное число в единице {code['canonical_unit']}")
        if row.value < 0 or (row.code == "lab.glucose_fasting_venous" and row.value == 0):
            raise ValueError("недопустимое значение измерения")
    if row.code in ("lab.papp_a_mom", "lab.free_bhcg_mom") and row.value not in (None, "unknown"):
        if (type(row.value) not in (int, float) or not _finite(row.value) or row.value <= 0
                or row.unit not in (None, "MoM", "1")):
            raise ValueError("ожидается положительное численное значение MoM")
    if row.code == "lab.gbs" and row.value not in (None, "positive", "negative", "unknown"):
        raise ValueError("ожидается результат GBS positive/negative/unknown")
    if row.code == "lab.abo_group" and row.value not in (None, "O", "A", "B", "AB", "unknown"):
        raise ValueError("ожидается группа крови O/A/B/AB")
    if row.code == "lab.ogtt_75g" and row.unit != "mmol/L":
        raise ValueError("результат ПГТТ ожидается в mmol/L")


def _finite(value) -> bool:
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _validate_fact(row: ClinicalFact, catalog: dict, source: str) -> None:
    if source == "app" and row.code not in PATIENT_FACTS:
        raise ValueError("факт должен поступить из подтверждённого клинического источника")
    if row.code == "episode.profile":
        if row.value not in ("normal_singleton", "specialist_required", "unknown"):
            raise ValueError("неизвестный профиль эпизода")
    elif row.code == "episode.fetus_id":
        if not isinstance(row.value, str):
            raise ValueError("нужен идентификатор плода")
    elif row.code in RHD_CODES:
        if row.code != "partner.rh_d" or row.value not in ("positive", "negative", "unknown"):
            raise ValueError("результат RhD матери/плода передаётся как timeline.result")
    elif (row.code != "pathway.ogtt_eligible" and catalog.get(row.code, {}).get("type") not in {"tri", "typed_fact"}
          or row.code.startswith("derived.") or row.code == "quality.fetal_rhd_valid"):
        raise ValueError("код факта отсутствует в каталоге принимаемых условий")
    elif type(row.value) is not bool and row.value != "unknown":
        raise ValueError("ожидается true, false или unknown")


def _validate_order(order: Order, item: dict) -> None:
    timing, schedule = item["schedule"], order.schedule
    start, end = schedule.start_day, schedule.end_day
    if not order.signature_verified:
        raise ValueError("нужна проверенная подпись врача")
    if start > end:
        raise ValueError("границы назначения заданы в обратном порядке")
    if timing["kind"] == "individual_repeat":
        lo, hi = timing["start_between_days"]
        if not lo <= start <= hi or end > timing["end_day"] or schedule.interval_days not in timing["permitted_interval_days"]:
            raise ValueError("дни или периодичность назначения вне спецификации")
    elif schedule.interval_days is not None:
        raise ValueError("периодичность допустима только для индивидуального повторения")
    if "start_range_days" in timing:
        lo, hi = timing["start_range_days"]
        if not lo <= start <= hi:
            raise ValueError("день начала вне указанного в спецификации диапазона")
    if "clinician_late_order_days" in timing:
        late_start, late_end = timing["clinician_late_order_days"]
        if not (timing["start_day"] <= start <= end <= timing["end_day"] or late_start <= start <= end <= late_end):
            raise ValueError("назначение ПГТТ должно лежать в стандартном или отдельном позднем окне по показаниям")
    if item["id"] == "kr288.anti_d" and start < timing["start_day"]:
        raise ValueError("плановое назначение относится к антенатальному окну профилактики")
    if start < timing.get("absolute_min_day", 0):
        raise ValueError("назначение начинается раньше минимального срока пакета")
    if timing.get("minimum_ga_from") and (schedule.assay_min_day is None or start < schedule.assay_min_day):
        raise ValueError("нужен минимальный срок валидированного метода; окно начинается не раньше него")
    if item["id"] in {"local.biochemistry.t3", "local.glucose.t3"} and start < 196:
        raise ValueError("назначение относится к III триместру")
