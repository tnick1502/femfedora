"""Validate the v1.1 timeline contract and preview exact occurrences without clinical activation."""

from __future__ import annotations

import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "knowledge/timeline.yaml"
KINDS = {"first_visit", "ga_window", "trimester", "each_visit", "repeat_interval", "ongoing",
         "on_indication", "by_order", "individual_repeat", "target_day"}
COMPARISONS = {"eq", "gte", "gt", "lte", "lt", "in"}


TRIMESTER_RANGES = {1: [0, 97], 2: [98, 195], 3: [196, 293]}


def available_at(fact: dict) -> datetime:
    """Earliest instant a journal entry may influence a calculation. Sampling still sets GA."""
    at = fact["observed_at"]
    if fact.get("received_at"):
        at = max(at, fact["received_at"])
    if fact["concept"] == "timeline.result" and (fact.get("value") or {}).get("reported_at"):
        at = max(at, datetime.fromisoformat(fact["value"]["reported_at"]))
    return at


def ogtt_method_valid(row: dict, *, require_complete: bool = True) -> bool:
    """Validate actual measured points. A partial set may inform risk but cannot close the screen."""
    metadata, value = row.get("metadata") or {}, row.get("value")
    points = metadata.get("measurement_timepoints")
    if (row.get("unit") != "mmol/L" or not isinstance(value, dict) or set(value) - {"g0", "g60", "g120"}
            or not finite_number(metadata.get("load_g")) or metadata["load_g"] != 75
            or metadata.get("specimen_type") != "venous_plasma" or metadata.get("preparation_valid") is not True
            or not isinstance(points, list) or not all(type(p) is int for p in points)
            or points != sorted(set(points)) or not set(points) <= {0, 60, 120}):
        return False
    observed = [p for p in (0, 60, 120) if value.get(f"g{p}") is not None]
    return (bool(observed) and (not require_complete or observed == [0, 60, 120])
            and all(p in points and finite_number(value[f"g{p}"]) and 0 < value[f"g{p}"] <= 60 for p in observed))


def trimester_at(day: int | None) -> int | None:
    if day is None:
        return None
    return next((tri for tri, (start, end) in TRIMESTER_RANGES.items() if start <= day <= end), None)


def gestational_day(value: str) -> int:
    """Convert a complete gestational literal to days.

    :param value: weeks+days with a day remainder from zero to six
    :return: nonnegative integer day
    """
    match = re.fullmatch(r"(\d{1,2})\+([0-6])", value)
    if not match:
        raise ValueError(f"Invalid gestational literal: {value}")
    return int(match[1]) * 7 + int(match[2])


def validate_timeline_spec(spec: dict) -> None:
    """Validate references, dates, closed conditions and deployment boundaries.

    :param spec: parsed timeline YAML
    :return: None; invalid specifications raise ValueError
    """
    def require(ok: bool, message: str) -> None:
        """Require a contract invariant.

        :param ok: condition
        :param message: safe validation error
        :return: None
        """
        if not ok:
            raise ValueError(message)

    require(spec.get("schema_version") == "pregnancy-timeline/1.1", "Unsupported schema_version")
    require(spec.get("clinical_activation_approved") is False, "This development specification has no clinical activation manifest")
    require(spec["time"]["supported_days"] == [0, 293], "Invalid supported gestational days")
    require(spec["time"]["trimester_ranges"] == TRIMESTER_RANGES, "Invalid trimester coverage")
    ids = [row["id"] for row in spec["items"]]
    require(len(ids) == len(set(ids)), "Duplicate item id")
    require(len(ids) == 89, "The v1.1 calendar has 89 positions")
    catalog = spec["fact_catalog"]

    def condition(node: dict) -> None:
        """Check one complete condition tree.

        :param node: closed condition language node
        :return: None
        """
        require(isinstance(node, dict), "Condition must be an object")
        if "const" in node:
            require(set(node) == {"const"} and type(node["const"]) is bool, "Invalid const")
        elif "all" in node or "any" in node:
            op = "all" if "all" in node else "any"
            require(set(node) == {op} and isinstance(node[op], list) and bool(node[op]), "Invalid logical node")
            for child in node[op]:
                condition(child)
        elif "not" in node:
            require(set(node) == {"not"}, "Invalid not")
            condition(node["not"])
        else:
            ops = COMPARISONS.intersection(node)
            require(len(ops) == 1 and set(node) == {"fact", *ops}, "Unknown or ambiguous comparison")
            require(node["fact"] in catalog, "Unregistered condition input")

    for item in spec["items"]:
        require(item["schedule"]["kind"] in KINDS, f"Unknown schedule kind: {item['id']}")
        require(item["category"] in {"routine", "indicated", "optional", "local_order", "clinician_review"}, "Unknown category")
        condition(item["applies_if"])
        for ref in item["source_refs"]:
            require(ref["source"] in spec["sources"] and bool(ref["section"]), "Unresolved clinical source")
        require(bool(item["evidence"]["codes"]), "Missing completion evidence")
        require(set(item["evidence"]["codes"]) <= set(catalog), "Unregistered evidence code")
        require(item["evidence"]["require"] == "all", "Composite completion must explicitly require all components")
        timing = item["schedule"]
        if timing["kind"] == "ga_window":
            a, b = gestational_day(timing["start"]), gestational_day(timing["end"])
            require((a, b) == (timing["start_day"], timing["end_day"]) and a <= b, "Inconsistent exact window")
            require(timing["early_tolerance_days"] == timing["late_tolerance_days"] == 0, "Unverified tolerance")
        kind = timing["kind"]
        for key in ("start_day", "end_day", "target_day", "booking_latest_day", "absolute_min_day"):
            if key in timing:
                require(type(timing[key]) is int and 0 <= timing[key] <= 293, f"Invalid {key}: {item['id']}")
        if "start_day" in timing and "end_day" in timing:
            require(timing["start_day"] <= timing["end_day"], f"Reversed schedule: {item['id']}")
        if "clinician_late_order_days" in timing:
            late_start, late_end = timing["clinician_late_order_days"]
            require(item["id"] == "kr288.ogtt" and type(late_start) is int and type(late_end) is int
                    and timing["end_day"] < late_start <= late_end < 224, "Invalid specialist OGTT window")
        if kind == "first_visit":
            offset = timing["operational_due_after_days"]
            require(type(offset) is int and offset >= 0 and timing["due_offset_is_clinical_window"] is False,
                    "Invalid booking deadline")
        if kind == "trimester":
            require(spec["time"]["trimester_ranges"].get(timing["trimester"]) == [timing["start_day"], timing["end_day"]],
                    "Trimester schedule disagrees with trimester bounds")
        if kind == "target_day":
            require(timing["target_day"] == gestational_day(timing["label"]), "Inconsistent target day")
        if kind == "repeat_interval":
            require(type(timing["interval_days"]) is int and timing["interval_days"] > 0, "Invalid cadence")
        if kind == "individual_repeat":
            first, last = timing["start_between_days"]
            require(type(first) is int and type(last) is int and 0 <= first <= last <= timing["end_day"],
                    "Invalid bounds for individual cadence")
            require(bool(timing["permitted_interval_days"]) and
                    all(type(day) is int and day > 0 for day in timing["permitted_interval_days"]),
                    "Invalid individual cadence")
        if "start_range_days" in timing:
            first, last = timing["start_range_days"]
            require(type(first) is int and type(last) is int and timing["start_day"] == first <= last <= 293,
                    "Invalid selectable start range")
        if item["category"] == "local_order":
            require(timing["kind"] == "by_order", "A local image-only item cannot become routine")
    reuse = spec["completion_contract"]["composite_reuse_group"]
    require(reuse == {"t1_combined": ["ru.t1_combined.completed", "kr288.us_t1", "kr288.screen_t1_bio"]}
            and set(reuse["t1_combined"]) <= set(ids), "Invalid completion reuse group")
    photos = spec["photo_reconciliation"]
    require(len(photos) == 58 and len({row["id"] for row in photos}) == 58, "Photograph coverage must be exactly 58 rows")
    for tri, count in [(1, 29), (2, 9), (3, 20)]:
        require({row["row"] for row in photos if row["trimester"] == tri} == set(range(1, count + 1)), "Missing photograph row")
    require(all(set(row["item_ids"]) <= set(ids) for row in photos), "Broken photograph mapping")
    require(len(spec["legacy_module_migration"]) == 13, "Legacy module decisions missing")
    require(all(row["auto_activate"] is False for row in spec["legacy_module_migration"]), "Unreviewed legacy module activated")


def load_timeline_spec(path: str | Path = DEFAULT_PATH) -> dict:
    """Load a validated specification while rejecting duplicate YAML keys.

    :param path: local YAML file
    :return: validated independent specification
    """
    class UniqueLoader(yaml.SafeLoader):
        """Reject ambiguous YAML mappings."""

    def mapping(loader: yaml.SafeLoader, node: Any, deep: bool = False) -> dict:
        """Construct a mapping with unique keys.

        :param loader: YAML loader
        :param node: YAML mapping node
        :param deep: recursive construction flag
        :return: mapping with unique keys
        """
        result = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if key in result:
                raise ValueError("Duplicate YAML key")
            result[key] = loader.construct_object(value_node, deep=deep)
        return result

    UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    spec = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=UniqueLoader)
    validate_timeline_spec(spec)
    return spec


def evaluate_applicability(node: dict, values: dict[str, Any]) -> bool | None:
    """Evaluate three-valued applicability without executing expressions.

    :param node: validated condition
    :param values: flat confirmed facts; a missing key or unknown value means unknown
    :return: True, False or None
    """
    if "const" in node:
        return node["const"]
    if "all" in node:
        outcomes = [evaluate_applicability(child, values) for child in node["all"]]
        return False if False in outcomes else None if None in outcomes else True
    if "any" in node:
        outcomes = [evaluate_applicability(child, values) for child in node["any"]]
        return True if True in outcomes else None if None in outcomes else False
    if "not" in node:
        value = evaluate_applicability(node["not"], values)
        return None if value is None else not value
    value = values.get(node["fact"])
    if value is None or value == "unknown":
        return None
    op = next(iter(COMPARISONS.intersection(node)))
    expected = node[op]
    if op == "eq":
        if isinstance(value, bool) or isinstance(expected, bool):
            return value == expected if type(value) is type(expected) else None
        return value == expected
    if isinstance(value, bool) or isinstance(expected, bool):
        return None
    try:
        return {"gte": lambda: value >= expected, "gt": lambda: value > expected,
                "lte": lambda: value <= expected, "lt": lambda: value < expected,
                "in": lambda: value in expected}[op]()
    except (TypeError, KeyError):
        return None


def preview_windows(item: dict, *, episode_id: str, booking_day: int | None = None,
                    visit_days: list[tuple[str, int]] | None = None,
                    clinician_plan: dict | None = None) -> list[dict]:
    """Expand deterministic occurrences for testing; never creates clinical appointments.

    :param item: validated specification item
    :param episode_id: synthetic or authorised episode identifier
    :param booking_day: gestational day of the first visit
    :param visit_days: explicit visit IDs and gestational days
    :param clinician_plan: signed plan values must be checked by the production caller
    :return: exact preview occurrences or an empty list when required scheduling data is absent
    """
    timing, plan = item["schedule"], clinician_plan or {}
    days = ([booking_day] if booking_day is not None else []) + [day for _, day in visit_days or []]
    days += [plan[key] for key in ("start_day", "end_day", "interval_days") if key in plan]
    if any(type(day) is not int or not 0 <= day <= 293 for day in days):
        raise ValueError("Scheduling inputs must be integer days within the supported range")
    if "start_day" in plan and "end_day" in plan and plan["start_day"] > plan["end_day"]:
        raise ValueError("Reversed clinician schedule")
    kind = timing["kind"]
    spans: list[tuple[str, int, int]] = []
    if kind in ("ga_window", "trimester", "ongoing"):
        spans = [("window", timing["start_day"], timing.get("end_day", 293))]
    elif kind == "target_day":
        spans = [("target", timing["target_day"], timing["target_day"])]
    elif kind == "first_visit" and booking_day is not None:
        limit = timing.get("booking_latest_day", 293)
        if booking_day <= limit:
            spans = [("booking", booking_day, min(booking_day + timing["operational_due_after_days"], limit))]
    elif kind == "each_visit":
        start = timing["start_day"]
        if "start_range_days" in timing:
            if "start_day" not in plan:
                return []
            start = plan["start_day"]
            if not timing["start_range_days"][0] <= start <= timing["start_range_days"][1]:
                raise ValueError("Clinician start outside source range")
        spans = [(visit_id, day, day) for visit_id, day in visit_days or [] if start <= day <= plan.get("end_day", 293)]
    elif kind == "repeat_interval":
        interval = timing["interval_days"]
        spans = [(str(day), day, min(day + interval - 1, timing["end_day"]))
                 for day in range(timing["start_day"], timing["end_day"] + 1, interval)]
    elif kind == "individual_repeat":
        if not {"start_day", "end_day", "interval_days"} <= plan.keys():
            return []
        start, end, interval = plan["start_day"], plan["end_day"], plan["interval_days"]
        if (not timing["start_between_days"][0] <= start <= timing["start_between_days"][1]
                or end > timing["end_day"] or end < start or interval not in timing["permitted_interval_days"]):
            raise ValueError("Clinician plan outside source interval")
        spans = [(str(day), day, min(day + interval - 1, end)) for day in range(start, end + 1, interval)]
    elif kind in ("by_order", "on_indication") and {"start_day", "end_day"} <= plan.keys():
        if not plan.get("order_id") or plan["start_day"] > plan["end_day"]:
            raise ValueError("A valid explicit clinical order is required")
        spans = [(plan["order_id"], plan["start_day"], plan["end_day"])]
    return [{"occurrence_id": f"{episode_id}:{item['id']}:{key}", "start_day": start, "end_day": end,
             "preview": True, "clinical_activation_approved": False} for key, start, end in spans]


def evidence_satisfies(item: dict, results: list[dict], *, episode_id: str, subject_id: str,
                       start_day: int, end_day: int, as_of: datetime) -> bool:
    """Check complete evidence for one candidate occurrence; allocation belongs to the caller.

    :param item: item completion contract
    :param results: candidate completed results
    :param episode_id: required pregnancy episode
    :param subject_id: required patient
    :param start_day: first acceptable gestational day
    :param end_day: last acceptable gestational day
    :param as_of: aware assessment timestamp
    :return: whether every required component is present with required metadata
    """
    if as_of.tzinfo is None:
        raise ValueError("as_of must be timezone aware")
    valid = [row for row in results if evidence_matches(item, row, episode_id=episode_id, subject_id=subject_id,
                                                        start_day=start_day, end_day=end_day, as_of=as_of)]
    required = set(item["evidence"]["codes"])
    if item["id"] in {"kr288.biochem", "local.biochemistry.t3"}:
        samples = {row.get("specimen_id") for row in valid if row.get("specimen_id")}
        return any(required <= {row["code"] for row in valid if row.get("specimen_id") == specimen}
                   for specimen in samples)
    return required <= {row["code"] for row in valid}


def result_is_confirmed(row: dict) -> bool:
    """A confirmed record is evidence only when the underlying action actually took place."""
    value = row.get("value")
    if isinstance(value, str):
        value = value.strip().casefold()
    if (row.get("confirmation") != "confirmed" or row.get("quality") != "valid"
            or row.get("performed") is not True or not row.get("result_id") or row.get("status") != "active"
            or value in (None, "", "unknown", "pending", "not_performed", "cancelled", "declined", "not_done", {}, [])):
        return False
    code = row.get("code")
    if not isinstance(code, str):
        return False
    return not (code.startswith(("proc.", "completion.", "assessment.", "counseling."))
                and value in (False, "false", "0"))


def evidence_matches(item: dict, row: dict, *, episode_id: str, subject_id: str,
                     start_day: int, end_day: int, as_of: datetime) -> bool:
    """Check one component before allocation to a specific occurrence."""
    evidence = item["evidence"]
    if (row.get("code") not in evidence["codes"]
            or row.get("episode_id") != episode_id or row.get("subject_id") != subject_id
            or not result_is_confirmed(row)):
        return False
    try:
        at = datetime.fromisoformat(row["observed_at"])
        if row.get("reported_at") and not at <= datetime.fromisoformat(row["reported_at"]) <= as_of:
            return False
    except (KeyError, TypeError, ValueError):
        return False
    day = row.get("ga_days_at_observation")
    if at.utcoffset() is None or at > as_of or type(day) is not int or not start_day <= day <= end_day:
        return False
    code = row["code"]
    if code in ("lab.papp_a_mom", "lab.free_bhcg_mom") and (
            not finite_number(row["value"]) or row["value"] <= 0 or row.get("unit") not in (None, "MoM", "1")):
        return False
    metadata = row.get("metadata") or {}
    if code == "lab.gbs" and row["value"] not in ("positive", "negative"):
        return False
    if code == "lab.nipt.report" and (row["value"] == "no_call" or metadata.get("outcome") == "no_call"):
        return False
    boolean_metadata = {"validated_complete_cbc_report", "vaginal_and_rectal_sampling",
                        "method_culture_or_validated_pcr", "anti_rh_sample_before_prophylaxis",
                        "preparation_valid"}
    for name in evidence.get("required_metadata", []):
        if not metadata.get(name) or (name in boolean_metadata and metadata[name] is not True):
            return False
    canonical_unit = evidence.get("unit_requirements", {}).get(row["code"])
    if canonical_unit and (row.get("unit") != canonical_unit or not finite_number(row["value"]) or row["value"] < 0):
        return False
    if code == "lab.glucose_fasting_venous" and row["value"] == 0:
        return False
    if item["id"] == "kr288.ogtt":
        # Standalone v1.1 previews use canonical mmol/L by default. Journal ingestion requires explicit units.
        return ogtt_method_valid({"unit": "mmol/L", **row})
    return True


def finite_number(value: Any) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def derive_rhd_control(values: dict) -> bool | None:
    """Resolve RhD follow-up from already confirmed facts without treating absence as negative.

    :param values: confirmed maternal/partner/fetal RhD values and a validated fetal-test flag
    :return: need for the RhD-negative follow-up pathway, or None for unresolved/conflicting data
    """
    maternal = values.get("lab.rh_d")
    if maternal == "positive":
        return False
    if maternal != "negative":
        return None
    partner = values.get("partner.rh_d")
    fetal = values.get("lab.fetal_rhd") if values.get("quality.fetal_rhd_valid") is True else None
    if partner == "negative" and fetal == "positive":
        return None
    if partner == "negative" or fetal == "negative":
        return False
    return True
