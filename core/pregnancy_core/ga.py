"""Gestational age and dating. Pure functions, no I/O."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

_GA = re.compile(r"^(\d{1,2})w(?:(\d)d)?$")
TERM_DAYS = 280


def parse_ga(text: str | int) -> int:
    """'24w3d' -> 171 days. Integers are returned unchanged (already days)."""
    if isinstance(text, bool):
        raise ValueError("GA must be an integer number of days, not bool")
    if isinstance(text, int):
        if text < 0:
            raise ValueError("GA must not be negative")
        return text
    m = _GA.match(str(text).strip())
    if not m or int(m.group(2) or 0) > 6:
        raise ValueError(f"bad GA literal: {text!r}, expected like '24w3d'")
    return int(m.group(1)) * 7 + int(m.group(2) or 0)


def fmt_ga(days: int | None) -> str | None:
    return None if days is None else f"{days} дн." if days < 0 else f"{days // 7}+{days % 7}"


def local_date(ts: datetime, tz: str) -> date:
    return ts.astimezone(ZoneInfo(tz)).date()


def ga_on(edd: date, day: date) -> int:
    return TERM_DAYS - (edd - day).days


def _edd_from(method: str, v: dict) -> tuple[date, date]:
    """Return (edd, anchor_date) for one dating observation value."""
    if method == "lmp":
        anchor = date.fromisoformat(v["date"])
        cycle = v.get("cycle_days", 28)
        if type(cycle) is not int or not 24 <= cycle <= 38:
            raise ValueError("Cycle length requires clinical dating outside the routine range")
        return anchor + timedelta(days=TERM_DAYS + cycle - 28), anchor
    if method == "us":
        anchor = date.fromisoformat(v["exam_date"])
        if isinstance(v["ga_days"], bool) or int(v["ga_days"]) != v["ga_days"]:
            raise ValueError("Ultrasound dating requires complete gestational days")
        return anchor + timedelta(days=TERM_DAYS - int(v["ga_days"])), anchor
    if method == "ivf":
        anchor = date.fromisoformat(v["transfer_date"])
        return anchor + timedelta(days=266 - v["embryo_age_days"]), anchor
    if method == "established":
        anchor = date.fromisoformat(v["established_on"])
        return date.fromisoformat(v["edd"]), anchor
    raise ValueError(f"unknown dating method {method}")


def resolve_dating(dating_obs: list[dict], policy: dict) -> dict:
    """Resolve the dating anchor, keeping late biometry out of routine redating."""
    by_method = {}
    ultrasound = []
    unresolved = []
    for obs in sorted(dating_obs, key=lambda o: (o["observed_at"], o["id"])):
        method = obs["concept"].split(".", 1)[1]
        if (method in ("lmp", "ivf") and by_method.get(method, {}).get("source") == "doctor"
                and obs.get("source") != "doctor"):
            continue
        if method == "us":
            ultrasound.append(obs)
        elif method == "ivf" and type(obs["value"].get("embryo_age_days")) is not int:
            # Historical imports may omit age. An older valid transfer must not
            # silently stand in for the newer, incomplete transfer.
            by_method.pop("ivf", None)
            unresolved.append(method)
        else:
            by_method[method] = obs
            if method == "ivf":
                unresolved = [m for m in unresolved if m != method]
    ultrasound.sort(key=lambda o: (o["value"]["exam_date"], o["id"]))
    early = [o for o in ultrasound if o["value"]["ga_days"] <= 97]
    verified_early = [o for o in early if o.get("source") in {"doctor", "lab"}
                      and o["value"].get("dating_method") != "other"]
    if early:
        by_method["us"] = (verified_early or early)[0]
    elif ultrasound and "lmp" not in by_method:
        by_method["us"] = ultrasound[0]
    if not by_method or (unresolved and "established" not in by_method):
        return {"status": "MISSING", "method": None, "edd": None, "confidence": None,
                "conflicts": [], "obs_id": None, "unresolved": unresolved}
    candidates = {}
    for method, obs in by_method.items():
        try:
            candidates[method] = _edd_from(method, obs["value"])
        except (OverflowError, ValueError):
            unresolved.append(method)
    if not candidates or ("ivf" in unresolved and "established" not in candidates):
        return {"status": "MISSING", "method": None, "edd": None, "confidence": None,
                "conflicts": [], "obs_id": None, "unresolved": unresolved}
    precedence = ["established", *(m for m in policy["precedence"] if m != "established")]
    method = next(m for m in precedence if m in candidates)
    edd, anchor = candidates[method]
    reviewed = (method == "established" or method == "ivf" and by_method["ivf"].get("source") == "doctor"
                or method == "us" and by_method["us"] in verified_early)
    conflicts = []
    for other, (other_edd, _) in candidates.items():
        diff = abs((other_edd - edd).days)
        if other != method and diff > policy["max_discrepancy_days"]:
            conflicts.append({"method": other, "edd": other_edd.isoformat(), "diff_days": diff,
                              "obs_id": by_method[other]["id"]})
    # Do not silently choose between two materially different early dating studies.
    if method == "us":
        for obs in (verified_early or early)[1:]:
            other_edd, _ = _edd_from("us", obs["value"])
            diff = abs((other_edd - edd).days)
            if diff > policy["max_discrepancy_days"]:
                conflicts.append({"method": "us", "edd": other_edd.isoformat(), "diff_days": diff, "obs_id": obs["id"]})
    decision_review = bool(conflicts and (not reviewed or any(c["method"] == method for c in conflicts)))
    return {"status": "OK", "method": method, "edd": edd.isoformat(), "anchor": anchor.isoformat(),
            "confidence": "high" if reviewed and not decision_review else "low",
            "conflicts": conflicts, "obs_id": by_method[method]["id"],
            "unresolved": ["dating_review"] if decision_review else []}
