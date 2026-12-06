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
    return None if days is None else f"{days // 7}+{days % 7}"


def local_date(ts: datetime, tz: str) -> date:
    return ts.astimezone(ZoneInfo(tz)).date()


def ga_on(edd: date, day: date) -> int:
    return TERM_DAYS - (edd - day).days


def _edd_from(method: str, v: dict) -> tuple[date, date]:
    """Return (edd, anchor_date) for one dating observation value."""
    if method == "lmp":
        anchor = date.fromisoformat(v["date"])
        return anchor + timedelta(days=TERM_DAYS), anchor
    if method == "us":
        anchor = date.fromisoformat(v["exam_date"])
        return anchor + timedelta(days=TERM_DAYS - int(v["ga_days"])), anchor
    if method == "ivf":
        anchor = date.fromisoformat(v["transfer_date"])
        return anchor + timedelta(days=266 - int(v.get("embryo_age_days", 5))), anchor
    raise ValueError(f"unknown dating method {method}")


def resolve_dating(dating_obs: list[dict], policy: dict) -> dict:
    """Pick the reference dating by policy precedence and report conflicts.

    dating_obs: observations with concept 'dating.<method>'. For ultrasound the
    earliest exam wins; for other methods the latest entry wins (corrections).
    """
    by_method: dict[str, dict] = {}
    for o in sorted(dating_obs, key=lambda o: o["observed_at"]):
        method = o["concept"].split(".", 1)[1]
        if method == "us" and method in by_method:
            continue
        by_method[method] = o
    if not by_method:
        return {"status": "MISSING", "method": None, "edd": None, "confidence": None,
                "conflicts": [], "obs_id": None}
    candidates = {m: _edd_from(m, o["value"]) for m, o in by_method.items()}
    method = next(m for m in policy["precedence"] if m in candidates)
    edd, anchor = candidates[method]
    conflicts = []
    for other, (other_edd, _) in candidates.items():
        diff = abs((other_edd - edd).days)
        if other != method and diff > policy["max_discrepancy_days"]:
            conflicts.append({"method": other, "edd": other_edd.isoformat(), "diff_days": diff,
                              "obs_id": by_method[other]["id"]})
    return {"status": "OK", "method": method, "edd": edd.isoformat(), "anchor": anchor.isoformat(),
            "confidence": "high" if method in ("us", "ivf") else "low",
            "conflicts": conflicts, "obs_id": by_method[method]["id"]}
