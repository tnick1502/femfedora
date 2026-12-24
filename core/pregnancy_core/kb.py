"""База знаний: YAML/Markdown из git -> проверенный объект KB с kb_version (хеш содержимого).

Грузится один раз при старте. Любая битая ссылка — сервер не стартует, а не молчит в рантайме.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .conditions import OPS, leaves
from .ga import parse_ga

# Производные и «движковые» значения: что из них считается и какие концепты для этого нужно собрать.
DATING = ["dating.lmp", "dating.us", "dating.ivf", "dating.established"]
DERIVED_DEPS = {
    "derived.age_at_assessment": ["person.birth_date"], "derived.bmi_at_booking": ["person.height_cm", "weight"],
    "derived.age_at_edd": ["person.birth_date", *DATING], "derived.bmi_pre": ["person.height_cm", "pregnancy.weight_pre_kg"],
    "derived.dating_confidence": DATING, "ga.days": DATING, "ga.week": DATING, "ga.trimester": DATING,
}
DERIVED = tuple(DERIVED_DEPS)
STATUSES = {"draft", "reviewed", "retired"}
FRESH = re.compile(r"^(window|once|\d+d)$")

DRAFT_BUILTINS = {"calc.weight_gain", "ml.preterm_woman"}


class KBError(ValueError):
    pass


@dataclass
class KB:
    version: str
    policy: dict
    sources: dict
    concepts: dict
    timeline: dict          # {weeks, trimesters, periods: [{id, weeks, expect, risks, know, typical}]}
    checks: dict            # id -> проверка наличия
    symptoms: dict
    alerts: list
    consistency: list
    calculators: dict       # id -> калькулятор из clinical_rules
    weeks: dict             # id -> текст недели
    items: dict = field(default_factory=dict)
    allow_draft: bool = False
    providers: dict = field(default_factory=dict)   # концепт -> проверки (checks.yaml), которые его собирают

    def known(self, name: str) -> bool:
        return name in self.concepts or name in DERIVED

    def collected_by(self, name: str) -> list[tuple[str, list[str]]]:
        """Вход компонента -> [(концепт, проверки, которые его собирают)]. Симптомы приходят из дневника."""
        concepts = DERIVED_DEPS.get(name, [name])
        if name in DERIVED_DEPS and set(concepts) & set(DATING):
            concepts = [c for c in concepts if c not in DATING] + ["dating.lmp"]   # любая датировка подходит
        return [(c, self.providers.get(c, [])) for c in concepts if not c.startswith("symptom.")]


def _yaml(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _md(path: Path) -> dict:
    _, front, body = path.read_text(encoding="utf-8").split("---", 2)
    return {**yaml.safe_load(front), "patient_text": body.strip()}


def load_kb(root, *, allow_draft: bool = False) -> KB:
    root = Path(root)

    def keep(items):
        for i in items:
            if i.get("status") not in STATUSES or "version" not in i:
                raise KBError(f"{i.get('id')}: нужны status (draft/reviewed/retired) и version")
        return [i for i in items if i["status"] == "reviewed" or (allow_draft and i["status"] == "draft")]

    timeline = _yaml(root / "timeline.yaml")
    if timeline.get("schema_version") == "pregnancy-timeline/1.1":
        from .timeline_spec import load_timeline_spec
        try:
            timeline = load_timeline_spec(root / "timeline.yaml")
        except ValueError as error:
            raise KBError(f"полная спецификация таймлайна: {error}") from error
    for p in timeline["periods"]:
        p.setdefault("id", f"w{p['weeks'][0]}-{p['weeks'][1]}")
        for k in ("expect", "risks", "know"):
            p.setdefault(k, [])
        p.setdefault("typical", {})
    raw_items = {key: _yaml(root / f"{key}.yaml").get(field, []) for key, field in (
        ("checks", "checks"), ("symptoms", "symptoms"), ("alerts", "alerts"),
        ("consistency", "rules"), ("calculators", "calculators"))}
    raw_items["weeks"] = [_md(p) for p in sorted((root / "weeks").glob("*.md"))]
    admitted = {key: keep(rows) for key, rows in raw_items.items()}
    if not allow_draft:
        admitted["alerts"].extend(row for row in raw_items["alerts"]
                                  if row["status"] == "draft" and row.get("baseline") is True)
    keys = {"expect": ("checks", "id"), "typical": ("symptoms", "code"),
            "know": ("weeks", "id"), "risks": ("calculators", "id")}
    for field_name, (catalog, id_field) in keys.items():
        excluded = {i[id_field] for i in raw_items[catalog]} - {i[id_field] for i in admitted[catalog]}
        if field_name == "risks" and not allow_draft:
            excluded |= DRAFT_BUILTINS
        for period in timeline["periods"]:
            value = period[field_name]
            period[field_name] = ({k: v for k, v in value.items() if k not in excluded} if isinstance(value, dict)
                                  else [k for k in value if k not in excluded])
    excluded_alerts = {i["id"] for i in raw_items["alerts"]} - {i["id"] for i in admitted["alerts"]}
    for symptom in admitted["symptoms"]:
        if "related_alerts" in symptom:
            symptom["related_alerts"] = [ref for ref in symptom["related_alerts"] if ref not in excluded_alerts]
    body = {
        "policy": _yaml(root / "kb.yaml")["policy"],
        "sources": _yaml(root / "sources.yaml")["sources"],
        "concepts": _yaml(root / "concepts.yaml")["concepts"],
        "timeline": timeline,
        **admitted,

    }
    version = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:12]
    kb = KB(version=version, allow_draft=allow_draft, **{**body, "checks": {c["id"]: c for c in body["checks"]},
                                "symptoms": {s["code"]: s for s in body["symptoms"]},
                                "calculators": {c["id"]: c for c in body["calculators"]},
                                "weeks": {w["id"]: w for w in body["weeks"]}})
    for c in kb.checks.values():
        for concept in c["facts"]:
            kb.providers.setdefault(concept, []).append(c["id"])
    all_items = [*kb.checks.values(), *kb.symptoms.values(), *kb.alerts, *kb.consistency, *kb.calculators.values(),
                 *kb.weeks.values()]
    kb.items = {i["id"]: i for i in all_items}
    errors = [] if len(kb.items) == len(all_items) else ["повторяющиеся id элементов"]
    errors += _check_items(kb) + _check_timeline(kb) + _check_forms(kb, allow_draft)
    if errors:
        raise KBError("база знаний с ошибками:\n  " + "\n  ".join(errors))
    return kb


def _check_timeline(kb: KB) -> list[str]:
    t, errors = kb.timeline, []
    lo, hi = t["weeks"]
    tri = sorted(t["trimesters"].values())
    if tri[0][0] != lo or tri[-1][1] != hi or any(a[1] + 1 != b[0] for a, b in zip(tri, tri[1:])):
        errors.append("триместры должны без пропусков покрывать недели таймлайна")
    ids = [p["id"] for p in t["periods"]]
    errors += [f"период {i}: id повторяется, задайте свой id" for i in set(ids) if ids.count(i) > 1]
    for p in t["periods"]:
        a, b = p["weeks"]
        if not lo <= a <= b <= hi:
            errors.append(f"период {p['id']}: недели {p['weeks']} вне {t['weeks']}")
        errors += [f"период {p['id']}: нет проверки {c} в checks.yaml (или она не прошла фильтр draft)"
                   for c in p["expect"] if c not in kb.checks]
        errors += [f"период {p['id']}: нет текста {k}" for k in p["know"] if k not in kb.weeks]
        errors += [f"период {p['id']}: нет симптома {s}" for s in p["typical"] if s not in kb.symptoms]
    return errors


def _check_forms(kb: KB, allow_draft: bool) -> list[str]:
    """Калькуляторы и анкеты сверяются с формами src/clinical_rules: поля, единицы, статус формы."""
    from . import clinical
    errors = []
    form_ids = {s["form"] for s in kb.concepts.values() if s.get("type") == "form"} | {c["form"] for c in kb.calculators.values()}
    forms = {}
    for fid in sorted(form_ids):
        try:
            forms[fid] = clinical.get_form(fid)
        except Exception as e:  # noqa: BLE001 — нет формы, нет библиотеки, битый YAML
            errors.append(f"форма {fid}: {type(e).__name__}: {e}")
    for name, spec in kb.concepts.items():
        if spec.get("type") == "form" and name != f"form.{spec.get('form')}":
            errors.append(f"концепт {name}: анкета должна называться form.{spec.get('form')}")
    for cid, c in kb.calculators.items():
        form = forms.get(c["form"])
        if form is None:
            continue
        if form.get("clinical_status") != "clinical":
            errors.append(f"{cid}: форма {c['form']} со статусом {form.get('clinical_status')!r} — в ядро только clinical")
        if not allow_draft and not form.get("software_clinical_approval"):
            errors.append(f"{cid}: форма {c['form']} без software_clinical_approval — в prod нельзя")
        fields = {f["id"]: f for f in form["fields"]}
        for fid, src in c.get("answers", {}).items():
            if fid not in fields:
                errors.append(f"{cid}: в форме {c['form']} нет поля {fid}")
                continue
            unit = (fields[fid].get("unit") or {}).get("code")
            concept = src if isinstance(src, str) else src.get("fact") if isinstance(src, dict) else None
            ours = kb.concepts.get(concept, {}).get("unit") if concept else None
            if ours and unit and ours != unit:
                errors.append(f"{cid}: {fid} ждёт {unit}, а {concept} хранится в {ours}")
            for leaf in leaves(src, "fact") if isinstance(src, dict) else []:
                if not kb.known(leaf["fact"]):
                    errors.append(f"{cid}: неизвестный концепт {leaf['fact']}")
            if isinstance(src, str) and not kb.known(src):
                errors.append(f"{cid}: неизвестный источник {src}")
            if isinstance(src, dict) and "ga_at" in src and src["ga_at"] not in kb.concepts:
                errors.append(f"{cid}: неизвестный концепт {src['ga_at']}")
        unmapped = [f for f in form["fields"] if f["id"] not in c.get("answers", {})]
        if unmapped and f"form.{c['form']}" not in kb.concepts:
            required = [f["id"] for f in unmapped if not f["answer"]["nullable"] and not f.get("visible_when")]
            if required:
                errors.append(f"{cid}: поля {required} без источника, а анкеты form.{c['form']} в concepts.yaml нет")
    return errors


def _check_items(kb: KB) -> list[str]:
    errors = []
    for item in kb.items.values():
        iid = item["id"]
        conds = [item.get(k) for k in ("applies_if", "trigger", "when")] + [f["when"] for f in item.get("factors", [])]
        for c in conds:
            for leaf in leaves(c, "fact"):
                name, fld = leaf["fact"], leaf.get("field")
                if not kb.known(name):
                    errors.append(f"{iid}: неизвестный концепт {name}")
                elif fld and fld not in kb.concepts.get(name, {}).get("fields", {}):
                    errors.append(f"{iid}: у {name} нет поля {fld}")
            for leaf in leaves(c, "symptom"):
                name = f"symptom.{leaf['symptom']}"
                if name not in kb.concepts:
                    errors.append(f"{iid}: неизвестный симптом {leaf['symptom']}")
                elif "field" in leaf and leaf["field"] not in kb.concepts[name].get("fields", {}):
                    errors.append(f"{iid}: у {name} нет поля {leaf['field']}")
                if "ga_at_report" in leaf:
                    bounds = leaf["ga_at_report"]
                    try:
                        if (not isinstance(bounds, dict) or not bounds or not set(bounds) <= OPS.keys() - {"in"}
                                or type(leaf.get("include_undated", False)) is not bool):
                            raise ValueError
                        for value in bounds.values():
                            parse_ga(value)
                    except ValueError:
                        errors.append(f"{iid}: неверное условие срока ga_at_report")
        errors += [f"{iid}: неизвестный концепт {n}" for n in item.get("names", []) + item.get("facts", [])
                   if not kb.known(n)]
        if iid in kb.checks and not FRESH.match(str(item.get("fresh", "window"))):
            errors.append(f"{iid}: fresh должен быть window, once или Nd")
        errors += [f"{iid}: неизвестный источник {r['source']}" for r in item.get("source_refs", [])
                   if r["source"] not in kb.sources]
        errors += [f"{iid}: флаг {a} не найден" for a in item.get("related_alerts", []) if a not in kb.items]
    for name, spec in kb.concepts.items():
        if "convert" in spec and "unit" not in spec:
            errors.append(f"концепт {name}: convert без каноничной unit")
    return errors
