"""Модуль рисков: один контракт для калькуляторов (из src/clinical_rules), калькуляторов в коде и ML-моделей.

КОГДА считать — решает таймлайн (risks в timeline.yaml); любой компонент можно запустить по запросу (Core.evaluate).
Компонент объявляет inputs — имена концептов, derived.* или ga.*. По ним ядро:
  * блокирует расчёт при противоречивых данных (MANUAL_REVIEW);
  * при нехватке данных находит проверку из checks.yaml, которая их собирает, и кладёт её в «что сделать»;
  * на старте убеждается, что каждый вход кто-то собирает.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .timeline_spec import trimester_at
from . import clinical
from .conditions import MISSING, OPS, evaluate, leaves, usable
from .ga import fmt_ga, parse_ga

MODES = ("RULE_ONLY", "SHADOW", "ASSIST")  # SHADOW: считается и хранится, но нигде не показывается
CONDITION_KEYS = set(OPS) | {"all", "any", "not", "known", "symptom", "ga"}


@dataclass
class Component:
    id: str
    version: str
    title: str
    kind: str                    # calculator | ml
    mode: str = "RULE_ONLY"
    inputs: list[str] = field(default_factory=list)
    urgent_text: str | None = None

    def compute(self, v: dict, ctx) -> dict:
        raise NotImplementedError


def result(status, category=None, value=None, missing=(), reasons=(), **extra) -> dict:
    return {"status": status, "category": category, "value": value, "missing": list(missing),
            "reasons": list(reasons), **extra}


# ---------------------------------------------------------------- калькуляторы из clinical_rules

def source_names(src) -> list[str]:
    """Какие концепты нужны источнику поля (для противоречий, провайдеров и «что сделать»)."""
    if isinstance(src, str):
        return [src]
    if "value" in src:
        return []
    if "ga_at" in src:
        return [src["ga_at"]]
    names = [leaf["fact"] for leaf in leaves(src, "fact")]
    names += [f"symptom.{leaf['symptom']}" for leaf in leaves(src, "symptom")]
    return names + (["ga.days"] if leaves(src, "ga") else [])


def resolve(src, ctx):
    """Значение источника или None (неизвестно)."""
    if isinstance(src, str):
        v = ctx.value(src)
        return v if usable(v) else None
    if "value" in src:
        return src["value"]
    if "ga_at" in src:
        facts = ctx.facts(src["ga_at"])
        day = facts[-1]["ga_days"] if facts else None
        return trimester_at(day) if src.get("as") == "trimester" else day
    if "metadata" in src:
        facts = ctx.facts(src["fact"])
        return facts[-1].get("metadata", {}).get(src["metadata"]) if facts else None
    if CONDITION_KEYS & set(src):
        return evaluate(src, ctx).value          # True / False / None
    v = ctx.value(src["fact"])
    if isinstance(v, dict) and "field" in src:
        v = v.get(src["field"], MISSING)
    return v if usable(v) else None


class FormCalculator(Component):
    """Калькулятор = форма + функция из src/clinical_rules. Ядро только собирает ответы формы из состояния."""

    def __init__(self, item: dict, concepts: dict, *, screening_schedule: dict | None = None):
        self.item, self.form_id = item, item["form"]
        self.screening_schedule = screening_schedule
        self.form = clinical.get_form(self.form_id)
        self.answers = item.get("answers", {})
        self.form_concept = f"form.{self.form_id}" if f"form.{self.form_id}" in concepts else None
        names = [n for src in self.answers.values() for n in source_names(src)]
        unmapped = [f["id"] for f in self.form["fields"] if f["id"] not in self.answers]
        if unmapped and self.form_concept:
            names.append(self.form_concept)
        super().__init__(id=item["id"], version=str(item["version"]), title=item["title"], kind="calculator",
                         mode=item.get("mode", "RULE_ONLY"), inputs=list(dict.fromkeys(names)),
                         urgent_text=item.get("urgent_text"))

    def build_answers(self, ctx) -> tuple[dict, list[str], list[str]]:
        """-> (ответы формы, чего не хватает обязательного, что неизвестно)."""
        filled = ctx.value(self.form_concept) if self.form_concept else MISSING
        filled = filled if isinstance(filled, dict) else {}
        answers, required, unknown = {}, [], []
        for f in self.form["fields"]:
            fid, cond = f["id"], f.get("visible_when")
            if cond and answers.get(cond["answer"], MISSING) != cond["equals"]:
                continue                                          # поле не относится к варианту формы
            if fid in self.answers:
                src = self.answers[fid]
                value, origin = resolve(src, ctx), source_names(src) or [fid]
                if value is not None and f.get("submission_format") == "quantity":
                    value = {"value": value, "unit": f["unit"]["code"]}   # ядро хранит в той же единице (проверено на старте)
            else:
                value, origin = filled.get(fid), [self.form_concept or f"form.{self.form_id}"]
            if value is None:
                (unknown if f["answer"]["nullable"] else required).extend(origin)
            answers[fid] = value
        return answers, sorted(set(required)), sorted(set(unknown))

    def compute(self, v, ctx):
        answers, required, unknown = self.build_answers(ctx)
        hb_floor_only = (self.id == "calc.anaemia_who" and answers["altitude_adjusted"] is not True
                         and answers["haemoglobin_g_l"] is not None and answers["trimester"] is not None)
        if required and not hb_floor_only:
            return result("INSUFFICIENT_DATA", missing=required)
        try:
            out = clinical.calculate(self.form_id, answers | {"altitude_adjusted": True} if hb_floor_only else answers)
        except clinical.input_error() as e:                       # противоречивые или недопустимые данные
            return result("MANUAL_REVIEW", reasons=[str(e)])
        if hb_floor_only:
            floor = out.category if out.category in ("mild", "moderate", "severe") else None
            return result("INSUFFICIENT_DATA", missing=["lab.hb"], category_floor=floor,
                          reasons=["Поправка на высоту может только уменьшить измеренный гемоглобин."],
                          details={"source_ids": list(out.source_ids)})
        if isinstance(out, (int, float)):
            return result("OK", "VALUE", round(out, 2))
        status = {"insufficient_data": "INSUFFICIENT_DATA", "not_applicable": "NOT_APPLICABLE"}.get(out.category, "OK")
        details = {"rule_id": out.rule_id, "source_ids": list(out.source_ids),
                   "library_category": out.category, "library_missing": list(out.missing)}
        reasons = out.reasons
        if self.screening_schedule and ctx.facts("lab.ogtt"):
            evidence = ctx.facts("lab.ogtt")[-1].get("metadata", {})
            start = self.screening_schedule["start_day"]
            end = self.screening_schedule["end_day"]
            age = answers["gestational_age_days"]
            reasons = tuple(r for r in reasons if not r.startswith("Вне обычного скринингового окна"))
            if evidence.get("late_order_id"):
                details["schedule_basis"] = "ru_gdm_2024_late_order"
                reasons += ("Результат по отдельному позднему назначению КР-841.",)
            elif status == "OK" and not start <= age <= end:
                details["schedule_basis"] = "outside_routine_window"
                reasons += (f"Проба вне планового окна {fmt_ga(start)}–{fmt_ga(end)}. Нужна оценка врача.",)
                if out.category == "thresholds_not_met":
                    status = "MANUAL_REVIEW"
        return result(status, out.category if status == "OK" else None, out.value,
                      missing=unknown if status == "INSUFFICIENT_DATA" else [], reasons=reasons,
                      urgent=bool(out.urgent), details=details)


# ---------------------------------------------------------------- калькулятор в коде (пример)

IOM_TOTAL_GAIN = [(18.5, "underweight", (12.5, 18.0)), (25.0, "normal", (11.5, 16.0)),
                  (30.0, "overweight", (7.0, 11.5)), (float("inf"), "obese", (5.0, 9.0))]


class WeightGain(Component):
    def __init__(self):
        super().__init__(id="calc.weight_gain", version="1", title="Прибавка веса", kind="calculator",
                         inputs=["derived.bmi_pre", "pregnancy.weight_pre_kg", "pregnancy.plurality", "weight"])

    def compute(self, v, ctx):
        if missing := [n for n in self.inputs if not usable(v[n])]:
            return result("INSUFFICIENT_DATA", missing=missing)
        if v["pregnancy.plurality"] != 1:
            return result("NOT_APPLICABLE", reasons=["ориентиры только для одноплодной беременности"])
        bmi = v["derived.bmi_pre"]
        _, group, (lo, hi) = next(x for x in IOM_TOTAL_GAIN if bmi < x[0])
        return result("OK", "INFO", round(v["weight"] - v["pregnancy.weight_pre_kg"], 1),
                      reasons=[f"ИМТ до беременности {bmi} ({group}); ориентир на всю беременность {lo}–{hi} кг"])


# ---------------------------------------------------------------- ML-адаптер

PRETERM_INPUTS = {
    "age_at_due_date_years": "derived.age_at_edd", "prepregnancy_bmi": "derived.bmi_pre",
    "previous_live_births": "anamnesis.previous_live_births", "previous_terminations": "anamnesis.previous_terminations",
    "previous_preterm_birth": "anamnesis.prev_preterm_birth", "chronic_hypertension": "anamnesis.chronic_hypertension",
    "preexisting_diabetes": "anamnesis.pregestational_diabetes", "previous_cesarean": "anamnesis.previous_cesarean",
    "prepregnancy_cigarettes_per_day": "pregnancy.cigarettes_per_day_pre",
}


class PretermWoman(Component):
    """Адаптер к src.inference.preterm_woman.predict_woman (CDC). Только SHADOW."""

    CONTRACT = "preterm-woman-input-v2"

    def __init__(self, predict_fn: Callable | None = None):
        super().__init__(id="ml.preterm_woman", version=self.CONTRACT, title="Преждевременные роды (ML)", kind="ml",
                         mode="SHADOW", inputs=[*PRETERM_INPUTS.values(), "pregnancy.plurality", "derived.dating_confidence"])
        self._predict = predict_fn

    def compute(self, v, ctx):
        if ctx.ga_days is None or not parse_ga("20w0d") <= ctx.ga_days <= parse_ga("36w6d"):
            return result("NOT_APPLICABLE", reasons=["модель обучена на сроке 20+0–36+6"])
        if missing := [n for n in self.inputs if not usable(v[n])]:
            return result("INSUFFICIENT_DATA", missing=missing)
        if self._predict is None:
            try:
                clinical.lib()                                   # кладёт корень репозитория в sys.path
                from src.inference.preterm_woman import predict_woman
            except ImportError as e:
                return result("MODEL_UNAVAILABLE", reasons=[str(e)])
            self._predict = predict_woman
        snap = {k: v[n] for k, n in PRETERM_INPUTS.items()}
        snap.update(gestational_week=ctx.ga_days // 7, gestational_day=ctx.ga_days % 7, pregnancy_ongoing=True,
                    singleton_confirmed=v["pregnancy.plurality"] == 1,
                    dating_confirmed=v["derived.dating_confidence"] == "high")
        out = self._predict(snap)
        if out.get("input_contract_version") != self.CONTRACT:   # модель переобучили с другим входом — не молчим
            return result("MODEL_ERROR", reasons=[f"контракт модели {out.get('input_contract_version')!r} != {self.CONTRACT!r}"])
        if out["status"] != "OK":
            return result(out["status"], reasons=out["reasons"])
        p = out["probabilities"]
        return result("OK", "MODEL", round(p["before_37_weeks"], 4),
                      details={"before_32": p["before_32_weeks"], "before_34": p["before_34_weeks"],
                               "next_4_weeks": p["preterm_within_next_4_weeks"], "model_version": out.get("model_version")})


# ---------------------------------------------------------------- запуск и проверка реестра

def evaluate_all(components: list[Component], ctx, conflicts: list[dict], active: dict[str, str]) -> list[dict]:
    """active: component_id -> к какому периоду прикреплён ("20–36") или "по запросу". Остальные не считаются."""
    blocked = {n: c["text"] for c in conflicts for n in c["names"]}
    out = []
    for comp in components:
        if comp.id not in active:
            continue
        base = {"component_id": comp.id, "version": comp.version, "title": comp.title, "kind": comp.kind,
                "mode": comp.mode, "attached": active[comp.id]}
        if bad := sorted({blocked[n] for n in comp.inputs if n in blocked}):
            r = result("MANUAL_REVIEW", reasons=bad)              # противоречивые входы — не считаем
        else:
            try:
                r = comp.compute({n: ctx.value(n) for n in comp.inputs}, ctx)
            except Exception as e:  # сломанный компонент роняет только свою карточку
                r = result("COMPONENT_ERROR", reasons=["component_failed", type(e).__name__])
        out.append({**base, **r})
    return out


def validate_components(components: list[Component], kb) -> list[str]:
    """На старте: всё из таймлайна есть в реестре; у каждого входа есть проверка, которая его собирает."""
    ids = [c.id for c in components]
    errors = [f"повторяющийся id компонента {i}" for i in set(ids) if ids.count(i) > 1]
    errors += [f"компонент {c.id}: режим {c.mode}" for c in components if c.mode not in MODES]
    errors += [f"таймлайн {p['id']}: нет компонента {r}" for p in kb.timeline["periods"] for r in p["risks"] if r not in ids]
    errors += [f"калькулятор {c} из calculators.yaml не создан" for c in kb.calculators if c not in ids]
    errors += [f"{i['id']}: {{risk: {leaf['risk']}}} — нет такого компонента" for i in kb.items.values()
               for k in ("applies_if", "trigger", "when") for leaf in leaves(i.get(k), "risk") if leaf["risk"] not in ids]
    shadow = {c.id for c in components if c.mode == "SHADOW"}
    errors += [f"{i['id']}: теневой компонент {leaf['risk']} не может влиять на клиническое правило"
               for i in kb.items.values() for k in ("applies_if", "trigger", "when")
               for leaf in leaves(i.get(k), "risk") if leaf["risk"] in shadow]
    for c in components:
        for name in c.inputs:
            if not kb.known(name):
                errors.append(f"компонент {c.id}: неизвестный вход {name}")
                continue
            orphans = [x for x in kb.collected_by(name) if not x[1]]
            errors += [f"компонент {c.id}: вход {name} -> {concept} не собирает ни одна проверка в checks.yaml"
                       for concept, _ in orphans]
    return errors
