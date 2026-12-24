"""Модуль рисков: один контракт для калькуляторов (из src/clinical_rules), калькуляторов в коде и ML-моделей.

КОГДА считать — решает таймлайн (risks в timeline.yaml); любой компонент можно запустить по запросу (Core.evaluate).
Компонент объявляет inputs — имена концептов, derived.* или ga.*. По ним ядро:
  * блокирует расчёт при противоречивых данных (MANUAL_REVIEW);
  * при нехватке данных находит проверку из checks.yaml, которая их собирает, и кладёт её в «что сделать»;
  * на старте убеждается, что каждый вход кто-то собирает.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import json
from typing import Callable

from .timeline_spec import trimester_at
from . import clinical
from .conditions import MISSING, OPS, evaluate, leaves, usable
from .ga import fmt_ga
from .model import RiskCard

MODES = ("RULE_ONLY", "SHADOW", "ASSIST")  # SHADOW для ML доступен только исследовательским вызовам
CONDITION_KEYS = set(OPS) | {"all", "any", "not", "known", "symptom", "ga"}
HISTORY_REVIEW = ("anamnesis.chronic_hypertension", "anamnesis.prev_preeclampsia",
                  "anamnesis.prev_gestational_hypertension", "anamnesis.pregestational_diabetes",
                  "anamnesis.kidney_disease", "anamnesis.autoimmune_disease")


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


def resolve(src, ctx, sample=None):
    """Значение источника или None (неизвестно)."""
    if isinstance(src, str):
        v = ctx.value(src)
        return v if usable(v) else None
    if "value" in src:
        return src["value"]
    if sample is not None and src.get("ga_at", src.get("fact")) == sample["concept"]:
        if "ga_at" in src:
            return sample["ga_days"]
        if "metadata" in src:
            return sample.get("metadata", {}).get(src["metadata"])
        return sample["value"].get(src["field"])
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


def _partial_pe(answers, missing, ctx, blocked=()):
    """NICE NG133 1.1.2–3. Only a positive conclusion is possible without age or booking BMI.

    The audited form requires both numbers. Do not invent either or send incomplete
    data to that form. The full form is the reference for the parity tests.
    """
    high = [c for c in HISTORY_REVIEW if c not in blocked and ctx.value(c) is True]
    moderate = [name for name in ("nulliparity", "family_history_preeclampsia",
                                  "pregnancy_interval_over_10_years", "multiple_pregnancy")
                if answers["factors_" + name] is True]
    age, bmi = answers["age_years"], answers["bmi_at_booking"]
    if age is not None and 40 <= age <= 65:
        moderate.append("age_40_or_more")
    if bmi is not None and 35 <= bmi <= 100:
        moderate.append("bmi_35_or_more")
    if high or len(moderate) >= 2:
        return result("OK", "screening_criteria_met", missing=missing,
                      reasons=[*(f"high:{c}" for c in high), *(f"moderate:{m}" for m in moderate)],
                      details={"rule_id": "nice_ng133_positive_history_only", "source_ids": ["nice_ng133"]})
    return result("INSUFFICIENT_DATA", missing=missing)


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

    def build_answers(self, ctx, sample=None) -> tuple[dict, list[str], list[str]]:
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
                value, origin = resolve(src, ctx, sample), source_names(src) or [fid]
                if isinstance(src, dict) and "ga_at" in src and ctx.facts(src["ga_at"]):
                    origin = ["ga.trimester" if src.get("as") == "trimester" else "ga.days"]
                if value is not None and f.get("submission_format") == "quantity":
                    value = {"value": value, "unit": f["unit"]["code"]}   # ядро хранит в той же единице (проверено на старте)
            else:
                value, origin = filled.get(fid), [self.form_concept or f"form.{self.form_id}"]
            if value is None:
                (unknown if f["answer"]["nullable"] else required).extend(origin)
            answers[fid] = value
        return answers, sorted(set(required)), sorted(set(unknown))

    def _prior_ogtt(self, ctx, latest_category):
        """A new specimen is not a correction. Never downgrade a higher prior finding silently."""
        for sample in reversed(ctx.facts("lab.ogtt")[:-1]):
            answers, required, _ = self.build_answers(ctx, sample)
            if required or sample["ga_days"] < 0:
                continue
            earlier = clinical.calculate(self.form_id, answers)
            if (earlier.category == "diabetes_in_pregnancy_criteria"
                    or earlier.category == "gdm_criteria" and latest_category != "gdm_criteria"):
                return {"prior_abnormal_obs_id": sample["id"], "prior_category": earlier.category}
        return None

    def independent_pe_factors(self, ctx, blocked):
        """Only positive evidence independent of disputed fields. Keep the form blocked."""
        answers, _, _ = self.build_answers(ctx)
        if answers.get("protocol") != "nice_ng133":
            return []
        for field, src in self.answers.items():
            if any(name in blocked for name in source_names(src)):
                answers[field] = None
        return _partial_pe(answers, [], ctx, blocked)["reasons"]

    def compute(self, v, ctx):
        answers, required, unknown = self.build_answers(ctx)
        if self.id == "calc.preeclampsia_history" and required and answers["protocol"] == "nice_ng133":
            return _partial_pe(answers, sorted(set(required + unknown)), ctx)
        hb_floor_only = (self.id == "calc.anaemia_who" and answers["altitude_adjusted"] is not True
                         and answers["haemoglobin_g_l"] is not None and answers["trimester"] is not None)
        if required and not hb_floor_only:
            return result("INSUFFICIENT_DATA", missing=required)
        try:
            if self.id == "calc.epds":
                forms = ctx.facts("form.calculate_epds")
                out = clinical.calculate(self.form_id, answers, postpartum=bool(forms and forms[-1].get("postpartum")))
            else:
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
            if evidence.get("late_order_id") and age > end:
                details["schedule_basis"] = "ru_gdm_2024_late_order"
                reasons += ("Результат по отдельному позднему назначению КР-841.",)
            elif status == "OK" and not start <= age <= end:
                details["schedule_basis"] = "outside_routine_window"
                reasons += (f"Проба вне планового окна {fmt_ga(start)}–{fmt_ga(end)}. Нужна оценка врача.",)
                if out.category == "thresholds_not_met":
                    status = "MANUAL_REVIEW"
            if out.category != "diabetes_in_pregnancy_criteria" and (prior := self._prior_ogtt(ctx, out.category)):
                status = "MANUAL_REVIEW"
                details.update(prior)
                reasons += ("В другой пробе ПГТТ достигнут порог. Нужна оценка обоих результатов врачом.",)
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
                      reasons=[f"ИМТ до беременности {bmi:.1f} ({group}). Ориентир на всю беременность {lo}–{hi} кг"])


# ---------------------------------------------------------------- ML-адаптер

PRETERM_INPUTS = {
    "age_at_due_date_years": "derived.age_at_edd", "prepregnancy_bmi": "derived.bmi_pre",
    "previous_live_births": "anamnesis.previous_live_births", "previous_terminations": "anamnesis.previous_terminations",
    "previous_preterm_birth": "anamnesis.prev_preterm_birth", "chronic_hypertension": "anamnesis.chronic_hypertension",
    "preexisting_diabetes": "anamnesis.pregestational_diabetes", "previous_cesarean": "anamnesis.previous_cesarean",
    "prepregnancy_cigarettes_per_day": "pregnancy.cigarettes_per_day_pre",
}


class MLExpert(Component):
    """Versioned probability expert. Providers receive only the declared fields."""

    def __init__(self, *, id: str, title: str, contract: str, fields: dict[str, str],
                 outcome: str, predict: Callable, model_version: str | None = None):
        if not id.startswith("ml.") or not all((contract, fields, outcome)) or not callable(predict):
            raise ValueError("An ML expert requires an ml.* id, contract, inputs, outcome and predictor")
        self.fields, self.outcome, self._predict = dict(fields), outcome, predict
        self.model_version = model_version
        super().__init__(id=id, title=title, version=contract, kind="ml", mode="SHADOW",
                         inputs=list(dict.fromkeys(fields.values())))

    def prepare(self, values, days):
        return values

    def scope(self, v, days):
        return None

    def details(self, probabilities, days):
        return {}

    def compute(self, v, ctx):
        if refusal := self.scope(v, ctx.ga_days):
            return refusal
        if missing := [key for key in self.inputs if not usable(v[key])]:
            return result("INSUFFICIENT_DATA", missing=missing, reasons=["Не хватает обязательных полей."])
        values = {key: deepcopy(v[source]) for key, source in self.fields.items()}
        try:
            out = self._predict(self.prepare(values, ctx.ga_days))
        except (ImportError, OSError):
            return result("MODEL_UNAVAILABLE", reasons=["Недоступны веса или зависимости модели."])
        except Exception:
            return result("MODEL_ERROR", reasons=["Не удалось выполнить прогноз."])
        if not isinstance(out, dict) or out.get("input_contract_version") != self.version:
            return result("MODEL_ERROR", reasons=["Несовпадение версии входного контракта."])
        status = out.get("status")
        if status != "OK":
            if status in {"OUT_OF_SCOPE", "OOD"}:
                return result("NOT_APPLICABLE", reasons=["Вне области применения модели."],
                              details={"provider_status": status})
            if status in {"INSUFFICIENT_DATA", "MANUAL_REVIEW", "MODEL_ERROR", "MODEL_UNAVAILABLE"}:
                return result(status, reasons=out.get("reasons") or ["Расчёт недоступен."])
            return result("MODEL_ERROR", reasons=["Неизвестный статус модели."])
        try:
            version, p = out["model_version"], out["probabilities"]
            if not isinstance(version, str) or not version or self.model_version and self.model_version != version:
                raise ValueError
            value = _probability(p[self.outcome])
            details = self.details(p, ctx.ga_days)
        except (KeyError, ValueError, TypeError):
            return result("MODEL_ERROR", reasons=["Неверная версия модели или некорректные вероятности."])
        return result("OK", "MODEL", value, details={**details, "model_version": version, "outcome": self.outcome})


def _probability(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("Expected probability")
    return float(value)


class _CDCExpert(MLExpert):
    def scope(self, v, days):
        if days is None:
            return result("INSUFFICIENT_DATA", missing=["derived.dating_confidence"],
                          reasons=["Не установлен срок беременности."])
        if days < 0 or days >= 42 * 7:
            return result("NOT_APPLICABLE", reasons=["Срок за пределами календаря."])
        if usable(v["pregnancy.plurality"]) and v["pregnancy.plurality"] != 1:
            return result("NOT_APPLICABLE", reasons=["Модель проверялась только для одноплодной беременности."])
        if v["derived.dating_confidence"] != "high":
            return result("INSUFFICIENT_DATA", missing=["derived.dating_confidence"],
                          reasons=["Для оценки требуется подтверждённая датировка."])

    def prepare(self, values, days):
        values["singleton_confirmed"] = values.pop("plurality") == 1
        values["dating_confirmed"] = values.pop("confidence") == "high"
        values["pregnancy_ongoing"] = True
        return values


def _ptb(snapshot):
    clinical.lib()
    from src.inference.preterm_woman import predict_woman
    return predict_woman(snapshot)


def _hdp(snapshot):
    clinical.lib()
    from src.inference.hdp import predict_hdp
    return predict_hdp(snapshot)


_CDC_SCOPE = {"plurality": "pregnancy.plurality", "confidence": "derived.dating_confidence"}


class PretermWoman(_CDCExpert):
    """Conditional PTB distribution in an ongoing singleton pregnancy."""
    CONTRACT = "preterm-woman-input-v2"

    def __init__(self, predict_fn: Callable | None = None):
        super().__init__(id="ml.preterm_woman", title="Преждевременные роды до 37 недель",
                         contract=self.CONTRACT, fields={**PRETERM_INPUTS, **_CDC_SCOPE},
                         outcome="before_37_weeks", predict=predict_fn or _ptb,
                         model_version=None if predict_fn else "cdc-ptb-woman-week-2023-v1")

    def scope(self, v, days):
        if days is not None and not 140 <= days < 259:
            return result("NOT_APPLICABLE", reasons=["Расчёт PTB доступен на сроках 20+0–36+6."])
        return super().scope(v, days)

    def prepare(self, values, days):
        values = super().prepare(values, days)
        values["gestational_week"], values["gestational_day"] = divmod(days, 7)
        return values

    @staticmethod
    def details(p, days):
        p32, p34 = _probability(p["before_32_weeks"]), _probability(p["before_34_weeks"])
        p28 = _probability(p["preterm_within_next_4_weeks"])
        # All are cumulative probabilities on one clock, including the 28-day
        # horizon, which is capped at 37+0. Past and identical endpoints agree.
        points = sorted([(days, 0.0), (max(days, 224), p32), (max(days, 238), p34),
                         (259, _probability(p["before_37_weeks"])), (min(days + 28, 259), p28)])
        for (start, a), (end, b) in zip(points, points[1:]):
            if a > b + 1e-12 or start == end and abs(a - b) > 1e-12:
                raise ValueError
        return {"before_32": p32 if days < 224 else None, "before_34": p34 if days < 238 else None,
                "next_4_weeks": p28, "as_of_ga_days": days}


class HDPHistory(_CDCExpert):
    """One history-based reference for a birth-record flag, never a current diagnosis."""
    CONTRACT = "hdp-history-v1"

    def __init__(self, predict_fn: Callable | None = None):
        fields = {k: v for k, v in PRETERM_INPUTS.items() if k != "prepregnancy_cigarettes_per_day"}
        super().__init__(id="ml.hdp_history", title="Гипертензивные осложнения по анамнезу",
                         contract=self.CONTRACT, fields={**fields, **_CDC_SCOPE},
                         outcome="hdp_recorded", predict=predict_fn or _hdp,
                         model_version=None if predict_fn else "cdc-hdp-catboost-2023-08d1effab5f7")

    def scope(self, v, days):
        if v["anamnesis.chronic_hypertension"] is True:
            return result("NOT_APPLICABLE", reasons=["Хроническая гипертензия исключена из обучающей выборки."])
        return super().scope(v, days)

    def details(self, probabilities, days):
        return {"basis": "history_only", "horizon": "birth_record", "time_updated": False}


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
        if ctx.state.get("antenatal_closed") and (comp.kind == "ml" or comp.id in {
                "calc.anaemia_who", "calc.ogtt_who", "calc.preeclampsia_history", "calc.weight_gain"}):
            r = result("NOT_APPLICABLE", reasons=["Антенатальный эпизод завершён."])
        elif bad := sorted({blocked[n] for n in comp.inputs if n in blocked}):
            r = result("MANUAL_REVIEW", reasons=bad)              # противоречивые входы — не считаем
            if comp.id == "calc.preeclampsia_history" and isinstance(comp, FormCalculator):
                try:
                    factors = comp.independent_pe_factors(ctx, blocked)
                except Exception:
                    # Preserve the conflict and continue triage. The zone can still
                    # route known high factors directly from the history.
                    factors = []
                    r["reasons"].append("Дополнительная оценка анамнеза недоступна.")
                if factors:
                    r["details"] = {"independent_factors": factors, "source_ids": ["nice_ng133"]}
        else:
            try:
                r = comp.compute({n: ctx.value(n) for n in comp.inputs}, ctx)
                # Invalid provider output must not invalidate the entire safety snapshot.
                card = RiskCard.model_validate({**r, **base})
                row = card.model_dump()
                json.dumps(row, ensure_ascii=False, allow_nan=False).encode("utf-8")
                out.append(row)
                continue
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
    errors += [f"ML-эксперт {c.id} доступен только в режиме SHADOW"
               for c in components if c.kind == "ml" and (c.mode != "SHADOW" or not getattr(kb, "allow_draft", False))]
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
