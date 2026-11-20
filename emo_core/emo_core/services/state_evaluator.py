"""Оценка состояния для ответа: основания рекомендации специалиста и план ответа.

StateEvaluator.evaluate — единственная точка, где из анализа реплики, истории наблюдений и
шкал получается SupportState. Тему и действие обычного ответа выбирает support_planner;
здесь к ним добавляются основания обращения к специалисту и контекст. Не диагностика.
"""

from emo_core.schemas.emotion import SupportState
from emo_core.services.support_planner import plan_response

DEFAULT_PERSISTENCE = {"window_days": 30, "min_distinct_days": 3, "min_span_days": 14}


class StateEvaluator:
    """Явные правила текущей потребности в поддержке. Не диагностика.

    Частота упоминаний не приравнивается к выраженности: рекомендация специалиста возникает
    из длительности (жалоба повторяется в разные дни на протяжении двух и более недель),
    влияния на повседневную жизнь, результата шкалы или сигнала безопасности.
    """

    def __init__(self, rules=None):
        """Загружает правила длительности жалоб, дополняя отсутствующие значения стандартными."""
        self.persistence = {**DEFAULT_PERSISTENCE, **((rules or {}).get("persistence") or {})}

    def pattern(self, code, recurrence, complaints):
        """Определяет характер повторения маркера: unknown, recurring или persistent.

        С историей учитывает число разных дней и интервал между первым и последним.
        Без истории поддерживает прежний счётчик карточки, который может дать
        только recurring, но не основание persistent.
        """
        if recurrence is None:
            # Совместимость: без истории наблюдений известен только счётчик карточки.
            repeated = any(
                c.category == code and c.details.get("observations", 0) >= 3 for c in complaints
            )
            return "recurring" if repeated else "unknown"
        seen = recurrence.get(code)
        if not seen or seen["days"] < self.persistence["min_distinct_days"]:
            return "unknown"
        return (
            "persistent" if seen["span_days"] >= self.persistence["min_span_days"] else "recurring"
        )

    def evaluate(
        self,
        analysis,
        complaints,
        route,
        postpartum=False,
        threshold=0.7,
        *,
        perinatal=None,
        recurrence=None,
        screening=None,
        patient_context=None,
        risks=(),
    ):
        """Возвращает SupportState: план ответа, основания рекомендации и контекст.

        План (действие, темы, тон) строит support_planner по текущей реплике, недавним
        просьбам и истории из patient_context. Основания рекомендации специалиста —
        маршрут безопасности, длительность наблюдений, влияние на повседневную жизнь и
        свежие шкалы — от плана не зависят. Диагноз не вычисляется, БД не меняется.
        """
        patient_context = patient_context or {}
        short = patient_context.get("short", {})
        long = patient_context.get("long", {})
        plan = plan_response(
            analysis,
            route,
            risks,
            patient_context,
            perinatal.stage if perinatal else "unknown",
            threshold,
        )
        pattern = self.pattern(plan.primary_support_need, recurrence, complaints)
        reasons = []
        if route != "normal":
            reasons.append("safety_route")
        if pattern == "persistent":
            reasons.append("persistent_complaint")
        if (
            pattern != "persistent"
            and recurrence is not None
            and any(
                self.pattern(c.category, recurrence, complaints) == "persistent"
                for c in complaints
                if c.status in ("new", "active")
            )
        ):
            reasons.append("persistent_complaint")
        if analysis.markers.get("functional_impact", 0) >= threshold:
            reasons.append("functional_impact")
        if (
            recurrence is not None
            and self.pattern("maternal_estrangement", recurrence, complaints) != "unknown"
        ):
            reasons.append("persistent_maternal_estrangement")
        for result in screening or []:
            if result.get("safety_flags"):
                reasons.append(f"screening_safety_item:{result['code']}")
            elif result.get("followup"):
                reasons.append(f"screening_followup:{result['code']}")
        if perinatal is not None:
            postpartum = perinatal.postpartum
        improving = analysis.markers.get("self_reported_improvement", 0) >= threshold
        worsening = analysis.markers.get("self_reported_worsening", 0) >= threshold
        return SupportState(
            **plan.model_dump(),
            distress_pattern=pattern,
            safety_route=route,
            recommend_specialist=bool(reasons),
            specialist_reasons=reasons,
            postpartum=postpartum,
            perinatal_stage=perinatal.stage if perinatal else "unknown",
            gestational_week=perinatal.gestational_week if perinatal else None,
            postpartum_weeks=perinatal.postpartum_weeks if perinatal else None,
            current_signals=[k for k, v in analysis.markers.items() if v >= threshold],
            recent_signals=[row["code"] for row in short.get("recent", [])],
            analysis_scope=analysis.scope if analysis.available else "unavailable",
            change="mixed"
            if improving and worsening
            else "worsening"
            if worsening
            else "improving"
            if improving
            else "unknown",
            functional_impact=analysis.markers.get("functional_impact", 0) >= threshold,
            birth_trauma_followup=any(
                r.get("code") == "CITYBITS"
                and r.get("followup")
                and not r.get("stale")
                and not r.get("other_episode")
                for r in long.get("scales", [])
            ),
            context_conflicts=patient_context.get("conflicts", []),
        )
