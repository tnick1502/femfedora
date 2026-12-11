"""Ядро беременности: факты -> таймлайн недели -> PregnancyState (кэш) -> что сделать, риски, мини-консилиум."""

from .core import Core
from .ingest import IngestError
from .kb import KB, KBError, load_kb
from .model import Expectation, PregnancyState, RiskCard, Task
from .risk import Component, FormCalculator, PretermWoman, WeightGain


def default_components(kb: KB, *, preterm_predict=None) -> list[Component]:
    """Реестр модуля рисков: калькуляторы из calculators.yaml (src/clinical_rules) + калькуляторы в коде + ML."""
    ogtt_schedule = next((item["schedule"] for item in kb.timeline.get("items", []) if item["id"] == "kr288.ogtt"), None)
    components = [FormCalculator(c, kb.concepts, screening_schedule=ogtt_schedule if c["id"] == "calc.ogtt_who" else None)
                  for c in kb.calculators.values()]
    if kb.allow_draft:
        components.extend((WeightGain(), PretermWoman(preterm_predict)))
    return components


__all__ = ["Core", "IngestError", "KB", "KBError", "load_kb", "default_components", "PregnancyState", "Expectation",
           "RiskCard", "Task", "Component", "FormCalculator", "WeightGain", "PretermWoman"]
