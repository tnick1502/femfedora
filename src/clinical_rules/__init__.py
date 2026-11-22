"""Клинические формулы и шкалы с явной областью применения, без обучения ML.

Основной набор находится в clinical; ограничения и источники — в evidence.
Архивные и исследовательские инструменты импортируются только явно.
"""

from .clinical import *
from .clinical import __all__ as _clinical_exports
from .common import Assessment, ClinicalInputError, get_clinical_source

__all__ = [*_clinical_exports, "Assessment", "ClinicalInputError", "get_clinical_source"]
