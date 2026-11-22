"""Совместимые импорты: единственные реализации находятся в папках функций."""

from .assess_preeclampsia_history.function import assess_preeclampsia_history
from .assess_vte_risk.function import assess_vte_risk
from .assess_hypertensive_warning.function import assess_hypertensive_warning
from .assess_cervical_insufficiency_ru.function import assess_cervical_insufficiency_ru
from .assess_suspected_preterm_labour_nice.function import assess_suspected_preterm_labour_nice
from .assess_fetal_growth_ru.function import assess_fetal_growth_ru
from .assess_postpartum_haemorrhage.function import assess_postpartum_haemorrhage
from ._constants import PREECLAMPSIA_HIGH_FACTORS
from ._constants import PREECLAMPSIA_HISTORY_FACTORS
from ._constants import VTE_FACTOR_WEIGHTS
from ._constants import VTE_FACTORS
from ._constants import POSTPARTUM_VTE_FACTORS
from ._constants import HYPERTENSIVE_WARNING_FACTORS
from ._shared import _any_known
