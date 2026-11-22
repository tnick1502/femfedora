"""Совместимые импорты: единственные реализации находятся в папках функций."""

from .calculate_ferriman_gallwey.function import calculate_ferriman_gallwey
from .classify_pop_q.function import classify_pop_q
from .describe_tanner_breast_stage.function import describe_tanner_breast_stage
from .describe_figo_fibroid_type.function import describe_figo_fibroid_type
from .assess_musa_features.function import assess_musa_features
from .classify_ifcpc_transformation_zone.function import classify_ifcpc_transformation_zone
from .classify_intrapartum_ctg.function import classify_intrapartum_ctg
from ._constants import MUSA_DIRECT_SIGNS
from ._constants import MUSA_INDIRECT_SIGNS
