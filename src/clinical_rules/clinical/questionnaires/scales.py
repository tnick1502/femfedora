"""Совместимые импорты: единственные реализации находятся в папках функций."""

from .calculate_pedt.function import calculate_pedt
from .calculate_ams.function import calculate_ams
from .calculate_shim.function import calculate_shim
from .calculate_id_migraine.function import calculate_id_migraine
from .calculate_epds.function import calculate_epds
from .score_epds_response_positions.function import score_epds_response_positions
from .calculate_iciq_ui_sf.function import calculate_iciq_ui_sf
from .calculate_pfdi20.function import calculate_pfdi20
from .calculate_pfiq7.function import calculate_pfiq7
from .calculate_pisq12.function import calculate_pisq12
from .calculate_pain_nrs.function import calculate_pain_nrs
from .calculate_wong_baker.function import calculate_wong_baker
from .calculate_ufs_qol.function import calculate_ufs_qol
from .calculate_sf_mpq2.function import calculate_sf_mpq2
from ._shared import _mean_subscale
