"""Совместимые импорты: единственные реализации находятся в папках функций."""

from .calculate_bmi.function import calculate_bmi
from .calculate_gestational_days.function import calculate_gestational_days
from .calculate_due_date.function import calculate_due_date
from .calculate_mean_arterial_pressure.function import calculate_mean_arterial_pressure
from .calculate_cerebroplacental_ratio.function import calculate_cerebroplacental_ratio
from .calculate_obstetric_shock_index.function import calculate_obstetric_shock_index
from ._shared import _blood_pressure
