"""Результаты клинических правил с происхождением и неполнотой данных."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Assessment:
    """Баллы или категория правила, которые не являются клиническим диагнозом.

    `missing` всегда сохраняется даже при уже найденном положительном критерии.
    `urgent` означает необходимость срочной оценки специалистом.
    Пустой список причин не доказывает отсутствие заболевания.
    """

    value: float | int | None
    category: str
    rule_id: str
    source_ids: tuple[str, ...]
    reasons: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    urgent: bool = False

