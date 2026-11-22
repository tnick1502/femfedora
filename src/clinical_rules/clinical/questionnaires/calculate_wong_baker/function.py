"""Wong-Baker FACES: самооценка боли."""

from __future__ import annotations

from src.clinical_rules.common.validation import ClinicalInputError, integer


def calculate_wong_baker(face_score: int) -> int:
    """Проверить оценку выбранного пациентом лица Wong–Baker FACES.

    :param face_score: одно из значений 0, 2, 4, 6, 8, 10
    :return: соответствующая оценка; выбор лица выполняет пациент
    """
    value = integer(face_score, "face_score", 0, 10)
    if value % 2:
        raise ClinicalInputError("face_score: допустимы только 0, 2, 4, 6, 8, 10")
    return value
