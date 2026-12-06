"""Отбор для продукта не меняет клиническую валидацию и исходные реализации."""

from collections import Counter

import pytest

from src.clinical_rules.common import ClinicalInputError
from src.clinical_rules.forms import get_form, list_forms
from src.clinical_rules.forms.profiles import get_form_selection, list_profile_forms, load_form_selection


def test_product_selection_covers_all_forms_once_and_keeps_legacy_catalog() -> None:
    """Проверить полный и обратимый отбор без удаления библиотечных форм.

    :return: None
    """
    selection = load_form_selection()
    counts = Counter(row["profile"] for row in selection["forms"])
    assert counts == {"pregnancy": 20, "perinatal_specialist": 8, "gynaecology": 8,
                      "andrology": 3, "development": 1, "restricted": 4,
                      "reference": 8, "infrastructure": 1}
    assert len(list_forms()) == len(list_profile_forms(profile="all")) == 53
    assert selection["selection_is_clinical_approval"] is False
    assert {row["id"] for row in list_profile_forms()} == {
        row["id"] for row in selection["forms"] if row["profile"] == "pregnancy"
    }


@pytest.mark.parametrize("name", ["calculate_pedt", "calculate_ams", "calculate_shim"])
def test_male_tools_remain_executable_in_library_but_are_not_in_pregnancy(name: str) -> None:
    """Сохранить мужские инструменты отдельно от каталога беременной.

    :param name: идентификатор мужской формы
    :return: None
    """
    assert get_form_selection(name)["profile"] == "andrology"
    assert name not in {row["id"] for row in list_profile_forms()}
    assert get_form(name)["clinical_status"] == "clinical"


@pytest.mark.parametrize("row", list_profile_forms(), ids=lambda row: row["id"])
def test_primary_profile_contains_only_clinical_forms_without_granting_approval(row: dict) -> None:
    """Не повышать restricted/reference до клинических инструментов продуктовым фильтром.

    :param row: форма основного каталога
    :return: None
    """
    form = get_form(row["id"])
    assert form["clinical_status"] == "clinical"
    assert form["software_clinical_approval"] is False


def test_guideline_filter_is_intersection_and_unknown_profile_fails() -> None:
    """Сохранить выбор версии рекомендаций отдельно от продуктовой применимости.

    :return: None
    """
    russian = {row["id"] for row in list_forms(russian_only=True)}
    primary = {row["id"] for row in list_profile_forms()}
    assert {row["id"] for row in list_profile_forms(russian_only=True)} == russian & primary
    with pytest.raises(ClinicalInputError):
        list_profile_forms(profile="pregnacy")
