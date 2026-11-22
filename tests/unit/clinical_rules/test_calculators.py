"""Проверка медицинских границ, контекстов и недопустимых входов."""

from datetime import date, datetime
from decimal import Decimal, localcontext
import math

import pytest

from src import clinical_rules as cr
from src.clinical_rules import restricted
from src.clinical_rules.common.validation import boolean, choice, integer, number, scores


@pytest.mark.parametrize("invalid", [True, False, "70", None, [], complex(1, 0)])
def test_numbers_are_not_coerced(invalid):
    with pytest.raises(TypeError):
        cr.calculate_bmi(invalid, 175)


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -math.inf, -1, 0, 19.99, 500.01, 10**1000])
def test_bmi_rejects_invalid_ranges(invalid):
    with pytest.raises(cr.ClinicalInputError):
        cr.calculate_bmi(invalid, 175)


@pytest.mark.parametrize("invalid", [True, 1.0, 1.5, "1", None])
def test_integer_scores_require_integers(invalid):
    with pytest.raises(TypeError):
        integer(invalid, "score", 0, 4)


@pytest.mark.parametrize("invalid", [0, 1, "false", "True", None])
def test_boolean_flags_require_actual_bools(invalid):
    with pytest.raises(TypeError):
        boolean(invalid, "flag")


def test_finite_number_contract_and_sequence_length():
    assert number(0, "x", 0, 100) == 0
    assert number(100, "x", 0, 100) == 100
    with pytest.raises(cr.ClinicalInputError):
        scores([0] * 8, "items", 9, 0, 4)
    with pytest.raises(TypeError):
        scores("000000000", "items", 9, 0, 4)
    with pytest.raises(cr.ClinicalInputError):
        choice(" premenopausal", "status", ("premenopausal",))


def test_numeric_reference_examples():
    assert cr.calculate_bmi(70, 175) == pytest.approx(22.857142857142858)
    assert cr.calculate_free_androgen_index(2, 40) == 5
    assert cr.calculate_mean_arterial_pressure(120, 60) == 80
    assert cr.calculate_urine_protein_creatinine_ratio(300, 10) == 30
    assert cr.calculate_obstetric_shock_index(120, 100) == 1.2
    assert cr.calculate_cerebroplacental_ratio(1.5, 0.75) == 2
    assert restricted.calculate_homa_ir(4.5, 10, fasting=True) == 2
    assert restricted.calculate_caro_index(4.5, 10, fasting=True) == 0.45
    assert restricted.calculate_quicki(5, 10, fasting=True) == pytest.approx(0.33845576557424684, rel=1e-4)


@pytest.mark.parametrize("calculate", [restricted.calculate_homa_ir, restricted.calculate_caro_index, restricted.calculate_quicki])
def test_fasting_context_is_required(calculate):
    with pytest.raises(cr.ClinicalInputError):
        calculate(5, 10, fasting=False)


@pytest.mark.parametrize("calculate,args", [
    (cr.calculate_free_androgen_index, (2, 0)),
    (cr.calculate_urine_protein_creatinine_ratio, (100, 0)),
    (cr.calculate_cerebroplacental_ratio, (1, 0)),
    (cr.calculate_mean_arterial_pressure, (100, 100)),
    (cr.calculate_mean_arterial_pressure, (90, 100)),
    (restricted.calculate_roma_percent, (0, 35, "premenopausal")),
    (restricted.calculate_roma_percent, (70, 0, "postmenopausal")),
])
def test_undefined_formulas_are_rejected(calculate, args):
    with pytest.raises(cr.ClinicalInputError):
        calculate(*args)


@pytest.mark.parametrize("status", ["premenopausal", "postmenopausal"])
def test_roma_against_independent_decimal_arithmetic(status):
    with localcontext() as context:
        context.prec = 45
        he4, ca125 = Decimal(70), Decimal(35)
        if status == "premenopausal":
            pi = Decimal(-12) + Decimal("2.38") * he4.ln() + Decimal("0.0626") * ca125.ln()
        else:
            pi = Decimal("-8.09") + Decimal("1.04") * he4.ln() + Decimal("0.732") * ca125.ln()
        expected = 100 * pi.exp() / (1 + pi.exp())
    assert restricted.calculate_roma_percent(70, 35, status) == pytest.approx(float(expected), rel=1e-12)


def test_roma_tiny_inputs_do_not_overflow():
    result = restricted.calculate_roma_percent(5e-324, 5e-324, "premenopausal")
    assert math.isfinite(result) and 0 <= result <= 100


@pytest.mark.parametrize("status,findings,expected", [
    ("premenopausal", (False, False, False, False, False), 0),
    ("premenopausal", (True, False, False, False, False), 100),
    ("premenopausal", (True, True, False, False, False), 300),
    ("postmenopausal", (True, True, False, False, False), 900),
])
def test_rmi_i_ultrasound_and_menopause_multipliers(status, findings, expected):
    result = cr.calculate_rmi_i(100, status, **dict(zip(
        ("multilocular", "solid_areas", "bilateral", "ascites", "metastases"), findings)))
    assert result == expected




def test_gestation_and_dates_do_not_use_decimal_week_conventions():
    assert cr.calculate_gestational_days(12, 6) == 90
    assert cr.calculate_gestational_days(28, 0) == 196
    assert cr.calculate_due_date(date(2026, 1, 1), 0) == date(2026, 10, 8)
    with pytest.raises(cr.ClinicalInputError):
        cr.calculate_gestational_days(12, 7)
    with pytest.raises(cr.ClinicalInputError):
        cr.calculate_gestational_days(45, 1)
    with pytest.raises(TypeError):
        cr.calculate_due_date(datetime(2026, 1, 1), 0)
    with pytest.raises(cr.ClinicalInputError):
        cr.calculate_due_date(date.max, 0)


@pytest.mark.parametrize("items,category", [([0, 0, 0, 4, 4], "screen_negative"),
                                          ([0, 0, 1, 4, 4], "possible_pe"),
                                          ([0, 0, 2, 4, 4], "possible_pe"),
                                          ([0, 0, 3, 4, 4], "screen_positive")])
def test_pedt_published_boundaries(items, category):
    assert cr.calculate_pedt(items).category == category


@pytest.mark.parametrize("total,category", [(26, "minimal"), (27, "mild"), (36, "mild"),
                                            (37, "moderate"), (49, "moderate"), (50, "severe"), (85, "severe")])
def test_ams_includes_score_50_and_makes_no_hormone_diagnosis(total, category):
    values = [1] * 17
    remainder = total - 17
    for index in range(17):
        addition = min(4, remainder)
        values[index] += addition
        remainder -= addition
    result = cr.calculate_ams(values)
    assert result.category == category
    assert "тестостерона" in result.reasons[0]


def test_epds_self_harm_overrides_low_total_and_missing_answers():
    result = cr.calculate_epds([0] * 9 + [1])
    assert result.value == 1 and result.urgent and result.category == "immediate_assessment"
    incomplete = cr.calculate_epds([None] + [0] * 8 + [1])
    assert incomplete.value is None and incomplete.urgent and incomplete.missing == ("item_1",)
    assert cr.calculate_epds([None] * 10).category == "insufficient_data"


def test_epds_total_threshold_and_raw_response_direction():
    assert cr.calculate_epds([3, 3, 3, 3] + [0] * 6).category == "below_screening_threshold"
    assert cr.calculate_epds([3, 3, 3, 3, 1] + [0] * 5).category == "further_assessment"
    assert cr.score_epds_response_positions([0] * 10) == (0, 0, 3, 0, 3, 3, 3, 3, 3, 3)


def test_questionnaires_complete_and_permitted_proration():
    assert cr.calculate_ferriman_gallwey([4] * 9) == 36
    assert cr.calculate_iciq_ui_sf(0, 0, 0) == 0
    assert cr.calculate_iciq_ui_sf(5, 6, 10) == 21
    with pytest.raises(cr.ClinicalInputError):
        cr.calculate_iciq_ui_sf(1, 3, 0)
    assert cr.calculate_pfdi20([4] * 6, [4] * 8, [4] * 6).value == 300
    prorated = cr.calculate_pfdi20([4, None, 0, 0, 0, 0], [0] * 8, [0] * 6)
    assert prorated.value == 20 and prorated.missing == ("popdi6[2]",)
    with pytest.raises(cr.ClinicalInputError):
        cr.calculate_pfdi20([None] * 6, [0] * 8, [0] * 6)
    assert cr.calculate_pfiq7([3] * 7, [3] * 7, [3] * 7).value == 300
    assert cr.calculate_pisq12([4] * 10 + [None] * 2, sexually_active=True).value == 48
    assert cr.calculate_pisq12([4] * 9 + [None] * 3, sexually_active=True).value is None
    assert cr.calculate_pisq12([4] * 12, sexually_active=False).category == "not_applicable"


def test_original_shim_keeps_published_categories_and_activity_context():
    assert cr.calculate_shim([4, 4, 4, 4, 5], sexual_activity_assessable=True).category == "mild"
    assert cr.calculate_shim([5] * 5, sexual_activity_assessable=False).category == "insufficient_activity_for_interpretation"


def test_small_screening_scales_and_discrete_faces():
    assert cr.calculate_id_migraine([True, False, True]).category == "screen_positive"
    assert cr.calculate_pain_nrs(3) == 3
    assert cr.calculate_wong_baker(10) == 10
    with pytest.raises(cr.ClinicalInputError):
        cr.calculate_wong_baker(3)


def test_ufs_qol_opposite_score_directions_and_full_form():
    best = cr.calculate_ufs_qol([1] * 8, [1] * 29)
    worst = cr.calculate_ufs_qol([5] * 8, [5] * 29)
    assert best["symptom_severity"] == 0 and worst["symptom_severity"] == 100
    assert all(value == 100 for name, value in best.items() if name != "symptom_severity")
    assert all(value == 0 for name, value in worst.items() if name != "symptom_severity")
    one_concern = cr.calculate_ufs_qol([1] * 8, [5] + [1] * 28)
    assert one_concern["concern"] == 80
    assert one_concern["health_related_quality_of_life"] == pytest.approx(100 * 112 / 116)
    with pytest.raises(cr.ClinicalInputError):
        cr.calculate_ufs_qol([1] * 7, [1] * 29)


def test_sf_mpq2_descriptor_groups_and_continuous_values():
    values = [0.0] * 22
    values[0] = 10
    result = cr.calculate_sf_mpq2(values)
    assert result["total"] == pytest.approx(10 / 22)
    assert result["continuous"] == pytest.approx(10 / 6)
    assert result["intermittent"] == result["neuropathic"] == result["affective"] == 0
    assert cr.calculate_sf_mpq2([2.5] * 22) == dict.fromkeys(result, 2.5)
    with pytest.raises(cr.ClinicalInputError):
        cr.calculate_sf_mpq2([10.1] * 22)
