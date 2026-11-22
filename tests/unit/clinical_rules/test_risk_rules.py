"""Граничные клинические сценарии для версий правил и их применимости."""

from dataclasses import FrozenInstanceError

import pytest

from src import clinical_rules as cr


def vte_case(**changes):
    case = dict(age_years=30, bmi_at_booking=24, parity=0, previous_vte="none",
                thrombophilia="none", delivery_mode="undelivered", gestational_age_days=140,
                phase="antenatal", postpartum_days=None, factors=dict.fromkeys(cr.VTE_FACTORS, False),
                protocol="ru_vte_2025")
    case.update(changes)
    if case["phase"] == "postpartum" and "parity" not in changes:
        case["parity"] = 1
    return case


def pe_case(**changes):
    case = dict(age_years=30, bmi_at_booking=24,
                factors=dict.fromkeys(cr.PREECLAMPSIA_HISTORY_FACTORS, False), protocol="nice_ng133")
    case.update(changes)
    return case


@pytest.mark.parametrize("protocol,age,bmi,expected", [
    ("ru_vte_2025", 35, 29.999, 0), ("ru_vte_2025", 35.01, 29.999, 1),
    ("ru_vte_2025", 30, 30, 1), ("ru_vte_2025", 30, 39.999, 1),
    ("ru_vte_2025", 30, 40, 2), ("ru_vte_2025", 30, 50, 2),
    ("rcog_2026", 30, 49.999, 2), ("rcog_2026", 30, 50, 4),
])
def test_vte_age_and_bmi_versions(protocol, age, bmi, expected):
    result = cr.assess_vte_risk(**vte_case(protocol=protocol, age_years=age, bmi_at_booking=bmi))
    assert result.value == expected


@pytest.mark.parametrize("factor", ["other_surgery", "systemic_infection", "immobility_dehydration"])
def test_rcog_2026_transient_factors_are_updated(factor):
    factors = dict.fromkeys(cr.VTE_FACTORS, False)
    factors[factor] = True
    current = cr.assess_vte_risk(**vte_case(protocol="rcog_2026", factors=factors))
    russian = cr.assess_vte_risk(**vte_case(factors=factors))
    assert current.value == 4 and current.category == "risk_threshold_met"
    assert russian.value == (3 if factor == "other_surgery" else 1)
    assert "rcog_position_2026" in current.source_ids


def test_vte_thresholds_and_prior_event_override():
    assert cr.assess_vte_risk(**vte_case(bmi_at_booking=40, parity=3)).category == "review_from_28_weeks"
    assert cr.assess_vte_risk(**vte_case(bmi_at_booking=40, parity=3, gestational_age_days=196)).category == "risk_threshold_met"
    assert cr.assess_vte_risk(**vte_case(previous_vte="single_major_surgery")).category == "specialist_review"
    postpartum = vte_case(delivery_mode="caesarean_in_labour", phase="postpartum", postpartum_days=1,
                          gestational_age_days=273)
    assert cr.assess_vte_risk(**postpartum).value == 2
    assert cr.assess_vte_risk(**postpartum).category == "risk_threshold_met"


def test_vte_missing_data_do_not_erase_known_risk():
    factors = dict.fromkeys(cr.VTE_FACTORS, False)
    factors.update(systemic_infection=True, family_history=None, active_bleeding=None)
    result = cr.assess_vte_risk(**vte_case(protocol="rcog_2026", factors=factors))
    assert result.value is None and result.category == "risk_threshold_met"
    assert result.missing == ("family_history", "active_bleeding")
    assert any("кровотечении" in reason for reason in result.reasons)


@pytest.mark.parametrize("changes", [
    {"phase": "antenatal", "delivery_mode": "vaginal"},
    {"phase": "antenatal", "postpartum_days": 1},
    {"phase": "postpartum", "postpartum_days": 1},
    {"phase": "postpartum", "postpartum_days": 43, "delivery_mode": "vaginal"},
    {"previous_vte": "other", "thrombophilia": "low"},
])
def test_vte_rejects_inconsistent_context(changes):
    with pytest.raises((cr.ClinicalInputError, TypeError)):
        cr.assess_vte_risk(**vte_case(**changes))


@pytest.mark.parametrize("factor", ["stillbirth", "postpartum_haemorrhage", "preterm_birth", "prolonged_labour", "ohss"])
def test_vte_rejects_inapplicable_factors(factor):
    factors = dict.fromkeys(cr.VTE_FACTORS, False)
    factors[factor] = True
    with pytest.raises(cr.ClinicalInputError):
        cr.assess_vte_risk(**vte_case(factors=factors))


def test_vte_postpartum_scope_and_preterm_consistency():
    factors = dict.fromkeys(cr.VTE_FACTORS, False)
    with pytest.raises(cr.ClinicalInputError):
        cr.assess_vte_risk(**vte_case(phase="postpartum", postpartum_days=1, delivery_mode="vaginal",
                                    gestational_age_days=250, factors=factors))
    factors["preterm_birth"] = True
    assert cr.assess_vte_risk(**vte_case(phase="postpartum", postpartum_days=1, delivery_mode="vaginal",
                                        gestational_age_days=250, factors=factors)).value == 1
    factors["art_ivf"] = True
    with pytest.raises(cr.ClinicalInputError):
        cr.assess_vte_risk(**vte_case(phase="postpartum", postpartum_days=1, delivery_mode="vaginal",
                                    gestational_age_days=250, factors=factors))


def test_vte_operative_birth_scope_differs_between_protocols():
    case = vte_case(phase="postpartum", postpartum_days=1, delivery_mode="operative_vaginal_other",
                    gestational_age_days=273)
    assert cr.assess_vte_risk(**case).value == 1
    case["protocol"] = "rcog_2026"
    assert cr.assess_vte_risk(**case).value == 0


def test_vte_unknown_bleeding_safety_is_separate_from_known_risk_score():
    factors = dict.fromkeys(cr.VTE_FACTORS, False)
    factors["active_bleeding"] = None
    result = cr.assess_vte_risk(**vte_case(factors=factors))
    assert result.value == 0 and result.missing == ("active_bleeding",)
    assert result.category == "insufficient_data"


def test_vte_postpartum_parity_includes_current_birth():
    case = vte_case(phase="postpartum", postpartum_days=1, delivery_mode="vaginal", gestational_age_days=273)
    assert cr.assess_vte_risk(**{**case, "parity": 2}).value == 0
    assert cr.assess_vte_risk(**{**case, "parity": 3}).value == 1
    with pytest.raises(cr.ClinicalInputError):
        cr.assess_vte_risk(**{**case, "parity": 0})


def test_missing_or_misspelled_dictionary_keys_fail_explicitly():
    factors = dict.fromkeys(cr.VTE_FACTORS, False)
    factors.pop("smoking")
    factors["smoker"] = False
    with pytest.raises(cr.ClinicalInputError, match="smoker"):
        cr.assess_vte_risk(**vte_case(factors=factors))


def test_preeclampsia_nice_multiple_pregnancy_is_moderate_and_prior_hypertension_is_high():
    factors = dict.fromkeys(cr.PREECLAMPSIA_HISTORY_FACTORS, False)
    factors["multiple_pregnancy"] = True
    assert cr.assess_preeclampsia_history(**pe_case(factors=factors)).category == "one_moderate_factor"
    factors["previous_other_hypertensive_pregnancy"] = True
    result = cr.assess_preeclampsia_history(**pe_case(factors=factors))
    assert result.category == "screening_criteria_met"
    assert "high:previous_hypertensive_pregnancy" in result.reasons


def test_preeclampsia_age_and_bmi_exact_boundaries():
    assert cr.assess_preeclampsia_history(**pe_case(age_years=40, bmi_at_booking=35)).category == "screening_criteria_met"
    assert cr.assess_preeclampsia_history(**pe_case(age_years=39.99, bmi_at_booking=34.99)).category == "criteria_not_met"


def test_preeclampsia_unknown_is_not_negative_and_positive_overrides_missing():
    factors = dict.fromkeys(cr.PREECLAMPSIA_HISTORY_FACTORS, False)
    factors["chronic_kidney_disease"] = None
    assert cr.assess_preeclampsia_history(**pe_case(factors=factors)).category == "insufficient_data"
    factors["chronic_hypertension"] = True
    result = cr.assess_preeclampsia_history(**pe_case(factors=factors))
    assert result.category == "screening_criteria_met" and result.missing


def ogtt(fasting, one_hour, two_hour, **changes):
    case = dict(fasting_mmol_l=fasting, one_hour_mmol_l=one_hour, two_hour_mmol_l=two_hour,
                gestational_age_days=175, venous_plasma=True, preparation_valid=True, protocol="who_2013")
    case.update(changes)
    return cr.assess_ogtt_75g(**case)


@pytest.mark.parametrize("glucose,category", [
    ((5.09, 9.99, 8.49), "thresholds_not_met"), ((5.1, 9, 8), "gdm_criteria"),
    ((5, 10, 8), "gdm_criteria"), ((5, 9, 8.5), "gdm_criteria"),
    ((7, 9, 8), "diabetes_in_pregnancy_criteria"), ((5, 9, 11.1), "diabetes_in_pregnancy_criteria"),
    ((None, 10, None), "gdm_criteria"), ((5, None, None), "insufficient_data"),
])
def test_who_ogtt_exact_thresholds_and_early_stopping(glucose, category):
    assert ogtt(*glucose).category == category


@pytest.mark.parametrize("glucose", [(5.1, 9, 8), (5, 10, 8), (5, 9, 8.5), (7, 9, 8), (5, 9, 11.1)])
def test_ambiguous_russian_pdf_branch_is_unavailable(glucose):
    with pytest.raises(cr.ClinicalInputError, match="protocol"):
        ogtt(*glucose, protocol="ru_pdf")


@pytest.mark.parametrize("changes", [{"venous_plasma": False}, {"preparation_valid": False}])
def test_ogtt_inapplicable_conditions(changes):
    assert ogtt(5, 9, 8, **changes).category == "not_applicable"


@pytest.mark.parametrize("systolic,diastolic,urgent", [(159, 109, False), (160, 90, True), (140, 110, True)])
def test_hypertensive_warning_uses_or_and_exact_severe_boundary(systolic, diastolic, urgent):
    factors = dict.fromkeys(cr.HYPERTENSIVE_WARNING_FACTORS, False)
    result = cr.assess_hypertensive_warning(systolic, diastolic, 140, 0, factors)
    assert result.urgent is urgent


def test_preeclampsia_without_proteinuria_and_danger_symptoms():
    factors = dict.fromkeys(cr.HYPERTENSIVE_WARNING_FACTORS, False)
    factors["organ_dysfunction_confirmed"] = True
    assert cr.assess_hypertensive_warning(140, 90, 140, 0, factors).category == "preeclampsia_assessment"
    factors["seizure"] = True
    assert cr.assess_hypertensive_warning(120, 80, 90, None, factors).urgent


@pytest.mark.parametrize("length,dilation,category", [(25, 0, "size_criterion_met"), (25.01, 10, "size_criterion_met"),
                                                     (25.01, 9.99, "size_criteria_not_met"),
                                                     (25.01, None, "insufficient_data")])
def test_cervical_ru_criteria(length, dilation, category):
    result = cr.assess_cervical_insufficiency_ru(length, dilation, 140, transvaginal=True,
                                                symptoms_of_labour=False, membranes_intact=True)
    assert result.category == category


def test_symptomatic_cervix_requires_different_path_and_window():
    assert cr.assess_cervical_insufficiency_ru(30, 0, 140, transvaginal=True,
                                               symptoms_of_labour=True, membranes_intact=True).urgent
    assert cr.assess_cervical_insufficiency_ru(20, 0, 259, transvaginal=True,
                                               symptoms_of_labour=False, membranes_intact=True).category == "not_applicable"


@pytest.mark.parametrize("ga,length,ffn,category", [
    (209, 40, None, "clinical_assessment_without_test_exclusion"),
    (210, 15, None, "preterm_labour_test_criterion_met"),
    (210, 15.01, None, "test_suggests_labour_unlikely"),
    (210, None, 50, "test_suggests_labour_unlikely"),
    (210, None, 50.01, "preterm_labour_test_criterion_met"),
    (210, None, None, "insufficient_data"), (259, 10, None, "not_applicable"),
])
def test_nice_symptomatic_ptl_boundaries(ga, length, ffn, category):
    assert cr.assess_suspected_preterm_labour_nice(ga, length, ffn, symptomatic=True,
        membranes_intact=True, test_quality_valid=True, singleton_pregnancy=True).category == category


def test_ptl_cannot_combine_tests_into_an_unvalidated_risk():
    with pytest.raises(cr.ClinicalInputError):
        cr.assess_suspected_preterm_labour_nice(210, 30, 10, symptomatic=True,
                                               membranes_intact=True, test_quality_valid=True, singleton_pregnancy=True)


@pytest.mark.parametrize("centile,doppler,growth,category", [
    (2.99, False, False, "fgr_criterion_met"), (3, False, False, "small_for_gestational_age_criteria"),
    (9.99, True, False, "fgr_criterion_met"), (10, False, False, "no_listed_growth_trigger"),
    (70, False, True, "fgr_criterion_met"), (5, None, False, "insufficient_data"),
])
def test_growth_size_is_not_the_whole_fgr_definition(centile, doppler, growth, category):
    result = cr.assess_fetal_growth_ru(centile, 50, reference_standard="Hadlock/reference-v1",
                                      abnormal_doppler=doppler, growth_deceleration=growth)
    assert result.category == category


def test_growth_requires_named_standard_and_cannot_accept_mass_as_percentile():
    with pytest.raises(cr.ClinicalInputError):
        cr.assess_fetal_growth_ru(2500, 50, reference_standard="Hadlock", abnormal_doppler=False, growth_deceleration=False)
    with pytest.raises(cr.ClinicalInputError):
        cr.assess_fetal_growth_ru(50, 50, reference_standard="", abnormal_doppler=False, growth_deceleration=False)


@pytest.mark.parametrize("features,category", [
    (("white", "white", "white", "white"), "normal"),
    (("amber", "white", "white", "white"), "suspicious"),
    (("amber", "amber", "white", "white"), "pathological"),
    (("white", "white", "white", "red"), "pathological"),
])
def test_ctg_combines_four_expert_features(features, category):
    assert cr.classify_intrapartum_ctg(*features, in_labour=True).category == category


def test_ctg_intrapartum_rule_is_not_valid_antenatally():
    with pytest.raises(cr.ClinicalInputError):
        cr.classify_intrapartum_ctg("white", "white", "white", "white", in_labour=False)
    with pytest.raises(cr.ClinicalInputError):
        cr.classify_intrapartum_ctg("red", "white", "white", "white", in_labour=True)


@pytest.mark.parametrize("loss,pulse,systolic,diastolic,expected", [
    (299, 110, 110, 70, False), (300, 101, 110, 70, True),
    (300, 100, 110, 70, False), (300, 90, 99, 70, True),
    (300, 90, 110, 59, True), (499, 90, 110, 70, False), (500, 90, 110, 70, True),
])
def test_who_2025_pph_early_combined_criteria(loss, pulse, systolic, diastolic, expected):
    result = cr.assess_postpartum_haemorrhage(loss, pulse, systolic, diastolic, 1, "vaginal",
                                             haemodynamic_instability=False, protocol="who_2025")
    assert result.urgent is expected


def test_pph_versions_and_instability_outside_who_window():
    assert not cr.assess_postpartum_haemorrhage(999, 90, 110, 70, 1, "caesarean",
        haemodynamic_instability=False, protocol="ru_2025").urgent
    assert cr.assess_postpartum_haemorrhage(1000, 90, 110, 70, 1, "caesarean",
        haemodynamic_instability=False, protocol="ru_2025").urgent
    assert cr.assess_postpartum_haemorrhage(100, 90, 110, 70, 48, "vaginal",
        haemodynamic_instability=True, protocol="who_2025").urgent


@pytest.mark.parametrize("hb,trimester,category", [(110, 1, "normal_range"), (109.9, 1, "mild"),
    (105, 2, "normal_range"), (104.9, 2, "mild"), (95, 2, "mild"), (94.9, 2, "moderate"),
    (70, 3, "moderate"), (69.9, 3, "severe")])
def test_who_2024_anaemia(hb, trimester, category):
    assert cr.assess_pregnancy_anaemia_who(hb, trimester, altitude_adjusted=True).category == category


@pytest.mark.parametrize("bile_acids,category", [(18.99, "below_rcog_classification_threshold"),
    (19, "mild"), (39.99, "mild"), (40, "moderate"), (99.99, "moderate"), (100, "severe")])
def test_confirmed_icp_peak_bile_acid_boundaries(bile_acids, category):
    assert cr.classify_confirmed_icp_rcog(bile_acids, icp_confirmed=True).category == category


def test_results_are_immutable():
    result = cr.calculate_epds([0] * 10)
    with pytest.raises(FrozenInstanceError):
        result.urgent = True
