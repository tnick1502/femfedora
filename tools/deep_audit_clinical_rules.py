"""Воспроизводимые проверки 40 функций и 53 форм без клинических обещаний.

--exhaustive-epds перебирает все 4**10 полных векторов EPDS для двух
протоколов и адаптера. Это математическая проверка, не валидация на пациентах.
Ожидания ниже заданы по опубликованным ключам, без вызова проверяемой функции
для получения ожидаемого ответа. Отчёт содержит реальные числа проверок по API.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
import dis
import hashlib
import inspect
from itertools import combinations, product
import json
import math
from pathlib import Path
import random
import sys
from types import CodeType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import clinical_rules as cr
from src.clinical_rules.common.case_checks import _assert_expected, _check_case, _normalise_result
from src.clinical_rules.forms import calculate_from_form, get_form, list_forms
from src.clinical_rules.forms.runtime import _read_value

BASE = ROOT / 'src/clinical_rules'
COUNTS = Counter()
SEEN = defaultdict(set)
TOOL_INDEX = json.loads((BASE / 'clinical/index.json').read_text())['tools']
WATCHED = {str((BASE / row['path'] / 'function.py').resolve()): row['id'] for row in TOOL_INDEX}


def _trace(frame, event, arg):
    if frame.f_code.co_filename not in WATCHED:
        return None
    if event == 'line':
        SEEN[WATCHED[frame.f_code.co_filename]].add(frame.f_lineno)
    return _trace


def _expect(name, arguments, expected=None, error=False):
    try:
        actual = getattr(cr, name)(**arguments)
    except (TypeError, cr.ClinicalInputError):
        if not error:
            raise
    else:
        assert not error, (name, arguments, 'ожидалась ошибка')
        _assert_expected(_normalise_result(actual), expected)
    COUNTS[name] += 1


def _total_vector(total, length, lower, upper):
    values = [lower] * length
    remaining = total - length * lower
    for index in range(length):
        part = min(remaining, upper - lower)
        values[index] += part
        remaining -= part
    assert remaining == 0
    return values


def _check_forms():
    """Типы/единицы/границы каждого поля плюс сквозной запуск каждой формы."""
    counts = Counter()
    for row in list_forms():
        form = get_form(row['id'])
        answers = json.loads((BASE / form['example_path']).read_text())['answers']
        calculate_from_form(row['id'], answers)
        counts['end_to_end_valid'] += 1
        try:
            calculate_from_form(row['id'], answers | {'__unknown_field__': True})
        except cr.ClinicalInputError:
            counts['unknown_field_rejected'] += 1
        else:
            raise AssertionError(row['id'])
        for field in form['fields']:
            schema = field['answer']
            kind = schema['type']
            invalid = []
            if kind in ('integer', 'number'):
                invalid = [True, '1', [], {}, math.nan, math.inf, -math.inf, 10**1000]
                if kind == 'integer':
                    invalid += [1.5, 1.0]
                if 'minimum' in schema:
                    invalid.append(schema['minimum'] - 1)
                if 'exclusive_minimum' in schema:
                    invalid.append(schema['exclusive_minimum'])
                if 'maximum' in schema:
                    invalid.append(schema['maximum'] + 1)
            elif kind == 'boolean':
                invalid = [0, 1, 'Да', 'False', [], {}]
            elif kind == 'string':
                invalid = [True, 1, [], {}]
                if schema.get('min_length', 0) > 0:
                    invalid += ['', '   ']
            elif kind == 'date':
                invalid = ['2026-02-30', '2026-1-1', '2026-11-03T00:00:00', 1, True,
                           datetime(2026, 11, 3)]
            if not schema['nullable']:
                invalid.append(None)
            quantity = field.get('submission_format') == 'quantity'
            for value in invalid:
                submitted = {'value': value, 'unit': field['unit']['code']} if quantity and value is not None else value
                try:
                    _read_value(field, submitted)
                except (TypeError, cr.ClinicalInputError):
                    counts['invalid_field_value_rejected'] += 1
                else:
                    raise AssertionError((row['id'], field['id'], submitted))
            for option in schema.get('options', []):
                value = option['value']
                submitted = {'value': value, 'unit': field['unit']['code']} if quantity and value is not None else value
                _read_value(field, submitted)
                counts['declared_option_accepted'] += 1
            if quantity:
                # Test the unit envelope separately from clinical reference intervals.
                for invalid_quantity in [1, {'value': 1, 'unit': 'wrong'},
                                         {'value': 1, 'unit': field['unit']['code'], 'extra': 1},
                                         {'value': None, 'unit': field['unit']['code']}]:
                    try:
                        _read_value(field, invalid_quantity)
                    except cr.ClinicalInputError:
                        counts['invalid_quantity_rejected'] += 1
                    else:
                        raise AssertionError((row['id'], field['id']))
            counts['fields'] += 1
    return dict(counts)


def _check_questionnaires(exhaustive):
    for values in product(range(5), repeat=5):
        total = sum(values)
        category = ('screen_negative', 'possible_pe', 'screen_positive')[0 if total <= 8 else 1 if total <= 10 else 2]
        _expect('calculate_pedt', dict(item_scores=values), dict(value=total, category=category))
    for total in range(17, 86):
        values = _total_vector(total, 17, 1, 5)
        category = 'minimal' if total < 27 else 'mild' if total < 37 else 'moderate' if total < 50 else 'severe'
        for shift in range(17):
            rotated = values[shift:] + values[:shift]
            _expect('calculate_ams', dict(item_scores=rotated), dict(value=total, category=category))
    for first in range(1, 6):
        for other in product(range(6), repeat=4):
            values = (first,) + other
            total = sum(values)
            category = ('insufficient_activity_for_interpretation' if 0 in values else
                        'severe' if total < 8 else 'moderate' if total < 12 else
                        'mild_to_moderate' if total < 17 else 'mild' if total < 22 else 'screen_negative')
            _expect('calculate_shim', dict(item_scores=values, sexual_activity_assessable=True),
                    dict(value=total, category=category))
    for answers in product((False, True), repeat=3):
        _expect('calculate_id_migraine', dict(answers=answers),
                dict(value=sum(answers), category='screen_positive' if sum(answers) >= 2 else 'screen_negative'))
    # A reproducible bounded sample always checks missingness, which the full 4**10 grid does not contain.
    random_source = random.Random(20261103)
    vectors = [[random_source.choice([0, 1, 2, 3, None]) for _ in range(10)] for _ in range(400)]
    vectors += [_total_vector(total, 10, 0, 3) for total in range(31)]
    for values in vectors:
        for protocol, threshold in [('cope_2023', 13), ('ru_postpartum_2024', 10)]:
            urgent = values[9] is not None and values[9] > 0
            total = None if None in values else sum(values)
            category = ('immediate_assessment' if urgent else 'insufficient_data' if total is None else
                        'further_assessment' if total >= threshold else 'below_screening_threshold')
            _expect('calculate_epds', dict(item_scores=values, protocol=protocol),
                    dict(value=total, category=category, urgent=urgent))
    # Disable line instrumentation only for this potentially expensive finite enumeration.
    previous_trace = sys.gettrace()
    if exhaustive:
        sys.settrace(None)
    values_to_check = product(range(4) if exhaustive else (0, 3), repeat=10)
    for positions in values_to_check:
        expected = [positions[i] if i in (0, 1, 3) else 3 - positions[i] for i in range(10)]
        _expect('score_epds_response_positions', dict(response_positions=positions), expected)
        if exhaustive:
            for protocol, threshold in [('cope_2023', 13), ('ru_postpartum_2024', 10)]:
                urgent = expected[9] > 0
                category = 'immediate_assessment' if urgent else 'further_assessment' if sum(expected) >= threshold else 'below_screening_threshold'
                _expect('calculate_epds', dict(item_scores=expected, protocol=protocol),
                        dict(value=sum(expected), category=category, urgent=urgent))
    sys.settrace(previous_trace)
    for frequency, amount, impact in product(range(6), (0, 2, 4, 6), range(11)):
        _expect('calculate_iciq_ui_sf', dict(frequency_score=frequency, amount_score=amount, impact_score=impact),
                frequency + amount + impact)
    for name, keys, lengths, maximum in [('calculate_pfdi20', ['popdi6', 'cradi8', 'udi6'], [6, 8, 6], 4),
                                       ('calculate_pfiq7', ['urinary', 'colorectal', 'prolapse'], [7, 7, 7], 3)]:
        for levels in product(range(maximum + 1), repeat=3):
            arguments = {key: [level] * length for key, length, level in zip(keys, lengths, levels)}
            _expect(name, arguments, dict(value=sum(levels) * 100 / maximum, category='complete'))
        for key, length in zip(keys, lengths):
            for position in range(length):
                arguments = {k: [0] * n for k, n in zip(keys, lengths)}
                arguments[key] = [None] * length
                arguments[key][position] = maximum
                _expect(name, arguments, dict(value=100, category='prorated'))
    for missing_count in range(4):
        for indices in combinations(range(12), missing_count):
            values = [None if i in indices else i % 5 for i in range(12)]
            observed = [value for value in values if value is not None]
            _expect('calculate_pisq12', dict(item_scores=values, sexually_active=True),
                    dict(value=None if missing_count > 2 else 12 * sum(observed) / len(observed),
                         category='insufficient_data' if missing_count > 2 else 'prorated' if missing_count else 'complete'))
    for value in range(11):
        _expect('calculate_pain_nrs', dict(pain_score=value), value)
    for value in range(0, 11, 2):
        _expect('calculate_wong_baker', dict(face_score=value), value)
    ufs_groups = {'concern': [9, 15, 22, 28, 32], 'activities': [10, 11, 13, 19, 20, 27, 29],
                  'energy_mood': [12, 17, 23, 24, 25, 31, 35], 'control': [14, 16, 26, 30, 34],
                  'self_consciousness': [18, 21, 33], 'sexual_function': [36, 37]}
    for item in range(1, 38):
        vector = [5 if i == item else 1 for i in range(1, 38)]
        expected = dict(symptom_severity=12.5 if item <= 8 else 0,
                        health_related_quality_of_life=100 if item <= 8 else 100 - 100 / 29)
        expected.update({key: 100 - 100 / len(indices) if item in indices else 100 for key, indices in ufs_groups.items()})
        _expect('calculate_ufs_qol', dict(symptom_scores=vector[:8], quality_of_life_scores=vector[8:]), expected)
    mpq_groups = {'continuous': [1, 5, 6, 8, 9, 10], 'intermittent': [2, 3, 4, 11, 16, 18],
                  'neuropathic': [7, 17, 19, 20, 21, 22], 'affective': [12, 13, 14, 15]}
    for item in range(1, 23):
        expected = dict(total=10 / 22)
        expected.update({key: 10 / len(indices) if item in indices else 0 for key, indices in mpq_groups.items()})
        _expect('calculate_sf_mpq2', dict(item_scores=[10 if i == item else 0 for i in range(1, 23)]), expected)


def _check_objective():
    for numerator, denominator in product((0, 1, 2, 20), (1, 2, 40, 100)):
        _expect('calculate_free_androgen_index', dict(testosterone_nmol_l=numerator, shbg_nmol_l=denominator),
                100 * numerator / denominator)
        _expect('calculate_urine_protein_creatinine_ratio', dict(protein_mg_l=numerator, creatinine_mmol_l=denominator),
                numerator / denominator)
    for weight, height in product((20, 70, 500), (100, 175, 250)):
        _expect('calculate_bmi', dict(weight_kg=weight, height_cm=height), 10000 * weight / height**2)
    for weeks, days in product(range(46), range(7)):
        _expect('calculate_gestational_days', dict(weeks=weeks, days=days), 7 * weeks + days, error=7 * weeks + days > 315)
    for initial in [date(2024, 2, 28), date(2026, 12, 31), date(2000, 1, 1)]:
        for ga in (0, 1, 139, 279, 280, 315):
            _expect('calculate_due_date', dict(reference_date=initial, gestational_age_days=ga),
                    (initial + timedelta(days=280 - ga)).isoformat())
    for systolic, diastolic in product((40, 100, 120, 160, 300), (10, 60, 80, 110, 200)):
        _expect('calculate_mean_arterial_pressure', dict(systolic_mmhg=systolic, diastolic_mmhg=diastolic),
                diastolic + (systolic - diastolic) / 3, error=systolic <= diastolic)
    for mca, ua in product((0.1, 1, 2, 10), repeat=2):
        _expect('calculate_cerebroplacental_ratio', dict(mca_pulsatility_index=mca, ua_pulsatility_index=ua), mca / ua)
    for pulse, pressure in product((20, 100, 300), (40, 100, 300)):
        _expect('calculate_obstetric_shock_index', dict(heart_rate_bpm=pulse, systolic_mmhg=pressure), pulse / pressure)
    for fasting, hour, two_hours in product((None, 5.09, 5.1, 6.99, 7), (None, 9.99, 10), (None, 8.49, 8.5, 11.09, 11.1)):
        diabetes = (fasting is not None and fasting >= 7) or (two_hours is not None and two_hours >= 11.1)
        gdm = (fasting is not None and fasting >= 5.1) or (hour is not None and hour >= 10) or (two_hours is not None and two_hours >= 8.5)
        category = 'diabetes_in_pregnancy_criteria' if diabetes else 'gdm_criteria' if gdm else 'insufficient_data' if None in (fasting, hour, two_hours) else 'thresholds_not_met'
        _expect('assess_ogtt_75g', dict(fasting_mmol_l=fasting, one_hour_mmol_l=hour, two_hour_mmol_l=two_hours,
                                      gestational_age_days=180, venous_plasma=True, preparation_valid=True, protocol='who_2013'), dict(category=category))
    for trimester, hb in product((1, 2, 3), range(20, 251)):
        low, normal = (95, 105) if trimester == 2 else (100, 110)
        category = 'severe' if hb < 70 else 'moderate' if hb < low else 'mild' if hb < normal else 'normal_range'
        _expect('assess_pregnancy_anaemia_who', dict(haemoglobin_g_l=hb, trimester=trimester, altitude_adjusted=True),
                dict(category=category, urgent=hb < 70))
    for peak, confirmed in product((0, 18.99, 19, 39.99, 40, 99.99, 100, 1000), (False, True)):
        category = 'clinical_confirmation_required' if not confirmed else 'below_rcog_classification_threshold' if peak < 19 else 'mild' if peak < 40 else 'moderate' if peak < 100 else 'severe'
        _expect('classify_confirmed_icp_rcog', dict(peak_bile_acids_umol_l=peak, icp_confirmed=confirmed), dict(category=category))
    for item, score in product(range(9), range(5)):
        _expect('calculate_ferriman_gallwey', dict(site_scores=[score if i == item else 0 for i in range(9)]), score)
    for tvl in (4, 6, 10, 20):
        for edge in (-3, -1.001, -1, 0, 1, 1.001, tvl - 2 - .001, tvl - 2, tvl):
            stage = 0 if edge == -3 else 1 if edge < -1 else 2 if edge <= 1 else 3 if edge < tvl - 2 else 4
            _expect('classify_pop_q', dict(aa_cm=min(3, max(-3, edge)), ba_cm=edge, c_cm=-tvl,
                                          ap_cm=-3, bp_cm=-3, total_vaginal_length_cm=tvl, d_cm=None),
                    dict(value=stage, category=f'stage_{stage}'))
    for stage in range(1, 6):
        assert cr.describe_tanner_breast_stage(stage).startswith(f'B{stage}:')
        COUNTS['describe_tanner_breast_stage'] += 1
    musa_keys = ('myometrial_cysts', 'hyperechogenic_islands', 'subendometrial_lines_or_buds', 'globular_uterus',
                 'asymmetrical_thickening', 'fan_shaped_shadowing', 'translesional_vascularity',
                 'irregular_junctional_zone', 'interrupted_junctional_zone')
    for values in product((False, True, None), repeat=9):
        direct, indirect = values[:3], values[3:]
        category = ('direct_features_present' if True in direct else 'insufficient_data' if None in direct else
                    'indirect_features_only' if True in indirect else 'insufficient_data' if None in indirect else 'no_features_endorsed')
        _expect('assess_musa_features', dict(signs=dict(zip(musa_keys, values))), dict(category=category))
    for visibility, endocervical in product(('fully_visible', 'partly_visible', 'not_visible'), (False, True)):
        _expect('classify_ifcpc_transformation_zone', dict(junction_visibility=visibility, endocervical_component=endocervical),
                3 if visibility != 'fully_visible' else 2 if endocervical else 1,
                error=visibility != 'fully_visible' and not endocervical)
    for contractions, baseline, variability, decelerations in product(('white', 'amber'), ('white', 'amber', 'red'), ('white', 'amber', 'red'), ('white', 'amber', 'red')):
        colours = [contractions, baseline, variability, decelerations]
        category = 'pathological' if 'red' in colours or colours.count('amber') > 1 else 'suspicious' if 'amber' in colours else 'normal'
        _expect('classify_intrapartum_ctg', dict(contractions=contractions, baseline=baseline, variability=variability,
                                              decelerations=decelerations, in_labour=True), dict(category=category, urgent=category == 'pathological'))


def _check_mixed():
    ultrasound_keys = ['multilocular', 'solid_areas', 'bilateral', 'ascites', 'metastases']
    for values, status, ca125 in product(product((False, True), repeat=5), ('premenopausal', 'postmenopausal'), (0, 250, 1000)):
        u = [0, 1, 3, 3, 3, 3][sum(values)]
        expected = u * (1 if status == 'premenopausal' else 3) * ca125
        _expect('calculate_rmi_i', dict(zip(ultrasound_keys, values)) | dict(ca125_u_ml=ca125, menopausal_status=status), expected)
    pe_keys = ('previous_preeclampsia', 'chronic_hypertension', 'pregestational_diabetes', 'chronic_kidney_disease',
               'autoimmune_disease', 'multiple_pregnancy', 'previous_other_hypertensive_pregnancy', 'nulliparity',
               'family_history_preeclampsia', 'pregnancy_interval_over_10_years')
    for values, age, bmi in product(product((False, True), repeat=10), (39.99, 40), (34.99, 35)):
        f = dict(zip(pe_keys, values))
        high = any(f[key] for key in ('previous_preeclampsia', 'previous_other_hypertensive_pregnancy',
                                      'chronic_hypertension', 'pregestational_diabetes', 'chronic_kidney_disease', 'autoimmune_disease'))
        moderate = sum([age >= 40, bmi >= 35, f['nulliparity'], f['family_history_preeclampsia'],
                        f['multiple_pregnancy'], f['pregnancy_interval_over_10_years']])
        category = 'screening_criteria_met' if high or moderate >= 2 else 'one_moderate_factor' if moderate else 'criteria_not_met'
        _expect('assess_preeclampsia_history', dict(age_years=age, bmi_at_booking=bmi, factors=f, protocol='nice_ng133'), dict(category=category))
    # Independent source table, including each transient factor in both published versions.
    weights = {'medical_comorbidity': 3, 'family_history': 1, 'smoking': 1, 'gross_varicose_veins': 1,
               'preeclampsia': 1, 'art_ivf': 1, 'multiple_pregnancy': 1, 'prolonged_labour': 1,
               'postpartum_haemorrhage': 1, 'preterm_birth': 1, 'stillbirth': 1, 'other_surgery': 3,
               'hyperemesis': 3, 'ohss': 4, 'systemic_infection': 1, 'immobility_dehydration': 1}
    for protocol in ('ru_vte_2025', 'rcog_2026'):
        for key, points in weights.items():
            postpartum = key in ('prolonged_labour', 'postpartum_haemorrhage', 'preterm_birth', 'stillbirth')
            factors = dict.fromkeys(cr.VTE_FACTORS, False)
            factors[key] = True
            ga = 258 if key == 'preterm_birth' else 280 if postpartum else 90
            actual_points = 4 if protocol == 'rcog_2026' and key in ('other_surgery', 'systemic_infection', 'immobility_dehydration') else points
            _expect('assess_vte_risk', dict(age_years=35, bmi_at_booking=29.99, parity=1 if postpartum else 0,
                                          previous_vte='none', thrombophilia='none', delivery_mode='vaginal' if postpartum else 'undelivered',
                                          gestational_age_days=ga, phase='postpartum' if postpartum else 'antenatal', postpartum_days=1 if postpartum else None,
                                          factors=factors, protocol=protocol), dict(value=actual_points))
    for age, bmi, ga, protocol in product((35, 35.01), (29.99, 30, 39.99, 40, 49.99, 50), (195, 196), ('ru_vte_2025', 'rcog_2026')):
        expected = int(age > 35) + (0 if bmi < 30 else 1 if bmi < 40 else 4 if protocol == 'rcog_2026' and bmi >= 50 else 2)
        category = 'risk_threshold_met' if expected >= (4 if ga < 196 else 3) else 'review_from_28_weeks' if expected == 3 and ga < 196 else 'below_score_threshold'
        _expect('assess_vte_risk', dict(age_years=age, bmi_at_booking=bmi, parity=0, previous_vte='none', thrombophilia='none',
                                      delivery_mode='undelivered', gestational_age_days=ga, phase='antenatal', postpartum_days=None,
                                      factors=dict.fromkeys(cr.VTE_FACTORS, False), protocol=protocol), dict(value=expected, category=category))
    for systolic, diastolic in [(120, 80), (140, 90), (159, 109), (160, 110)]:
        for values, protein, ga in product(product((False, True), repeat=7), (None, 29.99, 30), (139, 140)):
            f = dict(zip(cr.HYPERTENSIVE_WARNING_FACTORS, values))
            urgent = systolic >= 160 or diastolic >= 110 or any(values[:5])
            positive_pcr = protein is not None and protein >= 30
            hypertension = systolic >= 140 or diastolic >= 90
            category = ('urgent_assessment' if urgent else 'preeclampsia_assessment' if hypertension and ga >= 140 and (positive_pcr or any(values)) else
                        'hypertension_assessment' if hypertension else 'clinical_assessment' if positive_pcr or any(values) else
                        'insufficient_data' if protein is None else 'no_listed_warning_trigger')
            _expect('assess_hypertensive_warning', dict(systolic_mmhg=systolic, diastolic_mmhg=diastolic,
                                                     gestational_age_days=ga, urine_pcr_mg_mmol=protein, factors=f), dict(category=category, urgent=urgent))
    for length, dilation, ga, tv, symptoms, intact in product((24.99, 25, 25.01), (None, 9.99, 10), (258, 259), (False, True), (False, True), (False, True)):
        category = ('symptomatic_obstetric_assessment' if symptoms or not intact else 'not_applicable' if not tv or ga >= 259 else
                    'size_criterion_met' if length <= 25 or (dilation is not None and dilation >= 10) else
                    'insufficient_data' if dilation is None else 'size_criteria_not_met')
        _expect('assess_cervical_insufficiency_ru', dict(cervical_length_mm=length, canal_dilation_mm=dilation,
                                                      gestational_age_days=ga, transvaginal=tv, symptoms_of_labour=symptoms, membranes_intact=intact), dict(category=category))
    for ga, length, ffn, valid, symptomatic, intact, singleton in product((209, 210, 258, 259), (None, 14.99, 15, 15.01), (None, 50, 50.01), (False, True), (False, True), (False, True), (False, True)):
        duplicate = length is not None and ffn is not None
        category = ('not_applicable' if not singleton or not symptomatic or ga >= 259 else 'ruptured_membranes_assessment' if not intact else
                    'clinical_assessment_without_test_exclusion' if ga < 210 else 'insufficient_data' if not valid or (length is None and ffn is None) else
                    'preterm_labour_test_criterion_met' if (length is not None and length <= 15) or (ffn is not None and ffn > 50) else 'test_suggests_labour_unlikely')
        _expect('assess_suspected_preterm_labour_nice', dict(gestational_age_days=ga, cervical_length_mm=length, fetal_fibronectin_ng_ml=ffn,
                                                          test_quality_valid=valid, symptomatic=symptomatic, membranes_intact=intact,
                                                          singleton_pregnancy=singleton), dict(category=category), error=duplicate)
    for efw, ac, doppler, deceleration in product((None, 2.99, 3, 9.99, 10, 100), (None, 2.99, 3, 9.99, 10, 100), (None, False, True), (None, False, True)):
        observed = [value for value in (efw, ac) if value is not None]
        small = any(value < 10 for value in observed)
        positive = any(value < 3 for value in observed) or (small and doppler is True) or deceleration is True
        category = 'fgr_criterion_met' if positive else 'insufficient_data' if None in (efw, ac, doppler, deceleration) else 'small_for_gestational_age_criteria' if small else 'no_listed_growth_trigger'
        _expect('assess_fetal_growth_ru', dict(efw_centile=efw, abdominal_circumference_centile=ac, abnormal_doppler=doppler,
                                             growth_deceleration=deceleration, reference_standard='Synthetic audit v1'), dict(category=category))
    for loss, hr, sbp, dbp, hours, mode, unstable, protocol in product((299.99, 300, 499.99, 500, 999.99, 1000), (100, 100.01), (99.99, 100, 110), (59.99, 60), (24, 24.01, 1008), ('vaginal', 'caesarean'), (False, True), ('who_2025', 'ru_2025')):
        abnormal = hr > 100 or hr > sbp or sbp < 100 or dbp < 60
        applicable = hours <= 24 or protocol == 'ru_2025'
        threshold = (loss >= 500 or (loss >= 300 and abnormal)) if protocol == 'who_2025' else loss >= (500 if mode == 'vaginal' else 1000)
        urgent = unstable or (applicable and threshold)
        category = 'urgent_assessment' if urgent else 'outside_rule_window' if not applicable else 'listed_thresholds_not_met'
        _expect('assess_postpartum_haemorrhage', dict(measured_blood_loss_ml=loss, heart_rate_bpm=hr, systolic_mmhg=sbp,
                                                   diastolic_mmhg=dbp, hours_after_birth=hours, delivery_mode=mode,
                                                   haemodynamic_instability=unstable, protocol=protocol), dict(category=category, urgent=urgent))


def _executable_lines(code):
    lines = {line for _, line in dis.findlinestarts(code) if line is not None and line > code.co_firstlineno}
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            lines.update(line for _, line in dis.findlinestarts(constant) if line is not None)
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exhaustive-epds', action='store_true')
    args = parser.parse_args()
    started = datetime.now(timezone.utc)
    sys.settrace(_trace)
    for row in TOOL_INDEX:
        for case in json.loads((BASE / row['path'] / 'test_cases.json').read_text())['cases']:
            _check_case(getattr(cr, row['id']), case)
            COUNTS[row['id']] += 1
    forms = _check_forms()
    print('Поля и формы проверены:', forms, flush=True)
    _check_questionnaires(args.exhaustive_epds)
    print('Анкеты и EPDS проверены:', sum(COUNTS.values()), flush=True)
    _check_objective()
    print('Объективные показатели проверены:', sum(COUNTS.values()), flush=True)
    _check_mixed()
    sys.settrace(None)
    assert set(COUNTS) == {row['id'] for row in TOOL_INDEX}
    coverage = {}
    for row in TOOL_INDEX:
        function = getattr(cr, row['id'])
        executable = _executable_lines(function.__code__)
        seen = SEEN[row['id']] & executable
        coverage[row['id']] = dict(executable_lines=len(executable), executed_lines=len(seen),
                                   unexecuted_lines=sorted(executable - seen),
                                   percent=round(100 * len(seen) / len(executable), 2))
    tracked = [p for p in BASE.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(tracked)}
    report = dict(schema_version='1.0', started_at_utc=started.isoformat(), finished_at_utc=datetime.now(timezone.utc).isoformat(),
                  passed=True, tool_count=40, form_count=53, exhaustive_epds=args.exhaustive_epds,
                  reference_checks_by_function=dict(sorted(COUNTS.items())), total_reference_checks=sum(COUNTS.values()),
                  form_checks=forms, line_coverage_not_branch_coverage=coverage, code_sha256=hashes,
                  tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  independent_clinical_validation=False, patient_data_used=False,
                  limitations_ru=['Перебор проверяет выбранные программные контракты, а не клиническую эффективность.',
                                  'Для непрерывных областей используются сетки и границы, не перебор всех float.',
                                  'Строковое покрытие не является веточным и не доказывает полноту медицинского алгоритма.'])
    output = ROOT / 'research/reports/clinical_deep_audit_checks_2026_11_03.json'
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(passed=True, reference_checks=report['total_reference_checks'], form_checks=forms,
                          report=str(output)), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
