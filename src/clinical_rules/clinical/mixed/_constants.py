"""Именованные признаки и веса версионированных протоколов."""

PREECLAMPSIA_HIGH_FACTORS = (
    "previous_preeclampsia", "chronic_hypertension", "pregestational_diabetes",
    "chronic_kidney_disease", "autoimmune_disease", "multiple_pregnancy",
)

PREECLAMPSIA_HISTORY_FACTORS = PREECLAMPSIA_HIGH_FACTORS + (
    "previous_other_hypertensive_pregnancy", "nulliparity", "family_history_preeclampsia",
    "pregnancy_interval_over_10_years",
)

VTE_FACTOR_WEIGHTS = {
    "medical_comorbidity": 3, "family_history": 1, "smoking": 1, "gross_varicose_veins": 1,
    "preeclampsia": 1, "art_ivf": 1, "multiple_pregnancy": 1, "prolonged_labour": 1,
    "postpartum_haemorrhage": 1, "preterm_birth": 1, "stillbirth": 1,
    "other_surgery": 3, "hyperemesis": 3, "ohss": 4,
    "systemic_infection": 1, "immobility_dehydration": 1,
}

VTE_FACTORS = tuple(VTE_FACTOR_WEIGHTS) + ("hospital_admission", "active_bleeding")

POSTPARTUM_VTE_FACTORS = ("prolonged_labour", "postpartum_haemorrhage", "preterm_birth", "stillbirth")

HYPERTENSIVE_WARNING_FACTORS = (
    "severe_headache", "visual_symptoms", "severe_epigastric_or_ruq_pain", "dyspnoea",
    "seizure", "organ_dysfunction_confirmed", "uteroplacental_dysfunction_confirmed",
)
