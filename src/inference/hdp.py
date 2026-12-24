"""Research-only CDC forecast of recorded gestational hypertension or eclampsia.

The training label is a birth-record proxy among singleton live births with
no recorded chronic hypertension. It has no onset date or prediction horizon.
Age at the due date approximates the age at delivery in the source records.
"""

from math import isclose
from numbers import Real

from src.inference.cdc_weights import load_catboost


INPUT_CONTRACT_VERSION = "hdp-history-v1"
MODEL_VERSION = "cdc-hdp-catboost-2023-08d1effab5f7"
FEATURES = (
    "mager", "bmi", "prior_live_birth_count_cat", "priorterm",
    "rf_pdiab", "rf_ppterm", "rf_cesar",
    "bmi_missing", "prior_live_birth_count_missing", "priorterm_missing",
)
BOOLEAN_FIELDS = (
    "previous_preterm_birth", "chronic_hypertension", "preexisting_diabetes",
    "previous_cesarean", "pregnancy_ongoing", "singleton_confirmed", "dating_confirmed",
)
# Source domains from src.data.preeclampsia_cdc.clean_frame. The live-birth
# count combines PRIORLIVE and PRIORDEAD, each with a source range of 0–30.
SOURCE_RANGES = {
    "age_at_due_date_years": (10, 55),
    "prepregnancy_bmi": (13, 69.9),
    "previous_live_births": (0, 60),
    "previous_terminations": (0, 30),
}
# Conservative shared CDC serving policy from preterm_woman, not measured
# HDP cohort extrema. CDC ages 12 and 50 are pooled endpoint categories.
SERVING_RANGES = {
    "age_at_due_date_years": (13, 49),
    "prepregnancy_bmi": (13, 69.8),
    "previous_live_births": (0, 22),
    "previous_terminations": (0, 28),
}
REQUIRED = (*SOURCE_RANGES, *BOOLEAN_FIELDS)


def _failure(status: str, reason: str) -> dict:
    return {"input_contract_version": INPUT_CONTRACT_VERSION, "status": status, "reasons": [reason]}


def _validate(snapshot: dict) -> dict | None:
    if not isinstance(snapshot, dict) or set(snapshot).difference(REQUIRED):
        return _failure("OUT_OF_SCOPE", "Неверный формат или лишние поля анкеты.")
    if missing := [key for key in REQUIRED if snapshot.get(key) is None]:
        return _failure("INSUFFICIENT_DATA", "Не заполнены обязательные поля " + ", ".join(missing))
    for key in BOOLEAN_FIELDS:
        if type(snapshot[key]) is not bool:
            return _failure("OUT_OF_SCOPE", f"Поле {key} требует однозначного ответа да или нет.")
    if not snapshot["pregnancy_ongoing"] or not snapshot["singleton_confirmed"]:
        return _failure("OUT_OF_SCOPE", "Требуется продолжающаяся одноплодная беременность.")
    if snapshot["chronic_hypertension"]:
        return _failure("OUT_OF_SCOPE", "Модель неприменима при хронической гипертензии.")
    if not snapshot["dating_confirmed"]:
        return _failure("INSUFFICIENT_DATA", "Датировка беременности не подтверждена.")
    for key, (low, high) in SOURCE_RANGES.items():
        value = snapshot[key]
        if type(value) not in (int, float) or not low <= value <= high:
            return _failure("OUT_OF_SCOPE", f"Недопустимое значение поля {key}.")
        if key != "prepregnancy_bmi" and int(value) != value:
            return _failure("OUT_OF_SCOPE", f"Поле {key} должно содержать целое число.")
    for key, (low, high) in SERVING_RANGES.items():
        # Allow round-off when the upper BMI boundary came from float32.
        if not low <= snapshot[key] <= high + (1e-4 if key == "prepregnancy_bmi" else 0):
            return _failure("OOD", f"Значение поля {key} вне диапазона применения модели.")
    if snapshot["previous_live_births"] == 0 and snapshot["previous_preterm_birth"]:
        return _failure("OOD", "Уточните число живорождений при указанных преждевременных родах.")
    return None


def _feature_row(snapshot: dict) -> list:
    # Complete histories only. All three missingness masks must therefore be
    # zero. Preserve prior cesarean even when there were no live births.
    return [
        int(snapshot["age_at_due_date_years"]), snapshot["prepregnancy_bmi"],
        min(int(snapshot["previous_live_births"]), 3), int(snapshot["previous_terminations"]),
        int(snapshot["preexisting_diabetes"]), int(snapshot["previous_preterm_birth"]),
        int(snapshot["previous_cesarean"]), 0, 0, 0,
    ]


def predict_hdp(snapshot: dict) -> dict:
    """Score one complete history without using current symptoms or outcomes."""
    if failure := _validate(snapshot):
        return failure
    try:
        model = load_catboost("hdp")
        if tuple(model.feature_names_) != FEATURES or tuple(model.classes_) != (0, 1):
            return _failure("MODEL_UNAVAILABLE", "Порядок признаков или классов модели не совпадает с контрактом.")
    except Exception:
        return _failure("MODEL_UNAVAILABLE", "Не удалось загрузить и проверить модель.")
    try:
        (pair,) = model.predict_proba([_feature_row(snapshot)], thread_count=1)
        negative, positive = pair
        if (any(isinstance(p, bool) or not isinstance(p, Real) or not 0 <= p <= 1
                for p in (negative, positive))
                or not isclose(negative + positive, 1.0, abs_tol=1e-6)):
            return _failure("MODEL_ERROR", "Модель вернула некорректные вероятности.")
        return {
            "input_contract_version": INPUT_CONTRACT_VERSION,
            "status": "OK",
            "model_version": MODEL_VERSION,
            "probabilities": {"hdp_recorded": float(positive)},
            "reasons": [],
        }
    except Exception:
        return _failure("MODEL_ERROR", "Ошибка вычисления вероятности моделью.")
