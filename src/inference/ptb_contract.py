"""Single feature order and calibration for both PTB training and serving."""
import numpy as np
from scipy.special import softmax

BASE_FEATURES = (
    "maternal_age_at_birth",
    "prepregnancy_bmi",
    "previous_live_births",
    "previous_terminations",
    "previous_preterm_birth",
    "chronic_hypertension",
    "preexisting_diabetes",
    "previous_cesarean",
    "prepregnancy_cigarettes_per_day",
)
FEATURES = BASE_FEATURES + tuple(f"{name}_missing" for name in BASE_FEATURES[1:])


def temperature_scale(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    logits = np.log(np.clip(probabilities, 1e-12, 1))
    return softmax(logits / temperature, axis=1)
