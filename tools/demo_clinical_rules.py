"""Небольшие примеры на вымышленных значениях; запуск из корня проекта."""

from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.clinical_rules import (
    VTE_FACTORS,
    assess_ogtt_75g,
    assess_vte_risk,
    calculate_bmi,
    calculate_epds,
    calculate_pedt,
    get_clinical_source,
)


from src.clinical_rules.reference_only import list_fomin_tools


def main() -> None:
    """Напечатать воспроизводимые результаты без сети и ML-моделей."""
    ogtt = assess_ogtt_75g(
        fasting_mmol_l=5.1,
        one_hour_mmol_l=9.0,
        two_hour_mmol_l=8.0,
        gestational_age_days=175,
        venous_plasma=True,
        preparation_valid=True,
        protocol="who_2013",
    )
    vte = assess_vte_risk(
        age_years=30,
        bmi_at_booking=50,
        parity=0,
        previous_vte="none",
        thrombophilia="none",
        delivery_mode="undelivered",
        gestational_age_days=140,
        phase="antenatal",
        postpartum_days=None,
        factors=dict.fromkeys(VTE_FACTORS, False),
        protocol="rcog_2026",
    )
    examples = {
        "synthetic_examples_only": True,
        "archived_fomin_sections": len(list_fomin_tools()),
        "bmi": calculate_bmi(weight_kg=70, height_cm=175),
        "pedt": asdict(calculate_pedt([1, 2, 2, 3, 3])),
        "epds_positive_item_10": asdict(calculate_epds([0] * 9 + [1])),
        "ogtt": asdict(ogtt),
        "vte_rcog_2026": asdict(vte),
        "ogtt_source": get_clinical_source(ogtt.source_ids[0]),
    }
    print(json.dumps(examples, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
