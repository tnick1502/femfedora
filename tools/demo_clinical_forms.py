"""Запуск формы на вымышленных данных: python tools/demo_clinical_forms.py --form calculate_epds."""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
from datetime import date
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.clinical_rules.forms import calculate_from_form, get_form, list_forms
from src.clinical_rules.forms.profiles import list_profile_forms


def main() -> None:
    """Прочитать JSON-ответы или готовый синтетический пример и выполнить расчет."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="pregnancy", help="Продуктовый профиль; all — полный архив")
    parser.add_argument("--form", default="calculate_epds", choices=[row["id"] for row in list_forms()])
    parser.add_argument("--answers", type=Path, help="JSON с answers или словарем ответов")
    args = parser.parse_args()
    if args.form not in {row["id"] for row in list_profile_forms(profile=args.profile)}:
        parser.error(f"{args.form} не входит в профиль {args.profile}")
    form = get_form(args.form)
    path = args.answers or ROOT / "src/clinical_rules" / form["example_path"]
    payload = json.loads(path.read_text(encoding="utf-8"))
    answers = payload["answers"] if "answers" in payload else payload
    result = calculate_from_form(args.form, answers)
    if is_dataclass(result):
        result = asdict(result)
    elif isinstance(result, date):
        result = result.isoformat()
    print(json.dumps({"form": args.form, "russian_guideline_profile": form["russian_guidelines"]["included"],
                      "result": result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
