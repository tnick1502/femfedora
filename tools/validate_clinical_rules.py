"""Запуск проверок с сохранением результата и SHA-256 проверенного кода.

По умолчанию проверяется новый модуль. --all-unit запускает все unit-тесты проекта.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import inspect
import json
from pathlib import Path
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import clinical_rules


def code_checksums() -> dict[str, str]:
    """Зафиксировать реализацию, реестры, документацию API и новые проверки."""
    paths = [path for path in (ROOT / "src/clinical_rules").rglob("*")
             if path.is_file() and path.suffix in
             (".py", ".json", ".md", ".yaml", ".yml", ".txt", ".svg", ".png", ".pdf", ".html")]
    paths += list((ROOT / "tests/unit/clinical_rules").rglob("test_*.py"))
    paths += [ROOT / "tools" / filename for filename in
              ("download_clinical_sources.py", "demo_clinical_rules.py", "demo_clinical_forms.py",
               "deep_audit_clinical_rules.py", "mutation_check_clinical_thresholds.py",
               "validate_clinical_rules.py")]
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(paths)}


def main() -> None:
    """Выполнить проверки и записать отдельный машиночитаемый протокол."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-unit", action="store_true")
    args = parser.parse_args()
    temporary = ROOT / "tmp/clinical_rules"
    temporary.mkdir(parents=True, exist_ok=True)
    junit_path = temporary / "unit_tests.xml"
    junit_path.unlink(missing_ok=True)
    targets = ["tests/unit"] if args.all_unit else ["tests/unit/clinical_rules"]
    before = code_checksums()
    result = subprocess.run([sys.executable, "-m", "pytest", *targets, "-q", f"--junitxml={junit_path}"],
                            cwd=ROOT, capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    after = code_checksums()
    suites = ET.parse(junit_path).getroot().findall("testsuite") if junit_path.exists() else []
    counts = {key: sum(int(suite.get(key, "0")) for suite in suites)
              for key in ("tests", "failures", "errors", "skipped")}
    manifest_path = ROOT / "research/sources/clinical_rules/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    public_functions = sorted(name for name, value in vars(clinical_rules).items()
                              if inspect.isfunction(value) and value.__module__.startswith("src.clinical_rules"))
    tool_catalog = json.loads((ROOT / "src/clinical_rules/clinical/index.json").read_text())
    receipt = {
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_snapshot_local_date": "2026-11-03",
        "python": platform.python_version(),
        "targets": targets,
        "exit_code": result.returncode,
        "counts": counts,
        "code_unchanged_during_validation": before == after,
        "implementation_checks_passed": result.returncode == 0 and before == after,
        "independent_clinical_validation_completed": False,
        "evidence_audit": "src/clinical_rules/evidence/clinical_audit.json",
        "evidence_audit_is_clinical_approval": False,
        "russian_guideline_selection": "src/clinical_rules/evidence/russian_guidelines.json",
        "forms_index": "src/clinical_rules/forms/index.json",
        "tool_catalog": "src/clinical_rules/clinical/index.json",
        "tool_count": tool_catalog["tool_count"],
        "manual_tool_test_case_count": sum(tool["case_count"] for tool in tool_catalog["tools"]),
        "deep_source_audit": "src/clinical_rules/evidence/deep_audit.json",
        "deep_checks_report": "research/reports/clinical_deep_audit_checks_2026_11_03.json",
        "public_functions": public_functions,
        "code_sha256": after,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "sources_downloaded": sum(row["status"] == "downloaded" for row in manifest),
        "source_download_failures": [row["url"] for row in manifest if row["status"] != "downloaded"],
        "pytest_output": result.stdout,
    }
    path = ROOT / "research/reports/clinical_rules_validation_2026_11_03.json"
    path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    print("Протокол:", path.relative_to(ROOT))
    if result.returncode or before != after:
        raise SystemExit(result.returncode or 1)


if __name__ == "__main__":
    main()
