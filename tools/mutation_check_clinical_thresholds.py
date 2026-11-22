"""Проверить чувствительность ручных тестов к изменениям знаков порогов в памяти.

Исходники не редактируются. Каждый мутант — ровно один изменённый знак сравнения;
он проверяется теми же вручную заданными случаями, что и исходная функция.
Выживший мутант — повод изучить пробел, а не автоматическое доказательство ошибки.
"""
from __future__ import annotations

import ast
from copy import deepcopy
from datetime import datetime, timezone
from importlib import import_module
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.clinical_rules.common.case_checks import _check_case

_SWAPS = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt,
          ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}


def main() -> None:
    base = ROOT / 'src/clinical_rules'
    catalog = json.loads((base / 'clinical/index.json').read_text())['tools']
    results = []
    input_hashes = {}
    for tool in catalog:
        path = base / tool['path'] / 'function.py'
        for input_path in (path, path.with_name('test_cases.json')):
            input_hashes[str(input_path.relative_to(ROOT))] = hashlib.sha256(input_path.read_bytes()).hexdigest()
        source = ast.parse(path.read_text())
        comparisons = [node for node in ast.walk(source) if isinstance(node, ast.Compare)]
        cases = json.loads(path.with_name('test_cases.json').read_text())['cases']
        module_name, name = tool['function'].rsplit('.', 1)
        module = import_module(module_name)
        for case in cases:
            _check_case(getattr(module, name), case)
        for index, comparison in enumerate(comparisons):
            for operator_index, operator in enumerate(comparison.ops):
                kind = type(operator)
                if kind not in _SWAPS:
                    continue
                if kind in (ast.Eq, ast.NotEq) and not any(isinstance(node, ast.Constant)
                        and isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
                        for node in ast.walk(comparison)):
                    continue
                mutated_tree = deepcopy(source)
                mutated_comparison = [node for node in ast.walk(mutated_tree) if isinstance(node, ast.Compare)][index]
                mutated_comparison.ops[operator_index] = _SWAPS[kind]()
                namespace = dict(vars(module))
                exec(compile(ast.fix_missing_locations(mutated_tree), '<clinical-threshold-mutant>', 'exec'), namespace)
                mutant = namespace[name]
                killed_by = None
                for case in cases:
                    try:
                        _check_case(mutant, case)
                    except (AssertionError, TypeError, ValueError, OverflowError):
                        killed_by = case['id']
                        break
                results.append(dict(tool_id=name, line=comparison.lineno, original=ast.unparse(comparison),
                                    mutation=ast.unparse(mutated_comparison), detected=killed_by is not None,
                                    detected_by=killed_by))
    report = dict(run_at_utc=datetime.now(timezone.utc).isoformat(), source_files_modified=False,
                  input_sha256=input_hashes,
                  tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  mutants=len(results), detected=sum(row['detected'] for row in results),
                  survivors=[row for row in results if not row['detected']], results=results,
                  independent_clinical_validation=False)
    path = ROOT / 'research/reports/clinical_threshold_mutations_2026_11_03.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ('mutants', 'detected', 'survivors')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
