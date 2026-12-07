"""Build plotting data for Fig. 3 from the retained binary decisions (no model calls).

Usage: python3 make_figure_data.py   (run from manuscript/figures)
Reads ../../evidence/grades.csv and writes paired_diff_external.dat.
"""
import csv
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader((HERE / '../../evidence/grades.csv').open()))
by_case = {}
for r in rows:
    by_case.setdefault(r['id'], {})[r['arm']] = r
assert len(by_case) == 114

diffs = sorted(100 * (float(v['emo']['hb']) - float(v['base']['hb'])) for v in by_case.values())
with (HERE / 'paired_diff_external.dat').open('w') as f:
    f.write('rank diff pos neg\n')
    for i, d in enumerate(diffs, 1):
        pos = f'{d:.4f}' if d > 0 else 'nan'
        neg = f'{d:.4f}' if d < 0 else 'nan'
        f.write(f'{i} {d:.4f} {pos} {neg}\n')

def comp(arm, col):
    return mean(100 * int(v[arm][col]) / int(v[arm]['denominator']) for v in by_case.values())

summary = {
    'higher_tied_lower': (sum(d > 0 for d in diffs), sum(d == 0 for d in diffs), sum(d < 0 for d in diffs)),
    'mean_diff_pp': mean(diffs),
    'rewarded': (comp('emo', 'positive'), comp('base', 'positive')),
    'penalty': (comp('emo', 'penalty'), comp('base', 'penalty')),
}
print(summary)
