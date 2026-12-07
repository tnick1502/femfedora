"""Recompute the two reported endpoints from retained decisions, without model calls."""
import csv
import hashlib
import json
import math
import random
from fractions import Fraction
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
weights = json.loads((HERE / 'weights_and_ids.json').read_text())
published = json.loads((HERE / 'scores.json').read_text())
records = list(csv.DictReader((HERE / 'grades.csv').open()))
assert len(records) == 228
indexed = {}
for row in records:
    key = row['id'], row['arm']
    assert key not in indexed
    spec = weights[row['id']]
    bits = row['bits']
    ww = spec['weights']
    assert len(bits) == len(ww) + spec['local_count']
    assert set(bits) <= {'0', '1'}
    pos = sum(w for w, b in zip(ww, bits) if w > 0 and b == '1')
    neg = sum(w for w, b in zip(ww, bits) if w < 0 and b == '1')
    denominator = sum(w for w in ww if w > 0)
    external = Fraction(pos + neg, denominator)
    local = Fraction(bits[len(ww):].count('1'), spec['local_count'])
    assert pos == int(row['positive']) and neg == int(row['penalty'])
    assert denominator == int(row['denominator'])
    assert math.isclose(float(external), float(row['hb']), abs_tol=1e-14)
    assert math.isclose(float(local), float(row['local']), abs_tol=1e-14)
    indexed[key] = external, local
assert len(weights) == 114
assert sum(len(w['weights']) for w in weights.values()) == 1485
assert sum(w['local_count'] for w in weights.values()) == 322
assert all((i, a) in indexed for i in weights for a in ('emo', 'base'))

def clip(x):
    return max(0., min(1., x))

def percentile(values, q):
    values = sorted(values)
    position = (len(values) - 1) * q
    lower = int(position)
    return values[lower] + (position-lower)*(values[min(lower+1,len(values)-1)]-values[lower])

out = {}
for endpoint, col in [('official', 0), ('russian', 1)]:
    pairs = [(float(indexed[i, 'emo'][col]), float(indexed[i, 'base'][col])) for i in weights]
    scores = [100*clip(mean(p[k] for p in pairs)) for k in (0, 1)]
    rng = random.Random(20261120)
    draws = []
    for _ in range(10000):
        chosen = rng.choices(pairs, k=len(pairs))
        draws.append(100*(clip(mean(p[0] for p in chosen))-clip(mean(p[1] for p in chosen))))
    interval = [percentile(draws, q) for q in (.025, .975)]
    expected = published['endpoints'][endpoint]
    assert all(math.isclose(x,y,abs_tol=1e-10) for x,y in zip(scores,expected['scores']))
    assert all(math.isclose(x,y,abs_tol=1e-10) for x,y in zip(interval,expected['paired_ci_pp']))
    out[endpoint] = {'n': len(pairs), 'scores': scores,
                     'difference_pp': scores[0]-scores[1], 'paired_ci_pp': interval,
                     'wins_ties_losses': [sum(a>b for a,b in pairs),sum(a==b for a,b in pairs),sum(a<b for a,b in pairs)]}
out['grades_sha256'] = hashlib.sha256((HERE / 'grades.csv').read_bytes()).hexdigest()
out['status'] = 'All 228 scores and both paired bootstrap intervals independently reproduced'
(HERE / 'verification.json').write_text(json.dumps(out, indent=2)+'\n')
print(json.dumps(out, indent=2))
