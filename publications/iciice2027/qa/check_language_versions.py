"""Check translation invariants. These are consistency checks, not an AI detector."""
import collections
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANUSCRIPT = HERE.parent / 'manuscript'

def body(text):
    return text.split(r'\begin{abstract}', 1)[1].split(r'\bibliographystyle', 1)[0]

def prose_numbers(text):
    text = body(text)
    # The edit made the old verbal interval explicit; these forms are equivalent.
    text = text.replace('zero to one', '0;1').replace('[0,1]', '[0;1]')
    # TikZ layout dimensions are formatting, not research values.
    text = re.sub(r'\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}', '', text, flags=re.S)
    text = re.sub(r'\\setlength\{[^}]+\}\{[^}]+\}', '', text)
    text = re.sub(r'\\addlinespace\[[^]]+\]', '', text)
    text = text.replace(r'\,', '').replace('{,}', ',').replace('--', ' to ')
    text = re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))', '', text)
    text = re.sub(r'(?<=\d),(?=\d)', '.', text)
    return collections.Counter(re.findall(r'[+-]?\d+(?:\.\d+)*', text))

def cites(text):
    return re.findall(r'\\cite(?:\[[^]]*\])?\{([^}]+)\}', text)

en = (MANUSCRIPT / 'paper.tex').read_text()
ru = (MANUSCRIPT / 'paper_ru.tex').read_text()
latest_baseline = HERE / 'disclosure_revision' / 'before' / 'manuscript' / 'paper.tex'
baseline = latest_baseline if latest_baseline.exists() else HERE / 'authors_revision' / 'before' / 'paper.tex'
before = baseline.read_text()
assert prose_numbers(en) == prose_numbers(ru), 'EN/RU numeric values or counts differ'
assert prose_numbers(en) == prose_numbers(before), 'The current revision altered a numeric value'
assert cites(en) == cites(ru), 'EN/RU citation keys or order differ'
expected_cites = cites(before) if baseline == latest_baseline else cites(before) + ['healthbench,psych']
assert cites(en) == expected_cites, 'Unexpected citation changes'
for env in ['equation', 'table', 'figure', 'figure*', 'tabular*']:
    assert en.count(r'\begin{' + env + '}') == ru.count(r'\begin{' + env + '}') == before.count(r'\begin{' + env + '}')
for command in ['section', 'subsection']:
    pattern = r'\\' + command + r'\{'
    assert len(re.findall(pattern, en)) == len(re.findall(pattern, ru))
equation = lambda text: re.sub(r'\s', '', re.search(r'\\begin\{equation\}(.*?)\\end\{equation\}',text,re.S)[1])
assert equation(en) == equation(ru)
bib = (MANUSCRIPT / 'references.bib').read_text()
keys = re.findall(r'^@\w+\{([^,]+)', bib, re.M)
assert len(keys) == len(set(keys)) == 18
assert {k for group in cites(en) for k in group.split(',')} == set(keys)
assert bib.count('url={') == 18
assert r'\section*{AI Assistance Disclosure}' in en
assert r'\section*{Сведения об использовании ИИ}' in ru
for text, section, conclusion in [(en, 'Limitations', 'Conclusion'), (ru, 'Ограничения', 'Заключение')]:
    limit = text.split(r'\section{' + section + '}', 1)[1].split(r'\section{' + conclusion + '}', 1)[0]
    assert len([p for p in limit.strip().split('\n\n') if p.strip()]) == 3
for heading in ['Data and Code Availability', 'Ethics Statement']:
    assert r'\section*{' + heading + '}' in en
for heading in ['Доступность данных и кода', 'Этика исследования']:
    assert r'\section*{' + heading + '}' in ru
for name in ['Nikita Tishin', 'Anastasia Chuprina', 'Leonid Gelvikh', 'Alexandra Axenova']:
    assert name in en and name in ru
assert 'AI LAB LLC' in en and 'ООО «АИ ЛАБ»' in ru
for token in ['ChatGPT said', 'As an AI language model', 'TODO', '[INSERT', 'turn0search', 'turn1view']:
    assert token not in en and token not in ru
out = {
    'numeric_occurrences_in_prose': sum(prose_numbers(en).values()),
    'numeric_values_and_counts_identical_en_ru': True,
    'numeric_values_and_counts_preserved_from_baseline': True,
    'baseline': str(baseline.relative_to(HERE.parent)),
    'citation_groups_in_identical_order': len(cites(en)),
    'scientific_references': len(keys),
    'references_with_urls': 18,
    'equation_identical': True,
    'section_hierarchy_matched': True,
    'ai_disclosures_present': True,
    'limitations_paragraphs': 3,
    'data_code_and_ethics_sections_present': True,
    'all_four_authors_in_author_versions': True,
    'bibliography_sha256': hashlib.sha256(bib.encode()).hexdigest(),
    'en_source_sha256': hashlib.sha256(en.encode()).hexdigest(),
    'ru_source_sha256': hashlib.sha256(ru.encode()).hexdigest(),
    'scope': 'Deterministic consistency checks only; qualitative prose review is recorded separately.'
}
(HERE / 'language_consistency.json').write_text(json.dumps(out, indent=2)+'\n')
print(json.dumps(out, indent=2))
