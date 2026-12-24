"""Questions for `compare` out of caDSR, NCI-GLOSS and HPO. See issue 85 for the sources and the rules.

python measure/questions.py FOLDER cadsr STATE OUT     value meanings and permissible values that carry one NCIt concept
python measure/questions.py FOLDER gloss OUT           definitions and lay terms that only NCI-GLOSS gives, two files

FOLDER is what collect.py made, STATE holds value_meanings.jsonl, permissible_values.jsonl and concept_usage.jsonl of
the caDSR export. **The files with questions out of caDSR must not be published** before NCI has said that they may be.
Only counts are printed.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, 'examples/ncit')
import build as example
from collect_release import RELEASE
from material import page, say

from terminology_semantic_index.sources import load_source
from terminology_semantic_index.words import name_key, split_words

MOST = 2000


def by_seed(text: str) -> str:
    """An order that nobody chose."""
    return hashlib.sha256(f'issue 85 {text}'.encode()).hexdigest()


def is_question(text: str) -> bool:
    words = split_words(text)
    return 2 <= len(words) <= 8 and any(len(word) >= 3 and word.isalpha() for word in words)


def lines(path: Path):
    with path.open(encoding='utf-8') as file:
        yield from map(json.loads, file)


def concepts(without: str = ''):
    """The active concepts of the build, or of one that leaves out the texts of one origin."""
    source = load_source(example.SOURCE)
    with source.read_pages(RELEASE, lambda address: page(folder, address, without)) as records:
        for record in records:
            if not set(record.attributes.get('status', ())) & {'Retired_Concept', 'Obsolete_Concept'}:
                yield record


def cadsr(state: Path) -> list[tuple[str, str, str]]:
    used = defaultdict(set)
    for row in lines(state / 'concept_usage.jsonl'):
        if row['role'] == 'value meaning':
            used[tuple(row['item'])].add((row['code'], row['ncit']))
    code_of = {key: next(iter(found))[0] for key, found in used.items() if len(found) == 1 and next(iter(found))[1]}
    found = []
    for row in lines(state / 'value_meanings.jsonl'):
        code = code_of.get((row['VMPUBLICID'], row['VMVERSION']))
        if code and row.get('VALUEMEANING'):
            found.append((row['VALUEMEANING'], code, 'value meaning'))
    for row in lines(state / 'permissible_values.jsonl'):
        code = code_of.get((row.get('VMPUBLICID'), row.get('VMVERSION')))
        if code and row['VALIDVALUE']:
            found.append((row['VALIDVALUE'], code, 'permissible value'))
    return found


def gloss(records) -> list[tuple[str, str, str]]:
    """What only NCI-GLOSS says: definitions that hold no name of their concept, and names. For a build without them."""
    found = []
    for record in records:
        raw = record.payload
        other = {name_key(one['name']) for one in raw.get('synonyms', ()) if one.get('source') != 'NCI-GLOSS'}
        mine = {one['name'] for one in raw.get('synonyms', ()) if one.get('source') == 'NCI-GLOSS'}
        found += [(name, record.key, 'lay term') for name in mine if name_key(name) not in other]
        held = [split_words(name) for name in other if len(name) > 2]
        for one in raw.get('definitions', ()):
            words = split_words(one['definition'])
            if one.get('source') == 'NCI-GLOSS' and 5 <= len(words) <= 40 and not any(holds(words, name) for name in held):
                found.append((one['definition'], record.key, 'definition'))
    return found


def holds(words: tuple[str, ...], name: tuple[str, ...]) -> bool:
    return any(words[at : at + len(name)] == name for at in range(len(words) - len(name) + 1)) if name else False


def chosen(pairs: list[tuple[str, str, str]], names: dict[str, set[str]], active: set[str]) -> list[tuple[str, str, str]]:
    """New texts of active concepts, one for each concept and none twice, in an order by seed."""
    counted = defaultdict(set)
    for text, code, _ in pairs:
        counted[name_key(text)].add(code)
    kept, seen, texts = [], set(), set()
    left = {'not a question': 0, 'not active': 0, 'a name': 0, 'several concepts': 0}
    for text, code, category in sorted(set(pairs), key=lambda pair: by_seed('\0'.join(pair))):
        key = name_key(text)
        reason = (
            'not active' if code not in active
            else 'not a question' if category != 'definition' and not is_question(text)
            else 'a name' if key in names
            else 'several concepts' if len(counted[key]) > 1
            else None
        )
        if reason:
            left[reason] += 1
        elif code not in seen and key not in texts:
            seen.add(code)
            texts.add(key)
            kept.append((text.strip(), code, category))
    say(step='questions', pairs=len(set(pairs)), left_out=left, concepts=len(kept))
    return kept


def write(out: Path, version: str, source: str, kept: list[tuple[str, str, str]]) -> None:
    queries = [{'query': text, 'category': category, 'expected': [code]} for text, code, category in kept]
    out.write_text(json.dumps({'format': 1, 'version': version, 'sources': [source], 'queries': queries}))
    say(step='questions', kind=version, asked=len(queries), digest=hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == '__main__':
    folder, kind = Path(sys.argv[1]), sys.argv[2]
    names: dict[str, set[str]] = defaultdict(set)
    active: set[str] = set()
    records = list(concepts(without='NCI-GLOSS' if kind == 'gloss' else ''))
    for one in records:
        active.add(one.key)
        for _, text in one.fields:
            names[name_key(text)].add(one.key)
    if kind == 'gloss':
        whole = list(concepts())
        # Definitions and lay terms apart, because one concept often has both.
        pairs = gloss(whole)
        kept = [
            pair
            for wanted in ('definition', 'lay term')
            for pair in chosen([pair for pair in pairs if pair[2] == wanted], names, active)
        ]
    else:
        kept = chosen(cadsr(Path(sys.argv[3])), names, active)[:MOST]
    out = Path(sys.argv[-1])
    if kind == 'gloss':  # two files, because they are two results
        for name, category in (('definition', 'definition'), ('lay', 'lay term')):
            write(out.with_name(f'{out.stem}-{name}.json'), f'gloss-{name}-ncit-26.11e', 'ncit',
                  [one for one in kept if one[2] == category])
    else:
        write(out, f'{kind}-ncit-26.11e', 'ncit', kept)
