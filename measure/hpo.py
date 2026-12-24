"""The other terminology of issue 85: HPO without its lay phrases, and the lay phrases as questions.

python measure/hpo.py texts hp.obo FOLDER          records.jsonl, texts.json and questions.json
python measure/hpo.py build FOLDER VECTORS         the build, as `rank_questions.py` names it
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re
import sys

from terminology_semantic_index.ingest import SourceRecord, SourceRelease
from terminology_semantic_index.profile import Profile, TextKind, TextPolicy
from terminology_semantic_index.words import name_key

VERSION = '2026-12-09'
PROFILE = Profile(
    kinds=(
        TextKind(name='name', required=True, single=True, exact=True),
        TextKind(name='synonym'),
        TextKind(name='definition'),
    ),
    policies={'hpo': TextPolicy(name='hpo-without-lay-1')},
)


def terms(path: Path):
    """The active terms with their names; a lay phrase that equals another name of its term is no question."""
    found, term = [], None
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.startswith('['):
            term = {'id': '', 'name': '', 'lay': [], 'synonyms': [], 'definitions': [], 'obsolete': False}
            if line == '[Term]':
                found.append(term)
        elif term is None:
            continue
        elif line.startswith('id: '):
            term['id'] = line[4:]
        elif line.startswith('name: '):
            term['name'] = line[6:]
        elif line.startswith('is_obsolete: true'):
            term['obsolete'] = True
        elif match := re.match(r'(synonym|def): "((?:[^"\\]|\\.)*)" ?(\w*) ?(\w*)', line):
            kind, text, scope, label = match.groups()
            text = re.sub(r'\\(.)', r'\1', text)
            lay = label == 'layperson'
            term['definitions' if kind == 'def' else 'lay' if lay and scope == 'EXACT' else 'left' if lay else 'synonyms'] = [
                *term.get('definitions' if kind == 'def' else 'lay' if lay and scope == 'EXACT' else 'left' if lay else 'synonyms', []),
                text,
            ]
    return [one for one in found if one['id'].startswith('HP:') and not one['obsolete']]


def records(folder: Path):
    for line in (folder / 'records.jsonl').read_text().splitlines():
        one = json.loads(line)
        fields = [('name', one['name']), *(('synonym', text) for text in one['synonyms']), *(('definition', text) for text in one['definitions'])]
        yield SourceRecord(one['id'], tuple(fields))


if __name__ == '__main__':
    if sys.argv[1] == 'texts':
        sys.path.insert(0, 'measure')
        from questions import chosen, write

        folder = Path(sys.argv[3])
        folder.mkdir(parents=True, exist_ok=True)
        held = terms(Path(sys.argv[2]))
        (folder / 'records.jsonl').write_text(''.join(json.dumps(one) + '\n' for one in held))
        texts = list(dict.fromkeys(text for one in records(folder) for _, text in one.fields if text.strip()))
        (folder / 'texts.json').write_text(json.dumps(texts))
        names = defaultdict(set)
        for one in records(folder):
            for _, text in one.fields:
                names[name_key(text)].add(one.key)
        kept = chosen([(text, one['id'], 'lay phrase') for one in held for text in one['lay']], names, {one['id'] for one in held})
        write(folder / 'questions.json', f'hpo-lay-{VERSION}', 'hpo', kept)
        print(len(held), 'terms', len(texts), 'texts')
    else:
        import os

        from material import Prepared, check

        from terminology_semantic_index.engine import SemanticIndex
        from terminology_semantic_index.sqlite_store import SqliteStore

        folder, vectors = Path(sys.argv[2]), Path(sys.argv[3])
        check(folder, vectors)
        name = '-'.join(one for one in ('measured', os.environ.get('SHORT', ''), 'hpo') if one)
        index = SemanticIndex(SqliteStore(Path(os.environ['STORES']) / f'{name}.sqlite3'), Prepared(vectors))
        made = index.build(records(folder), [SourceRelease('hpo', VERSION)], PROFILE, kind='sample')
        index.activate(made.build_id)
        print(made.counts, made.texts if hasattr(made, 'texts') else '')
