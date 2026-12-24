"""Step 1: the pages of a release of NCIt, every text that a build embeds, the queries and the filters.

python measure/collect.py FOLDER
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import re
import sys
import time
from urllib.request import urlopen

import numpy as np

sys.path.insert(0, 'examples/ncit')
import build as example
from collect_release import RELEASE
from material import page_file, say

from terminology_semantic_index.embeddings import EmbeddingProvider
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.evaluation_sets import load_set
from terminology_semantic_index.sources import load_source, profile_of
from terminology_semantic_index.sqlite_store import SqliteStore

HPO = 'https://github.com/obophenotype/human-phenotype-ontology/releases/download/v2026-12-09/hp.obo'
QUERIES = 200


class Recorder(EmbeddingProvider):
    """Keeps the texts, and gives a vector that means nothing."""

    name, model, revision = 'recorder', 'none', '1'

    def __init__(self) -> None:
        self.texts: set[str] = set()

    def embed(self, texts):
        texts = list(texts)
        self.texts.update(texts)
        return np.ones((len(texts), 1), np.float32)


def fetch(address: str) -> bytes:
    path = page_file(folder, address)
    for wait in (2, 10, 30, 60, None):
        if path.exists():
            return path.read_bytes()
        try:
            content = example.fetch(address)
            path.write_bytes(content)
        except OSError:
            if wait is None:
                raise
            time.sleep(wait)
    return path.read_bytes()


def lay_phrases() -> list[str]:
    """Synonyms for laypeople out of the Human Phenotype Ontology, unchanged, drawn with a fixed seed."""
    with urlopen(HPO, timeout=60) as answer:
        text = answer.read().decode()
    found = sorted(set(re.findall(r'^synonym: "([^"\\]+)" EXACT layperson', text, re.MULTILINE)))
    return random.Random(52).sample(found, QUERIES)


def shares(records: list, wanted: float) -> tuple[list[str], float]:
    """Semantic types, drawn with a fixed seed, that together keep about this share of the records."""
    holders: dict[str, set[int]] = {}
    for number, record in enumerate(records):
        for value in record.attributes.get('semantic_type', ()):
            holders.setdefault(value, set()).add(number)
    names, chosen, kept = sorted(holders), [], set()
    random.Random(52).shuffle(names)
    for name in names:
        if len(kept | holders[name]) <= wanted * 1.1 * len(records):
            chosen.append(name)
            kept |= holders[name]
    return sorted(chosen), len(kept) / len(records)


folder = Path(sys.argv[1])
(folder / 'pages').mkdir(parents=True, exist_ok=True)
source = load_source(example.SOURCE)
start = time.perf_counter()
first = json.loads(fetch(source.pages.address.format(release=RELEASE.version, size=1000, offset=0)))
with ThreadPoolExecutor(4) as pool:
    addresses = [source.pages.address.format(release=RELEASE.version, size=1000, offset=n) for n in range(0, first['total'], 1000)]
    for _ in pool.map(fetch, addresses):
        pass
print('pages', len(addresses), round(time.perf_counter() - start), 's', flush=True)

recorder = Recorder()
with source.read_pages(RELEASE, fetch) as pages:
    records = list(pages)
index = SemanticIndex(SqliteStore(folder / 'recorder.sqlite3'), recorder)
manifest = index.build(records, [RELEASE], profile_of([source]))
for left in folder.glob('recorder.sqlite3*'):
    left.unlink()

judged = load_set(Path('examples/ncit/ncit-26.11e.json'))
asked = [one.query for one in judged.judgments]
queries = lay_phrases()
texts = sorted(recorder.texts | set(queries) | set(asked), key=lambda text: (len(text), text))
(folder / 'texts.json').write_text(json.dumps(texts))
status = Counter(value for one in records for value in one.attributes.get('status', ()))
half, tenth = shares(records, 0.5), shares(records, 0.1)
usual = status.most_common(1)[0][0]
filters = {
    'none': {'any_of': {}, 'share': 1.0},
    'status': {'any_of': {'status': [usual]}, 'share': status[usual] / len(records)},
    'half': {'any_of': {'semantic_type': half[0]}, 'share': half[1]},
    'tenth': {'any_of': {'semantic_type': tenth[0]}, 'share': tenth[1]},
}
(folder / 'queries.json').write_text(json.dumps({'queries': queries, 'filters': filters}))
say(step='collect', records=len(records), fields=manifest.counts.fields, texts=len(texts), status=dict(status.most_common(5)),
    shares={name: round(one['share'], 4) for name, one in filters.items()})
