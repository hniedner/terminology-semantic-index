"""The twelve questions of the NCIt example, on one release, with the old and the new default weights.

python measure/example_floors.py RELEASE DATE FOLDER VECTORS

FOLDER and VECTORS are those of 26.11e. A text without a vector there is embedded here with the same model.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np
from sentence_transformers import SentenceTransformer

sys.path.insert(0, 'examples/ncit')
import build as example
from material import LONGEST, MODEL, REVISION, Prepared, check, key, page_file, say

from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.evaluation_sets import read_set
from terminology_semantic_index.fusion import Ranking
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.sources import load_source, profile_of
from terminology_semantic_index.sqlite_store import SqliteStore

version, date, folder, vectors = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])


class Completed(Prepared):
    """The prepared vectors, and the model for every other text."""

    embedded = 0

    def __init__(self) -> None:
        super().__init__(vectors)
        self.encoder = SentenceTransformer(MODEL, revision=REVISION, device='cpu')
        self.encoder.max_seq_length = LONGEST

    def embed(self, texts):
        texts = list(texts)
        wanted = np.array([key(text) for text in texts], np.uint64)
        at = np.minimum(np.searchsorted(self.hashes, wanted), len(self.hashes) - 1)
        there = self.hashes[at] == wanted
        out = np.empty((len(texts), 768), np.float32)
        if there.any():
            out[there] = super().embed([text for text, held in zip(texts, there, strict=True) if held])
        if not there.all():
            new = [text for text, held in zip(texts, there, strict=True) if not held]
            Completed.embedded += len(new)
            out[~there] = self.encoder.encode(new, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        return out


def fetch(address: str) -> bytes:
    path = page_file(folder, address)
    for wait in (2, 10, 30, 60, None):
        if path.exists():
            break
        try:
            path.write_bytes(example.fetch(address))
        except OSError:
            if wait is None:
                raise
            time.sleep(wait)
    return path.read_bytes()


check(folder, vectors)
source, release = load_source(example.SOURCE), SourceRelease('ncit', version, date)
address = source.pages.address
total = json.loads(fetch(address.format(release=version, size=1000, offset=0)))['total']
with ThreadPoolExecutor(4) as pool:
    list(pool.map(fetch, [address.format(release=version, size=1000, offset=at) for at in range(0, total, 1000)]))
provider, store = Completed(), SqliteStore(Path('floors.sqlite3'))
start = time.perf_counter()
with source.read_pages(release, fetch) as records:
    manifest = SemanticIndex(store, provider).build(records, [release], profile_of([source]))
say(step='build', release=version, records=manifest.counts.records, fields=manifest.counts.fields,
    embedded=Completed.embedded, seconds=round(time.perf_counter() - start))
stated = json.loads(Path(f'examples/ncit/ncit-{version}.json').read_text())
for words, vector in ((0.55, 0.45), (0.3, 0.7)):
    index = SemanticIndex(store, provider, ranking=Ranking(lexical_weight=words, vector_weight=vector))
    # Measured only: a test set has no floors to reach and admits nothing.
    floors = {mode: {'hit_at_5': 0, 'mrr_at_10': 0} for mode in ('vector', 'hybrid')}
    judged = stated | index.evaluation_binding(manifest.build_id) | {'test_only': True, 'floors': floors}
    report = index.evaluate(manifest.build_id, read_set(json.dumps(judged).encode()))
    say(step='evaluate', release=version, words=words, report=report)
