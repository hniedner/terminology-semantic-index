"""Run the PostgreSQL ranking and lifecycle comparisons with installed PyPI 1.0.0."""

from __future__ import annotations

from dataclasses import asdict
from functools import partial
from importlib.metadata import distribution
import json
from pathlib import Path
import random
from struct import pack
import sys
from typing import TYPE_CHECKING
from typing import Any

from terminology_semantic_index.embeddings import EmbeddingProvider

if TYPE_CHECKING:
    from collections.abc import Iterable

    from terminology_semantic_index.embeddings import Similarity
    from terminology_semantic_index.results import Page


class Written(EmbeddingProvider):
    """Vectors of 8 numbers that depend on the text alone, with shared vectors and zeros."""

    name = 'written'
    model = 'written-8'
    revision = '1'

    def __init__(self, similarity: Similarity) -> None:
        self.similarity = similarity

    def embed(self, texts: Iterable[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        if text == 'void':
            return [0.0] * 8
        if text in {'crowd', 'crowded'}:
            return [3.0] * 8
        draw = random.Random(text)  # noqa: S311 - the same vector each time
        return [draw.gauss(0, 1) for _ in range(8)]


def wire_page(page: Page) -> list[object]:
    return [
        page.total,
        [
            [
                hit.record.key,
                hit.record.source,
                hit.rank,
                hit.matched_on,
                pack('>ddd', hit.score, hit.lexical, hit.vector).hex(),
            ]
            for hit in page.hits
        ],
    ]


def run(asked: dict[str, Any]) -> dict[str, object]:
    import terminology_semantic_index as package
    from terminology_semantic_index.engine import SemanticIndex
    from terminology_semantic_index.fusion import MODES
    from terminology_semantic_index.postgres_store import PostgresStore
    from terminology_semantic_index.store import Filter

    dist = distribution('terminology-semantic-index')
    installed = Path(str(dist.locate_file('terminology_semantic_index/__init__.py'))).resolve()
    assert Path(package.__file__).resolve() == installed
    assert installed.is_relative_to(Path(sys.prefix).resolve())
    assert package.__version__ == dist.version == '1.0.0'
    sys.path.extend((str(Path(__file__).parent), asked['driver_path']))
    from postgres_client import connect

    store = PostgresStore(partial(connect, asked['address']), asked['schema'], role=asked['role'])
    index = SemanticIndex(store, Written('cosine'))
    first, second, removal = asked['first'], asked['second'], asked['removal']
    ready = index.verify_active()
    assert ready.manifest.build_id == first and ready.modes == MODES
    assert asdict(store.counts(first)) == asked['counts']
    pages = [
        wire_page(index.search_page(text, mode=mode, condition=Filter(**condition), limit=200))
        for text, condition in asked['queries']
        for mode in MODES
    ]
    index.discard_build(removal)
    assert not index.activate(second).pending
    assert index.verify_active().manifest.build_id == second
    assert index.rollback(second).manifest.build_id == first
    return {'pages': pages, 'old_build': index.rebuild(first).build_id}


if __name__ == '__main__':
    _ = sys.stdout.write(json.dumps(run(json.load(sys.stdin))))
