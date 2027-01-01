"""Run by test_completion under the isolated, installed 1.0.0 interpreter."""

from __future__ import annotations

from dataclasses import asdict
from functools import partial
from importlib.metadata import distribution
import json
from pathlib import Path
import sys
from typing import TYPE_CHECKING
from typing import Any

import terminology_semantic_index as package
from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.fusion import MODES
from terminology_semantic_index.opensearch_store import OpenSearchStore
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.results import Page
from terminology_semantic_index.results import Readiness
from terminology_semantic_index.results import RecordSnapshot
from terminology_semantic_index.sqlite_store import SqliteStore

if TYPE_CHECKING:
    from terminology_semantic_index.store import Store


def only_adds(old: dict[str, Any], new: dict[str, Any], extra: set[str]) -> None:
    assert new.keys() - old.keys() == extra
    assert {key: new[key] for key in old} == old


def compare_hits(old: list[dict[str, Any]], new: list[dict[str, Any]]) -> None:
    for given, expected in zip(old, new, strict=True):
        only_adds(given, expected, {'matched_text'})


def read_new_answers(documents: dict[str, Any]) -> None:
    new = documents['page']
    old: dict[str, Any] = Page.from_dict(new).to_dict()
    compare_hits(old.pop('hits'), new.pop('hits'))
    only_adds(old, new, {'word_match', 'words_searched'})
    assert Readiness.from_dict(documents['readiness']).to_dict() == documents['readiness']
    assert RecordSnapshot.from_dict(documents['snapshot']).to_dict() == documents['snapshot']


def run(asked: dict[str, Any]) -> str:
    dist = distribution('terminology-semantic-index')
    installed = Path(str(dist.locate_file('terminology_semantic_index/__init__.py'))).resolve()
    assert Path(package.__file__).resolve() == installed
    assert installed.is_relative_to(Path(sys.prefix).resolve())
    assert package.__version__ == dist.version == '1.0.0'
    # Allow only the transport helpers and dependencies from the test environment;
    # the old package and its imports have already been established above.
    sys.path.extend((str(Path(__file__).parent), asked['driver_path']))
    location = asked['location']
    store: Store
    if asked['kind'] == 'postgres':
        from postgres_client import connect

        store = PostgresStore(partial(connect, asked['address']), location, role=asked['role'])
    elif asked['kind'] == 'opensearch':
        from opensearch_client import send

        store = OpenSearchStore(partial(send, asked['address']), location)
        store.compact(asked['first'])
    else:
        store = SqliteStore(Path(location))
    index = SemanticIndex(store, HashingEmbeddingProvider(128))
    first, second = asked['first'], asked['second']
    ready = index.verify_active()
    assert ready.manifest.build_id == first and ready.modes == MODES
    assert asdict(store.counts(first)) == asked['counts']
    for mode, (total, hits) in zip(MODES, asked['expected'], strict=True):
        page = index.search_page('alpha', mode=mode)
        assert page.total == total
        compare_hits([hit.to_dict() for hit in page.hits], hits)
    if 'new_json' in asked:
        read_new_answers(asked['new_json'])
    index.discard_build(asked['removal'])
    assert not index.activate(second).pending
    assert index.verify_active().manifest.build_id == second
    assert index.rollback(second).manifest.build_id == first
    return index.rebuild(first).build_id


if __name__ == '__main__':
    _ = sys.stdout.write(json.dumps({'old_build': run(json.load(sys.stdin))}))
