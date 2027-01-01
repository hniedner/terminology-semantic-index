"""The opt-in order of exact-name matches, from the public readers and deployment file."""

from __future__ import annotations

from contextlib import closing
from contextlib import contextmanager
from dataclasses import replace
import json
from typing import TYPE_CHECKING
from typing import cast

import pytest

from index_subject import PROFILE
from index_subject import SOURCE
from index_subject import VERSION
from index_subject import built
from index_subject import opened
from index_subject import record
from index_subject import served
from opensearch_subject import Server as OpenSearch
from opensearch_subject import server as opensearch_address
from postgres_client import OWNER
from postgres_subject import Server as Postgres
from postgres_subject import server as postgres_address
from terminology_semantic_index.deployment import load_deployment
from terminology_semantic_index.errors import ConfigurationError
from terminology_semantic_index.errors import IndexEvaluationError
from terminology_semantic_index.evaluation_sets import read_set
from terminology_semantic_index.fusion import MODES
from terminology_semantic_index.fusion import Ranking
from terminology_semantic_index.opensearch_store import OpenSearchStore
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.sqlite_store import SqliteStore
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import Store

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from terminology_semantic_index.engine import SemanticIndex
    from terminology_semantic_index.fusion import Mode


def preferred() -> Ranking:
    return Ranking(preferred_name_first=True)


@contextmanager
def make_store(backend: str, folder: Path) -> Iterator[Store]:
    if backend == 'sqlite':
        yield SqliteStore(folder / 'index.sqlite3')
    elif backend == 'postgres':
        with closing(Postgres(postgres_address())) as database:
            yield PostgresStore(database.connect, database.schema(), role=OWNER)
    else:
        with closing(OpenSearch(opensearch_address())) as database:
            yield OpenSearchStore(database.send, database.prefix())


class FullStore:
    """The same PostgreSQL build without the optional narrowing path."""

    def __init__(self, store: Store) -> None:
        self.store = store

    def __getattr__(self, name: str) -> object:
        if name not in vars(Store):
            raise AttributeError(name)
        return getattr(self.store, name)


@pytest.mark.parametrize('backend', ['sqlite', 'postgres', 'opensearch'])
def test_preferred_exact_names_before_paging_in_every_mode(backend: str, tmp_path: Path) -> None:
    profile = replace(PROFILE, kinds=(PROFILE.kinds[0], replace(PROFILE.kinds[1], exact=True), PROFILE.kinds[2]))
    rows = [
        record('a', 'something else', 'renal'),
        record('b', 'another name', 'Renal'),
        record('w', 'Renal', status='Retired'),
        record('y', 'renal'),
        record('z', 'Renal', 'renal'),
        record('zz', 'renal tissue'),
    ]
    condition = Filter(any_of={'status': ('Active',)})
    with make_store(backend, tmp_path) as store:
        default = opened(store)
        _ = served(default, rows, profile=profile)
        index = opened(store, ranking=preferred())
        for mode in MODES:
            _check_pages(default, index, mode, condition)
        if backend == 'postgres':
            full = opened(cast('Store', cast('object', FullStore(store))), ranking=preferred())
            for mode in ('vector', 'hybrid'):
                assert index.search_page('renal', limit=3, mode=mode, condition=condition) == full.search_page(
                    'renal', limit=3, mode=mode, condition=condition
                )


def _check_pages(default: SemanticIndex, preferred_index: SemanticIndex, mode: Mode, condition: Filter) -> None:
    ordinary = default.search_page('renal', limit=1, mode=mode, condition=condition, include_matched_text=True)
    assert [hit.record.key for hit in ordinary.hits] == ['a']
    pages = [
        preferred_index.search_page(
            'renal', limit=1, offset=offset, mode=mode, condition=condition, include_matched_text=True
        )
        for offset in range(5)
    ]
    assert [page.total for page in pages] == [ordinary.total] * len(pages)
    hits = [page.hits[0] for page in pages]
    assert [hit.record.key for hit in hits] == ['y', 'z', 'a', 'b', 'zz']
    assert [(hit.matched_on, hit.matched_text) for hit in hits[:4]] == [
        ('name', 'renal'),
        ('name', 'Renal'),
        ('synonym', 'renal'),
        ('synonym', 'Renal'),
    ]
    assert all(hit.score == 1 for hit in hits[:4])


def test_punctuation_only_exact_names_keep_the_total_before_the_last_match(tmp_path: Path) -> None:
    store = SqliteStore(tmp_path / 'punctuation.sqlite3')
    profile = replace(PROFILE, kinds=(PROFILE.kinds[0], replace(PROFILE.kinds[1], exact=True), PROFILE.kinds[2]))
    default = opened(store)
    _ = served(default, [record('a', 'other', '+++'), record('z', '+++')], profile=profile)
    before = default.search_page('+++', mode='lexical', limit=1)
    after = opened(store, ranking=preferred()).search_page('+++', mode='lexical', limit=1)
    assert before.total == after.total == 2
    assert before.hits[0].record.key == 'a' and after.hits[0].record.key == 'z'


def test_the_opt_in_identity_leaves_the_literal_default_identity_unchanged() -> None:
    assert Ranking().identity('s') == (
        '{"fusion":1,"lexical_weight":0.3,"store":"s","vector_weight":0.7,"words":"words-2"}'
    )
    assert preferred().identity('s') == (
        '{"fusion":1,"lexical_weight":0.3,"preferred_name_first":true,"store":"s","vector_weight":0.7,"words":"words-2"}'
    )


def test_the_opt_in_ranking_can_be_evaluated_and_admitted(tmp_path: Path) -> None:
    index = opened(SqliteStore(tmp_path / 'evaluated.sqlite3'), ranking=preferred())
    build = built(index, [record('target', 'Renal')], kind='production')
    with pytest.raises(IndexEvaluationError):
        _ = index.activate(build.build_id)
    rankings = ('vector', 'hybrid')
    content = {
        'format': 1,
        'version': 'trial',
        'test_only': False,
        'releases': {SOURCE: [VERSION]},
        **index.evaluation_binding(build.build_id),
        'floors': {mode: {'hit_at_5': 1, 'mrr_at_10': 1} for mode in rankings},
        'queries': [{'query': 'renal', 'expected': ['target'], 'category': 'name'}],
    }
    report = index.evaluate(build.build_id, read_set(json.dumps(content).encode()))
    assert report['passed'] is True
    assert index.activate(build.build_id).manifest == build


@pytest.mark.parametrize('value', ['true', 'false', '"true"', '1'])
def test_preferred_name_first_in_deployment_needs_only_a_boolean(tmp_path: Path, value: str) -> None:
    path = tmp_path / 'deployment.toml'
    path.write_text(
        f'format = 1\n[store]\nkind = "sqlite"\npath = "index.sqlite3"\n[ranking]\npreferred_name_first = {value}\n'
    )
    if value in ('true', 'false'):
        assert load_deployment(path).ranking.preferred_name_first is (value == 'true')
    else:
        with pytest.raises(ConfigurationError, match='preferred_name_first'):
            _ = load_deployment(path)
