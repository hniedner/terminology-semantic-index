"""Portable engine parity against a database written by pinned MCP source, no service calls."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from contextlib import closing
from contextlib import contextmanager
from dataclasses import replace
import gzip
import json
from pathlib import Path
import sqlite3
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from typing import override
from unittest.mock import patch

import pytest

from stores import ncit_concept
from stores import ncit_index
from stores import supplied
from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.errors import IndexBuildError
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.errors import IndexCursorError
from terminology_semantic_index.errors import IndexEvaluationError
from terminology_semantic_index.errors import IndexIdentityError
from terminology_semantic_index.errors import IndexModelRevisionError
from terminology_semantic_index.errors import IndexReleaseError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.errors import NoActiveIndexError
from terminology_semantic_index.index import LocalIndex
from terminology_semantic_index.index import PageQuery
from terminology_semantic_index.index import SearchPin
from terminology_semantic_index.index import evaluation_identity
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.records import IndexManifest
from terminology_semantic_index.records import SearchHit
from terminology_semantic_index.storage import FIELD_KINDS
from terminology_semantic_index.storage import build_lease

if TYPE_CHECKING:
    from terminology_semantic_index.ncit import Concept

FIXTURES = Path(__file__).parent / 'fixtures' / 'engine'
DATE = '2026-01-02'
RELEASE = 'release/a'
SOURCE = 'reference-source'
SUPPLIED_PATH_CONFLICT = r'^A supplied record holds another source or version at an identity path$'


def reference() -> dict[str, object]:
    return cast('dict[str, object]', json.loads((FIXTURES / 'expected.json').read_text(encoding='utf-8')))


def sqlite_file(directory: Path) -> Path:
    path = directory / 'nci_si.sqlite3'
    _ = path.write_bytes(gzip.decompress((FIXTURES / 'schema6.sqlite3.gz').read_bytes()))
    return path


def captured_hit(hit: SearchHit) -> list[object]:
    return [
        hit.record.key,
        hit.rank,
        hit.matched_on,
        hit.score.hex(),
        [list(pair) for pair in sorted((key, score.hex()) for key, score in hit.score_components.items())],
    ]


def pages(store: LocalIndex, provider: HashingEmbeddingProvider, build: str) -> list[dict[str, object]]:
    found: list[dict[str, object]] = []
    for mode in ('bm25', 'vector', 'hybrid'):
        for offset in (0, 2, 4):
            hits, total, manifest = store.search_page(
                PageQuery('alpha', 2, mode, offset), provider, pin=SearchPin(SOURCE, RELEASE, build)
            )
            found.append(
                {
                    'mode': mode,
                    'offset': offset,
                    'total': total,
                    'build': manifest.build_id,
                    'rows': [captured_hit(hit) for hit in hits],
                }
            )
    return found


def test_reopens_reference_database_and_keeps_scores_paging_and_identity(tmp_path: Path) -> None:
    # PRD-P4: the wheel can serve the database written by the pinned source implementation.
    _ = sqlite_file(tmp_path)
    expected = reference()
    provider = HashingEmbeddingProvider()
    store = ncit_index(tmp_path)
    manifest = store.verify_active(provider)
    identity = cast('dict[str, object]', expected['identity'])
    assert manifest.to_dict() == identity | {'active': True, 'admission_report': None}
    assert pages(store, provider, manifest.build_id) == expected['initial_pages']
    with pytest.raises(IndexIdentityError) as rejected:
        _ = store.search_page(PageQuery('alpha', 2, 'bm25'), provider, pin=SearchPin('other'))
    assert [type(rejected.value).__name__, str(rejected.value)] == expected['foreign_source']


# What the donor's ``ncit_index.scoring.rank_page`` (CBIIT/nci-sip-mcp 954ffd68) gives on the recorded database for
# "alpha delta" in vector mode: per record the key, the matched field, the score and its vector component.
DONOR_VECTOR = [
    ('C1', 'definition', '0x1.0000000000000p+0', '0x1.0000000000000p+0'),
    ('C2', 'definition', '0x1.0000000000000p+0', '0x1.0000000000000p+0'),
    ('C3', 'synonym', '0x1.6a09e52bec35bp-1', '0x1.6a09e52bec35bp-1'),
    ('C4', 'definition', '0x1.0000000000000p-1', '0x1.0000000000000p-1'),
]


def test_a_query_of_two_words_keeps_the_donor_scores_to_the_last_bit(tmp_path: Path) -> None:
    # PRD-P4. The vector of two words is not exactly of length one as float32, so the scores show how it is scaled.
    _ = sqlite_file(tmp_path)

    hits = ncit_index(tmp_path).search('alpha delta', HashingEmbeddingProvider(), mode='vector')

    assert [
        (hit.record.key, hit.matched_on, hit.score.hex(), hit.score_components['vector'].hex()) for hit in hits
    ] == DONOR_VECTOR


def concept(code: str, name: str, alias: str, definition: str, *, retired: bool = False) -> Concept:
    raw: dict[str, object] = {
        'terminology': SOURCE,
        'version': RELEASE,
        'conceptStatus': 'Retired_Concept' if retired else 'Active_Concept',
    }
    return ncit_concept(
        code,
        name,
        'Reference vocabulary',
        SOURCE,
        RELEASE,
        DATE,
        '2026-01-03T00:00:00Z',
        'active_cache',
        evidence={'synonyms': [{'name': alias}], 'definitions': [{'definition': definition}]},
        raw=raw,
    )


def records() -> tuple[Concept, ...]:
    return (
        concept('C1', 'alpha', 'alpha twin', 'alpha delta'),
        concept('C2', 'alpha', 'alpha twin', 'alpha delta'),
        concept('C3', 'beta', 'alpha', 'beta epsilon'),
        concept('C4', 'gamma', 'gamma twin', 'alpha epsilon', retired=True),
    )


def storage(store: LocalIndex, build: str) -> dict[str, object]:
    with closing(sqlite3.connect(store.db_path)) as db:
        schema = cast('tuple[int]', db.execute('PRAGMA user_version').fetchone())[0]
        fields = db.execute(
            'SELECT code, kind, text, position FROM fields WHERE build_id=? ORDER BY code,position', (build,)
        ).fetchall()
        vectors = db.execute(
            'SELECT code, hex(kinds), hex(vector) FROM concept_vectors WHERE build_id=? ORDER BY code', (build,)
        ).fetchall()
        return {
            'schema': schema,
            'ordinals': list(FIELD_KINDS),
            'fields': list(map(list, fields)),
            'vectors': list(map(list, vectors)),
        }


def concept_rows(path: Path, build: str) -> list[tuple[object, ...]]:
    with closing(sqlite3.connect(path)) as db:
        return db.execute(
            'SELECT code, payload, name_key, status FROM concepts WHERE build_id=? ORDER BY code', (build,)
        ).fetchall()


def test_build_keeps_reference_ordinals_and_packed_vectors(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    built = store.build(*supplied(records(), DATE), provider)
    assert built.release_date == DATE
    assert storage(store, built.build_id) == reference()['storage']
    (tmp_path / 'recorded').mkdir()
    recorded = cast('dict[str, str]', reference()['identity'])['build_id']
    assert concept_rows(store.db_path, built.build_id) == concept_rows(sqlite_file(tmp_path / 'recorded'), recorded)
    assert store.get_active_manifest() is None
    assert store.activate(built.build_id).active
    expected = [
        entry | {'build': built.build_id} for entry in cast('list[dict[str, object]]', reference()['initial_pages'])
    ]
    assert pages(store, provider, built.build_id) == expected
    active, matched = store.get_record_snapshot('C1')
    assert active is not None and active.build_id == built.build_id
    assert matched is not None
    restored = type(records()[0]).from_record(matched)
    assert restored == records()[0]
    assert restored.source_vocabulary == 'Reference vocabulary'
    assert restored.retrieved_at == '2026-01-03T00:00:00Z'
    assert active.built_at == built.built_at


def test_activation_rejects_unevaluated_candidate_and_preserves_rollback(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    previous = store.upsert_records(*supplied(records(), DATE), provider)
    candidate = store.build(*supplied(records()[1:], DATE), provider, build_kind='production')
    refused = (
        r'^Production activation requires a passing evaluation\. '
        f'Evaluate build {candidate.build_id} with a matching calibration before activation\\.$'
    )
    with pytest.raises(IndexEvaluationError, match=refused):
        _ = store.activate(candidate.build_id)
    assert store.verify_active(provider).build_id == previous.build_id
    identity, missing = store.evaluation_inputs(candidate.build_id, {'C2', 'C99'}, requested_source=SOURCE)
    assert identity.build_id == candidate.build_id and missing == ['C99']
    hits, evaluated = store.search_build(candidate.build_id, 'alpha', provider, mode='bm25')
    assert evaluated.build_id == candidate.build_id and hits[0].record.key == 'C2'
    report = evaluation_identity(identity) | {'evaluation_version': 'fixture', 'evaluation_score': 1.0, 'passed': True}
    evaluated = store.record_evaluation(candidate.build_id, report)
    assert evaluated.evaluation_report == report and evaluated.evaluation_score == 1.0
    assert store.activate(candidate.build_id).active
    assert store.activate(previous.build_id).build_id == previous.build_id
    assert {build.build_id for build in store.list_builds()} == {previous.build_id, candidate.build_id}


def test_rebuild_keeps_source_release_and_revision(tmp_path: Path) -> None:
    _ = sqlite_file(tmp_path)
    provider = HashingEmbeddingProvider()
    store = ncit_index(tmp_path)
    before = store.verify_active(provider)
    rebuilt = store.rebuild(before.build_id, provider, requested_source=SOURCE)
    assert rebuilt.build_id != before.build_id and not rebuilt.active
    assert (rebuilt.terminology, rebuilt.release_version, rebuilt.embedding_revision) == (
        before.terminology,
        before.release_version,
        before.embedding_revision,
    )
    assert storage(store, rebuilt.build_id) == storage(store, before.build_id)


def test_changed_embedding_revision_and_foreign_build_are_refused(tmp_path: Path) -> None:
    events: list[tuple[str, dict[str, object]]] = []
    store = ncit_index(tmp_path, on_event=lambda name, details: events.append((name, details)))
    provider = HashingEmbeddingProvider()
    before = store.upsert_records(*supplied(records(), DATE), provider)

    class OtherRevision(HashingEmbeddingProvider):
        revision: str | None = 'fixture-other-revision'

    with pytest.raises(IndexModelRevisionError, match='does not match the serving model revision'):
        _ = store.search('alpha', OtherRevision())
    assert events[-1] == (
        'index_model_revision_mismatch',
        {'build_id': before.build_id, 'stored_revision': 'hashing-v1', 'runtime_revision': 'fixture-other-revision'},
    )
    with pytest.raises(IndexBuildError, match=r'^The index store contains builds from a different source$'):
        _ = store.build(*supplied([replace(records()[0], terminology='elsewhere')], DATE), provider)
    assert store.verify_active(provider).build_id == before.build_id


def test_legacy_manifest_keeps_unknown_embedding_revision() -> None:
    payload = cast('dict[str, object]', reference()['identity'])
    _ = payload.pop('embedding_revision')
    payload['future_field'] = 'must not be inferred'
    restored = IndexManifest.from_payload(payload)
    assert restored.embedding_revision is None
    assert 'future_field' not in restored.to_dict()


def test_invalid_build_kind_cannot_be_activated(tmp_path: Path) -> None:
    path = sqlite_file(tmp_path)
    update_payload(path, 'manifest', {'build_kind': 'unknown'})
    store = ncit_index(tmp_path)
    build = cast('dict[str, str]', reference()['identity'])['build_id']
    with pytest.raises(IndexEvaluationError, match='unknown classification'):
        _ = store.activate(build)


def test_rebuild_of_unclassified_snapshot_names_original_candidate(tmp_path: Path) -> None:
    path = sqlite_file(tmp_path)
    update_payload(path, 'manifest', {'build_kind': 'legacy'})
    store = ncit_index(tmp_path)
    original = store.verify_active(HashingEmbeddingProvider())
    rebuilt = store.rebuild(original.build_id, HashingEmbeddingProvider())
    with pytest.raises(IndexEvaluationError) as rejected:
        _ = store.activate(rebuilt.build_id)
    assert str(rejected.value) == (
        'Production activation requires a passing evaluation. '
        f'Snapshot {original.build_id} is unclassified. Evaluate rebuild {rebuilt.build_id}, '
        'or create it as a sample in a separate data directory.'
    )


def test_missing_runtime_revision_cannot_serve_a_pinned_model(tmp_path: Path) -> None:
    _ = sqlite_file(tmp_path)
    store = ncit_index(tmp_path)

    class UnknownRevision(HashingEmbeddingProvider):
        revision: str | None = None

    with pytest.raises(IndexModelRevisionError, match='the serving model revision cannot be determined'):
        _ = store.verify_active(UnknownRevision())


def test_future_schema_is_not_rewritten(tmp_path: Path) -> None:
    path = sqlite_file(tmp_path)
    with closing(sqlite3.connect(path)) as db:
        _ = db.execute('PRAGMA user_version=7')
    with pytest.raises(IndexCompatibilityError, match='newer than supported 6'):
        _ = ncit_index(tmp_path)
    with closing(sqlite3.connect(path)) as db:
        version = cast('tuple[int]', db.execute('PRAGMA user_version').fetchone())
    assert version == (7,)


def test_corrupt_field_vector_refuses_the_page_instead_of_skipping_it(tmp_path: Path) -> None:
    path = sqlite_file(tmp_path)
    with closing(sqlite3.connect(path)) as db, db:
        _ = db.execute("UPDATE concept_vectors SET vector=x'0000' WHERE code='C1'")
    with pytest.raises(IndexStorageError, match='Stored vector length does not match the manifest'):
        _ = ncit_index(tmp_path).search('alpha', HashingEmbeddingProvider(), mode='vector')


def test_filtering_all_records_returns_empty_page_of_the_same_build(tmp_path: Path) -> None:
    _ = sqlite_file(tmp_path)
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    filtered, total, manifest = store.search_page(PageQuery('alpha', 2, 'vector', status='not-found'), provider)
    assert filtered == [] and total == 0
    assert manifest == store.verify_active(provider)


@pytest.mark.parametrize(
    ('limit', 'mode', 'offset', 'message'),
    [
        (1, 'bm25', -1, r'^Page offset must be nonnegative$'),
        (0, 'vector', 0, r'^Page limit must be positive$'),
        (1, 'unknown', 0, r'^Search mode must be one of: bm25, vector, hybrid$'),
    ],
    ids=['negative-offset', 'zero-limit', 'unknown-mode'],
)
def test_search_refuses_invalid_page_parameters(
    tmp_path: Path, limit: int, mode: str, offset: int, message: str
) -> None:
    _ = sqlite_file(tmp_path)
    store = ncit_index(tmp_path)
    with pytest.raises(ValueError, match=message):
        _ = store.search_page(PageQuery('alpha', limit, mode, offset), HashingEmbeddingProvider())


def test_fresh_build_filters_by_the_status_in_the_raw_record(tmp_path: Path) -> None:
    retired = replace(concept('C1', 'alpha', '', ''), raw={'conceptStatus': 'retired-test'})
    active = concept('C2', 'alpha', '', '')
    provider = HashingEmbeddingProvider()
    store = ncit_index(tmp_path)
    _ = store.upsert_records(*supplied([retired, active], DATE), provider)

    hits, total, _ = store.search_page(PageQuery('alpha', 10, 'vector', status='retired-test'), provider)
    assert ([hit.record.key for hit in hits], total) == (['C1'], 1)


def test_vector_search_without_numpy_stays_a_capability_error(tmp_path: Path) -> None:
    _ = sqlite_file(tmp_path)
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    with patch('terminology_semantic_index.ranking.import_module', side_effect=ImportError('no optional module')):
        assert store.search('alpha', provider, mode='bm25')
        with pytest.raises(IndexCapabilityError, match='Exact indexed search needs NumPy') as refused:
            _ = store.search('alpha', provider, mode='vector')
    assert refused.value.details == {'capability': 'semantic/hybrid index scoring'}


def test_activation_reports_failed_pruning_then_retries_on_no_op(tmp_path: Path) -> None:
    events: list[tuple[str, dict[str, object]]] = []

    def observe(name: str, details: dict[str, object]) -> None:
        events.append((name, details))

    store = ncit_index(tmp_path, on_event=observe)
    provider = HashingEmbeddingProvider()
    first = store.upsert_records(*supplied(records()[:1], DATE), provider)
    second = store.upsert_records(*supplied(records()[:2], DATE), provider)
    candidate = store.build(*supplied(records(), DATE), provider)
    with closing(sqlite3.connect(store.db_path)) as db:

        def lock_after_activation(name: str, details: dict[str, object]) -> None:
            observe(name, details)
            if name == 'index_activated':
                _ = db.execute('BEGIN IMMEDIATE')

        store.on_event = lock_after_activation
        # Return a real SQLite BUSY immediately instead of waiting for its default timeout.
        connect = sqlite3.connect

        def connect_now(path: str, **options: Any) -> sqlite3.Connection:
            return connect(path, timeout=0, **options)

        with patch('terminology_semantic_index.index.sqlite3.connect', side_effect=connect_now):
            active, remaining = store.activate_and_report(candidate.build_id)
        db.rollback()
    assert active.build_id == candidate.build_id and remaining == [first.build_id]
    assert events[-2] == ('index_activated', {'build_id': candidate.build_id, 'release': RELEASE})
    assert events[-1] == ('index_build_removal_pending', {'build_ids': [first.build_id]})
    assert {build.build_id for build in store.list_builds()} == {second.build_id, candidate.build_id}
    store.on_event = observe
    no_op, remaining = store.activate_and_report(candidate.build_id)
    assert no_op == active and remaining == []
    assert [name for name, _ in events].count('index_activated') == 3


def test_public_storage_error_does_not_expose_the_file_path(tmp_path: Path) -> None:
    path = tmp_path / 'nci_si.sqlite3'
    _ = path.write_text('not a SQLite database')
    with pytest.raises(IndexStorageError) as rejected:
        _ = ncit_index(tmp_path)
    assert rejected.value.location == str(path)
    assert rejected.value.public_message == 'Index storage is unavailable.'
    assert str(path) in str(rejected.value)
    assert str(path) not in rejected.value.public_message
    assert str(IndexStorageError('no file is known')) == 'no file is known'


@pytest.mark.parametrize('operation', ['build', 'upsert_records'])
def test_empty_and_mismatched_release_builds_do_not_write(tmp_path: Path, operation: str) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    build = store.build if operation == 'build' else store.upsert_records
    with pytest.raises(IndexBuildError, match=r'^No records were provided for indexing$'):
        _ = build([], SourceRelease(SOURCE, RELEASE, DATE), provider)
    with pytest.raises(IndexBuildError, match=r'^Cannot mix release versions in one index build$'):
        _ = build(supplied(records())[0], SourceRelease(SOURCE, 'different-release', DATE), provider)
    assert store.list_builds() == []


@pytest.mark.parametrize(
    ('bad_records', 'message'),
    [
        (lambda: (replace(records()[0], release_version=''),), 'must include a release version'),
        (lambda: (replace(records()[0], terminology=' '),), 'must include a source'),
        (lambda: (records()[0], replace(records()[1], terminology='other')), '^Cannot mix sources in one index build$'),
        (
            lambda: (records()[0], replace(records()[1], release_version='other')),
            '^Cannot mix release versions in one index build$',
        ),
        (lambda: (records()[0], records()[0]), r'^Index build contains a missing or duplicate record key$'),
        (lambda: (replace(records()[0], code=''),), r'^Index build contains a missing or duplicate record key$'),
        (lambda: (replace(records()[0], preferred_name='', evidence={}),), 'has no indexable text'),
        (
            lambda: (replace(records()[0], terminology='ncit', raw={'terminology': 'other'}),),
            SUPPLIED_PATH_CONFLICT,
        ),
        (
            lambda: (replace(records()[0], terminology='ncit', raw={'version': 'other'}),),
            SUPPLIED_PATH_CONFLICT,
        ),
        (
            lambda: (replace(records()[0], raw={'terminology': 'other'}),),
            SUPPLIED_PATH_CONFLICT,
        ),
        (lambda: (replace(records()[0], raw={'version': None}),), SUPPLIED_PATH_CONFLICT),
    ],
)
def test_invalid_build_inputs_never_complete_or_activate(
    tmp_path: Path, bad_records: Callable[[], tuple[Concept, ...]], message: str
) -> None:
    store = ncit_index(tmp_path)
    with pytest.raises(IndexBuildError, match=message):
        _ = store.build(*supplied(bad_records(), DATE), HashingEmbeddingProvider())
    assert store.list_builds() == [] and store.get_active_manifest() is None


def test_index_checks_release_cursor_and_provider_before_serving(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    query = PageQuery('alpha', 2, 'bm25')
    with pytest.raises(NoActiveIndexError, match=r'^No active index is available$'):
        _ = store.search_page(query, provider)
    assert store.get_record_snapshot('C1') == (None, None)
    active = store.upsert_records(*supplied(records(), DATE), provider)
    with pytest.raises(IndexReleaseError) as released:
        _ = store.search_page(query, provider, pin=SearchPin(release='another-release'))
    assert released.value.details == {'requested': 'another-release', 'served': [RELEASE], 'source': 'index'}
    assert str(released.value) == 'The index holds another release. Rebuild it for the requested release.'
    with pytest.raises(IndexCursorError) as cursor:
        _ = store.search_page(query, provider, pin=SearchPin(release=RELEASE, build_id='older-id'))
    assert cursor.value.details == {'requested': RELEASE, 'served': RELEASE}
    assert str(cursor.value) == 'The active index build changed. Restart the search against the active build.'
    with pytest.raises(IndexCursorError) as cursor:
        _ = store.search_page(query, provider, pin=SearchPin(release='older-release', build_id='older-id'))
    assert cursor.value.details == {'requested': 'older-release', 'served': RELEASE}
    with pytest.raises(
        IndexCompatibilityError, match=r'^Index embedding provider/model does not match runtime configuration$'
    ):
        _ = store.search_page(query, HashingEmbeddingProvider(4))
    assert store.verify_active(provider).build_id == active.build_id


class _MutableProvider(HashingEmbeddingProvider):
    vectors: Sequence[Sequence[float]] | None = None

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        return super().embed(texts) if self.vectors is None else self.vectors


@pytest.mark.parametrize(
    ('vectors', 'message'),
    [
        ((), r'^Embedding provider returned an unexpected vector count$'),
        (((1.0,),), r'^Embedding provider returned an unexpected vector count$'),
        (((), (), ()), r'^Embedding provider returned inconsistent vector dimensions$'),
    ],
)
def test_failed_embeddings_do_not_commit_a_replacement(
    tmp_path: Path, vectors: Sequence[Sequence[float]], message: str
) -> None:
    store = ncit_index(tmp_path)
    provider = _MutableProvider()
    active = store.upsert_records(*supplied(records(), DATE), provider)
    provider.vectors = vectors
    with pytest.raises(IndexCompatibilityError, match=message):
        _ = store.build(*supplied(records()[:1], DATE), provider)
    assert [entry.build_id for entry in store.list_builds()] == [active.build_id]


@pytest.mark.filterwarnings('ignore:overflow encountered in cast:RuntimeWarning')  # NumPy's, before the refusal
def test_search_refuses_invalid_query_embeddings(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    provider = _MutableProvider()
    active = store.upsert_records(*supplied(records(), DATE), provider)
    non_finite = r'^The query embedding contains non-finite values$'
    for vectors, message in [
        ((), r'^Embedding provider returned an unexpected query vector count$'),
        (((1.0,) * 128,) * 2, r'^Embedding provider returned an unexpected query vector count$'),
        (((1.0,),), r'^Query embedding dimensions do not match the active index$'),
        (((float('nan'),) * 128,), non_finite),
        (((1e39,) * 128,), non_finite),  # finite, but not as the float32 the index compares in
    ]:
        provider.vectors = vectors
        with pytest.raises(IndexCompatibilityError, match=message):
            _ = store.search('alpha', provider, mode='hybrid')
    assert store.verify_active(provider).build_id == active.build_id


def test_sample_updates_combine_same_release_and_refuse_a_production_base(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    original = store.upsert_records(*supplied(records()[:2], DATE), provider)
    combined = store.upsert_records(*supplied(records()[1:], DATE), provider)
    assert (combined.concept_count, combined.release_version) == (4, RELEASE)
    assert {build.build_id for build in store.list_builds()} == {original.build_id, combined.build_id}
    with pytest.raises(
        IndexCompatibilityError,
        match=f'^Embedding mismatch; rebuild {combined.build_id} with this provider and activate the result before updating the sample$',
    ):
        _ = store.upsert_records(*supplied(records(), DATE), HashingEmbeddingProvider(4))
    active = activate_evaluated(store, provider)
    refused = (
        f'^Sample updates cannot modify production build {active.build_id}; '
        'create the sample in a separate data directory$'
    )
    with pytest.raises(IndexEvaluationError, match=refused):
        _ = store.upsert_records(*supplied(records(), DATE), provider)
    assert store.verify_active(provider).build_id == active.build_id


def test_stale_sample_discards_only_its_staged_build_and_never_lists_it(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    other = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    original = store.upsert_records(*supplied(records()[:1], DATE), provider)
    competing = other.build(*supplied(records()[:1], DATE), provider)

    @contextmanager
    def activate_first(directory: Path, candidate: str) -> Iterator[None]:
        with build_lease(directory, candidate):
            # The sample has read its base but not completed its update.
            _ = other.activate(competing.build_id)
            yield

    connect = sqlite3.connect
    listed: set[str] = set()

    class ListsBeforeEachWrite(sqlite3.Connection):
        def execute(self, sql: str, parameters: Any = (), /) -> sqlite3.Cursor:
            if sql == 'BEGIN IMMEDIATE':
                # Another caller looks just before each write lock: a sample committed
                # as complete ahead of the activation decision would show here.
                with patch.object(sqlite3, 'connect', connect):
                    listed.update(build.build_id for build in other.list_builds())
            return super().execute(sql, parameters)

    def observed_connect(path: str, **options: Any) -> sqlite3.Connection:
        return connect(path, factory=ListsBeforeEachWrite, **options)

    with (
        patch('terminology_semantic_index.index.build_lease', activate_first),
        patch.object(sqlite3, 'connect', observed_connect),
        pytest.raises(IndexStateError, match=r'^The active index changed during sample indexing; retry the sample$'),
    ):
        _ = store.upsert_records(*supplied(records()[1:2], DATE), provider)
    assert listed == {original.build_id, competing.build_id}
    assert stored_builds(store) == {original.build_id, competing.build_id}
    expected = replace(competing, active=True)
    assert other.verify_active(provider) == expected
    assert {build.build_id for build in other.list_builds()} == {original.build_id, expected.build_id}


def test_sample_cleanup_leaves_a_concurrently_selected_predecessor_available_for_rollback(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    other = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    _ = store.upsert_records(*supplied(records()[:1], DATE), provider)
    transitions: list[IndexManifest] = []
    at_lease_release: list[IndexManifest | None] = []

    @contextmanager
    def activate_twice(directory: Path, candidate: str) -> Iterator[None]:
        with build_lease(directory, candidate):
            yield
        at_lease_release.append(other.get_active_manifest())
        transitions.append(other.activate(candidate))
        with patch('terminology_semantic_index.index.build_lease', build_lease):
            successor = other.build(*supplied(records()[2:3], DATE), provider)
        transitions.append(other.activate(successor.build_id))

    result = None
    with patch('terminology_semantic_index.index.build_lease', activate_twice):
        try:
            result = store.upsert_records(*supplied(records()[1:2], DATE), provider)
        except IndexStateError as error:
            # Still test rollback if the older updater reports a base conflict.
            assert 'active index changed during sample indexing' in str(error)
    predecessor, successor = transitions
    assert other.verify_active(provider) == successor
    assert other.activate(predecessor.build_id) == predecessor
    assert at_lease_release == [predecessor] and result == predecessor


def stored_builds(store: LocalIndex) -> set[str]:
    """Every build the file holds anything of, listed or not."""
    with closing(sqlite3.connect(store.db_path)) as db:
        tables = ['manifests', 'concepts', 'fields', 'concept_vectors']
        found = {build for table in tables for (build,) in db.execute(f'SELECT DISTINCT build_id FROM {table}')}  # noqa: S608
        names = db.execute("SELECT name FROM sqlite_schema WHERE sql LIKE 'CREATE VIRTUAL TABLE%'")
        return found | {name.removeprefix('fts_') for (name,) in names}


def activate_evaluated(store: LocalIndex, provider: HashingEmbeddingProvider) -> IndexManifest:
    candidate = store.build(*supplied(records(), DATE), provider, build_kind='production')
    identity = evaluation_identity(candidate)
    with pytest.raises(IndexBuildError, match=r'^Evaluation identity does not match the candidate build$'):
        _ = store.record_evaluation(candidate.build_id, identity | {'release': 'another-release'})
    _ = store.record_evaluation(
        candidate.build_id,
        identity | {'evaluation_version': 'fixture', 'evaluation_score': 1.0, 'passed': True},
    )
    return store.activate(candidate.build_id)


def test_unknown_candidates_and_no_op_activation_do_not_change_active_state(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    with pytest.raises(NoActiveIndexError, match=r'^No active index is available$'):
        _ = store.evaluation_inputs(None, set())
    with pytest.raises(IndexEvaluationError, match=r'^Evaluation build is unavailable; list completed builds$'):
        _ = store.evaluation_inputs('missing', set())
    provider = HashingEmbeddingProvider()
    with pytest.raises(IndexStateError, match=r'^Unknown build; list the available builds$'):
        _ = store.rebuild('missing', provider)
    with pytest.raises(IndexStateError, match=r'^Unknown completed build; list the available builds$'):
        _ = store.activate('missing')
    active = store.upsert_records(*supplied(records(), DATE), provider)
    assert store.activate(active.build_id) == active


def test_activation_removes_every_row_of_the_builds_it_supersedes(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    built = [store.upsert_records(*supplied(records(), DATE), provider).build_id for _ in range(3)]
    assert stored_builds(store) == set(built[1:])
    candidate = store.build(*supplied(records(), DATE), provider).build_id
    assert store.activate_and_report(candidate)[1] == []
    assert stored_builds(store) == {built[2], candidate}


@pytest.mark.parametrize('operation', ['activate_and_report', 'evaluation_inputs'])
def test_a_request_for_another_source_is_refused_and_changes_nothing(tmp_path: Path, operation: str) -> None:
    store = ncit_index(tmp_path)
    candidate = store.build(*supplied(records(), DATE), HashingEmbeddingProvider()).build_id

    with pytest.raises(IndexIdentityError, match=r'^The selected build does not contain the requested source$'):
        if operation == 'activate_and_report':
            _ = store.activate_and_report(candidate, requested_source='another-source')
        else:
            _ = store.evaluation_inputs(candidate, set(), requested_source='another-source')

    assert store.get_active_manifest() is None


def update_payload(path: Path, table: str, changes: dict[str, object]) -> None:
    with closing(sqlite3.connect(path)) as db, db:
        if table == 'manifest':
            _ = db.execute('UPDATE manifests SET payload=json_patch(payload,?)', (json.dumps(changes),))
        else:
            _ = db.execute(
                'UPDATE concepts SET payload=json_patch(payload,?) WHERE code=?', (json.dumps(changes), 'C1')
            )


def test_stored_identity_refusal_precedes_scoring_and_rebuild(tmp_path: Path) -> None:
    path = sqlite_file(tmp_path)
    update_payload(path, 'concept', {'release_version': 'wrong'})
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    build = cast('dict[str, str]', reference()['identity'])['build_id']
    with pytest.raises(
        IndexIdentityError,
        match=r'^The active build contains stored records that do not match its source and release, or their own code$',
    ):
        _ = store.search('alpha', provider)
    with pytest.raises(IndexIdentityError, match='selected build does not contain'):
        _ = store.rebuild(build, provider, requested_source='another-source')
    with pytest.raises(IndexStateError, match='build contains stored records'):
        _ = store.rebuild(build, provider)
    with pytest.raises(IndexIdentityError, match='build contains stored records'):
        _ = store.rebuild(build, provider, requested_source=SOURCE)


@pytest.mark.parametrize('mode', ['bm25', 'vector', 'hybrid'])
@pytest.mark.parametrize('field', ['release_version', 'terminology', 'code'])
def test_candidate_with_a_foreign_stored_identity_is_refused_before_the_query_is_embedded(
    tmp_path: Path, field: str, mode: str
) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    corrupt = store.build(*supplied(records(), DATE), provider)
    update_payload(store.db_path, 'concept', {field: 'wrong'})
    # Built after the edit, so its rows are intact: it must stay searchable beside the corrupt one.
    valid = store.build(*supplied(records(), DATE), provider)
    hits, searched = store.search_build(valid.build_id, 'beta', provider, mode=mode)
    assert (hits[0].record.key, searched) == ('C3', valid)

    with patch.object(provider, 'embed', wraps=provider.embed) as embed:
        # 'beta' does not match the corrupt C1 lexically: the whole build is refused, not only its hits.
        with pytest.raises(IndexIdentityError, match=f'^Build {corrupt.build_id} contains stored records that do not'):
            _ = store.search_build(corrupt.build_id, 'beta', provider, mode=mode)
        embed.assert_not_called()


def test_stored_code_that_only_equals_its_row_after_coercion_is_refused(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    built = store.build(*supplied([concept('123', 'alpha', '', '')], DATE), provider)
    with closing(sqlite3.connect(store.db_path)) as db, db:
        _ = db.execute("UPDATE concepts SET payload = json_set(payload, '$.code', 123)")

    with pytest.raises(IndexIdentityError, match='do not match'):
        _ = store.search_build(built.build_id, 'alpha', provider, mode='bm25')


@pytest.mark.parametrize('key', ['code', 'terminology', 'release_version'])
def test_stored_record_that_repeats_an_identity_key_is_refused(tmp_path: Path, key: str) -> None:
    """SQLite reads the first of two equal keys and Python the last, so a match on one says nothing about the other."""
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    built = store.build(*supplied([concept('C1', 'alpha', '', '')], DATE), provider)
    with closing(sqlite3.connect(store.db_path)) as db, db:
        _ = db.execute("UPDATE concepts SET payload = rtrim(payload, '}') || '}, ' || ?", (f'"{key}": "wrong"}}',))
        [(payload,)] = db.execute('SELECT payload FROM concepts').fetchall()
    assert json.loads(payload)[key] == 'wrong'

    with pytest.raises(IndexIdentityError, match='do not match'):
        _ = store.search_build(built.build_id, 'alpha', provider, mode='bm25')


@pytest.mark.parametrize('ordinal', [b'\xff', b'\x03'], ids=['0xff', '0x03'])
@pytest.mark.parametrize('mode', ['vector', 'hybrid'])
@pytest.mark.parametrize('entry_point', ['search', 'search_build'])
def test_unknown_stored_field_ordinal_is_a_storage_error(
    tmp_path: Path, entry_point: str, mode: str, ordinal: bytes
) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    built = store.build(*supplied([concept('C1', 'alpha', '', '')], DATE), provider)
    if entry_point == 'search':
        _ = store.activate(built.build_id)
    with closing(sqlite3.connect(store.db_path)) as db, db:
        assert db.execute('SELECT kinds FROM concept_vectors').fetchall() == [(b'\x00',)]
        _ = db.execute('UPDATE concept_vectors SET kinds = ?', (ordinal,))

    with pytest.raises(IndexStorageError, match=r'^Stored vectors contain an unknown field ordinal') as refused:
        if entry_point == 'search':
            _ = store.search('zeta', provider, mode=mode)
        else:
            _ = store.search_build(built.build_id, 'zeta', provider, mode=mode)
    assert refused.value.location == str(store.db_path)


def test_unknown_stored_field_kind_is_a_storage_error_in_bm25_search(tmp_path: Path) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    built = store.build(*supplied([concept('C1', 'alpha', '', '')], DATE), provider)
    with closing(sqlite3.connect(store.db_path)) as db, db:
        _ = db.execute("UPDATE fields SET kind = 'bogus'")

    with pytest.raises(IndexStorageError, match=r'^Stored fields contain an unknown field kind') as refused:
        _ = store.search_build(built.build_id, 'alpha', provider, mode='bm25')
    assert refused.value.location == str(store.db_path)


@pytest.mark.parametrize(
    'interference',
    [
        'DELETE FROM manifests WHERE build_id = ?',
        "UPDATE manifests SET state = 'superseded' WHERE build_id = ?",
    ],
    ids=['removed', 'superseded'],
)
def test_build_that_is_no_longer_building_is_not_completed(tmp_path: Path, interference: str) -> None:
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    embed = provider.embed

    def interfere_while_embedding(texts: Iterable[str]) -> Sequence[Sequence[float]]:
        with closing(sqlite3.connect(store.db_path)) as db, db:
            [(build,)] = db.execute("SELECT build_id FROM manifests WHERE state = 'building'").fetchall()
            _ = db.execute(interference, (build,))
        return embed(texts)

    with (
        patch.object(provider, 'embed', side_effect=interfere_while_embedding),
        pytest.raises(IndexStateError, match=r'^The staged index build is unavailable; retry the build$'),
    ):
        _ = store.build(*supplied(records(), DATE), provider)
    assert store.list_builds() == []


@pytest.mark.parametrize('source', ['ncit', SOURCE])
def test_activation_refuses_a_null_raw_version_but_allows_an_omitted_one(tmp_path: Path, source: str) -> None:
    record = replace(concept('C1', 'alpha', '', ''), terminology=source, raw={'terminology': source})
    store = ncit_index(tmp_path)
    build = store.build(*supplied([record], DATE), HashingEmbeddingProvider())
    assert store.activate(build.build_id).active

    with closing(sqlite3.connect(store.db_path)) as db, db:
        _ = db.execute(
            "UPDATE concepts SET payload=json_set(payload, '$.raw.version', NULL) WHERE build_id=?", (build.build_id,)
        )
    with pytest.raises(IndexStateError, match='stored records that do not match its source and release'):
        _ = store.activate(build.build_id)


def test_unknown_historical_model_revision_is_reported_once(tmp_path: Path) -> None:
    path = sqlite_file(tmp_path)
    update_payload(path, 'manifest', {'embedding_revision': None, 'embedding_dimensions': None})
    seen: list[tuple[str, dict[str, object]]] = []

    def observe(event: str, details: dict[str, object]) -> None:
        seen.append((event, details))

    store = ncit_index(tmp_path, on_event=observe)
    provider = HashingEmbeddingProvider()
    unknown = store.verify_active(provider)
    assert unknown.embedding_revision is None
    assert store.verify_active(provider).embedding_revision is None
    assert seen == [('index_model_revision_unknown', {'build_id': unknown.build_id, 'runtime_revision': 'hashing-v1'})]
    sample = store.upsert_records(*supplied(records(), DATE), provider)
    assert sample.embedding_dimensions == 128


def test_legacy_rebuild_requirement_is_preserved_in_reads_and_sample(tmp_path: Path) -> None:
    path = sqlite_file(tmp_path)
    update_payload(path, 'manifest', {'needs_rebuild': True})
    store = ncit_index(tmp_path)
    provider = HashingEmbeddingProvider()
    with pytest.raises(
        IndexCapabilityError, match=r'^Rebuild this build and activate the result to enable field search$'
    ):
        _ = store.search('alpha', provider)
    with pytest.raises(
        IndexCapabilityError, match=r'^Rebuild the active build and activate the result before updating the sample$'
    ):
        _ = store.upsert_records(*supplied(records(), DATE), provider)
