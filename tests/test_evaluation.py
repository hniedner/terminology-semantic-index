"""``SemanticIndex.evaluate`` and ``evaluation_binding``: what is measured, reported, refused and admitted."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Sequence
from datetime import UTC
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import TYPE_CHECKING
from typing import Any
from typing import override

import pytest

from index_subject import ORIGINAL
from index_subject import PROFILE
from index_subject import SOURCE
from index_subject import VERSION
from index_subject import Events
from index_subject import Model
from index_subject import built
from index_subject import opened
from index_subject import record
from memory_store import Database
from memory_store import MemoryStore
from recorded_sample import PROFILE as SAMPLE_PROFILE
from recorded_sample import SAMPLE
from recorded_sample import RecordedModel
from recorded_sample import recorded_build
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import EvaluationSetError
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.errors import IndexEvaluationError
from terminology_semantic_index.errors import IndexModelRevisionError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.evaluation_sets import EvaluationSet
from terminology_semantic_index.evaluation_sets import read_set
from terminology_semantic_index.fusion import Ranking
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.profile import Profile
from terminology_semantic_index.profile import TextPolicy
from terminology_semantic_index.sqlite_store import SqliteStore

if TYPE_CHECKING:
    from terminology_semantic_index.catalog import BuildKind
    from terminology_semantic_index.store import Candidates
    from terminology_semantic_index.store import Filter
    from terminology_semantic_index.store import Store

# A set that can admit a build needs floors above 0.
NO_FLOOR = {'hit_at_5': 1e-9, 'mrr_at_10': 1e-9}
MODEL = {
    'provider': 'hashing',
    'model': 'hashing-128',
    'revision': 'hashing-v1',
    'dimensions': 128,
    'similarity': 'cosine',
}


def binding(store: Store, profile: Profile = PROFILE, ranking: Ranking | None = None) -> dict[str, Any]:
    """What a set names for a build with the hashing model, written here and not asked from the index."""
    identity = (ranking or Ranking()).identity(store.ranking)
    return {'model': dict(MODEL), 'profile': profile.digest, 'ranking': json.loads(identity)}


def asked(query: str, *expected: object) -> dict[str, object]:
    return {'query': query, 'category': 'any', 'expected': list(expected)}


def document(index: SemanticIndex, *queries: dict[str, object], **stated: object) -> dict[str, Any]:
    return {
        'format': 1,
        'version': 'set-1',
        'test_only': False,
        'releases': {SOURCE: [VERSION]},
        **binding(index.store, ranking=index.ranking),
        'floors': {'vector': NO_FLOOR, 'hybrid': NO_FLOOR},
        'queries': list(queries) or [asked('alpha', 'K01')],
        **stated,
    }


def judged(content: dict[str, Any]) -> EvaluationSet:
    return read_set(json.dumps(content).encode())


def passing(index: SemanticIndex) -> EvaluationSet:
    return judged(document(index))


def failing(index: SemanticIndex) -> EvaluationSet:
    return judged(document(index, asked('alpha', 'Z9'), version='set-2'))


def twelve(index: SemanticIndex, kind: BuildKind = 'production') -> str:
    """Twelve records with the same texts, so that every query finds them in the order of their keys."""
    records = [record(f'K{number:02}', 'alpha', 'beta', 'gamma') for number in range(1, 13)]
    return built(index, records, kind=kind).build_id


def memory(model: Model | None = None, **options: Any) -> SemanticIndex:
    return opened(MemoryStore(Database('evaluation')), model, **options)


def reports(index: SemanticIndex, build_id: str) -> dict[str, Any]:
    [status] = [one for one in index.list_builds() if one.manifest.build_id == build_id]
    return dict(status.reports)


def identity(index: SemanticIndex) -> str:
    return index.ranking.identity(index.store.ranking)


def test_a_model_that_changes_between_two_questions_ends_the_evaluation() -> None:
    class Meanwhile(MemoryStore):
        model: Model | None = None

        @override
        def candidates(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Candidates:
            found = super().candidates(build_id, words, vector, condition)
            if self.model is not None:
                self.model.revision = 'another'
            return found

    model, store = Model(), Meanwhile(Database('evaluation'))
    index = opened(store, model)
    build_id = built(index).build_id
    known = passing(index)
    store.model = model

    with pytest.raises(IndexModelRevisionError):
        _ = index.evaluate(build_id, known)

    assert reports(index, build_id) == {}


# The recorded report of the original code


def _recorded_results() -> dict[str | None, Any]:
    def records(codes: Sequence[str]) -> list[dict[str, str]]:
        return [{'source': 'ncit', 'key': code} for code in codes]

    return {
        {'bm25': 'lexical'}.get(one['mode'], one['mode']): {
            'query_count': one['query_count'],
            'hit_at_1': one['hit_at_1'],
            'hit_at_5': one['hit_at_5'],
            'mrr_at_10': one['mean_reciprocal_rank'],
            'queries': [
                {
                    'query': row['query'],
                    'category': row['category'],
                    'expected': records(row['expected_codes']),
                    'ranked': records(row['ranked_codes']),
                    'first_expected_rank': row['first_expected_rank'],
                }
                for row in one['per_query']
            ],
        }
        for one in SAMPLE['report']['results']
    }


def test_the_recorded_report_comes_out_again_is_stored_and_admits_the_build(tmp_path: Path) -> None:
    # PRD-P5: recorded vectors give the complete report of the original code, and it admits the production build.
    old = json.loads((Path(__file__).parent / 'fixtures' / 'evaluation' / 'test-only-v1.json').read_bytes())
    index = SemanticIndex(SqliteStore(tmp_path / 'index.sqlite3'), RecordedModel(), ranking=ORIGINAL)
    build_id = recorded_build(index).build_id
    bound = binding(index.store, SAMPLE_PROFILE, ORIGINAL)
    content = json.dumps(
        {
            'format': 1,
            'version': old['version'],
            'test_only': False,  # a set for tests only admits no production build
            'releases': {'ncit': ['26.09d']},
            **bound,
            'floors': {'vector': old['thresholds']['semantic'], 'hybrid': old['thresholds']['hybrid']},
            'queries': [
                asked(one['query'], *one['expected_codes']) | {'category': one['category']} for one in old['queries']
            ],
        }
    ).encode()
    before = datetime.now(UTC).replace(microsecond=0)

    report = index.evaluate(build_id, read_set(content))

    moment = datetime.fromisoformat(str(report['evaluated_at']))
    assert moment.utcoffset() == UTC.utcoffset(None) and before <= moment <= datetime.now(UTC)
    assert report == {
        'build_id': build_id,
        'set': {'version': old['version'], 'digest': hashlib.sha256(content).hexdigest(), 'test_only': False},
        'releases': {'ncit': '26.09d'},
        **bound,
        'floors': SAMPLE['report']['thresholds'],
        'evaluated_at': report['evaluated_at'],
        'passed': SAMPLE['report']['passed'],
        'score': SAMPLE['report']['evaluation_score'],
        'missing': {'count': 0, 'records': []},
        'results': _recorded_results(),
    }
    assert index.get_active_manifest() is None
    assert reports(index, build_id) == {identity(index): report}
    assert index.activate(build_id).manifest.build_id == build_id


# Measuring


def test_the_first_expected_record_in_the_first_ten_hits_counts_and_a_miss_stays_in_the_denominator() -> None:
    index = memory()
    build_id = twelve(index)
    queries = [
        asked('alpha', 'K05', 'K02'),  # alternatives: the best rank counts
        asked('beta', 'K05'),
        asked('gamma', 'K06'),  # just outside Hit@5
        asked('alpha beta', 'K11'),  # just outside the ten hits
        asked('beta gamma', 'K01'),
    ]

    report: Any = index.evaluate(build_id, judged(document(index, *queries)))

    assert set(report['results']) == {'lexical', 'vector', 'hybrid'}
    for result in report['results'].values():
        assert [row['first_expected_rank'] for row in result['queries']] == [2, 5, 6, None, 1]
        ranked = [[one['key'] for one in row['ranked']] for row in result['queries']]
        assert ranked == [[f'K{number:02}' for number in range(1, 11)]] * 5
        assert (result['query_count'], result['hit_at_1'], result['hit_at_5']) == (5, 1 / 5, 3 / 5)
        assert result['mrr_at_10'] == pytest.approx((1 / 2 + 1 / 5 + 1 / 6 + 1) / 5)


def test_a_query_is_searched_without_the_blanks_around_it_and_reported_as_written() -> None:
    class Observed(Model):
        def __init__(self) -> None:
            super().__init__()
            self.texts: list[str] = []

        @override
        def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
            batch = list(texts)
            self.texts += batch
            return super().embed(batch)

    model = Observed()
    index = memory(model)
    build_id = twelve(index)
    model.texts.clear()

    report: Any = index.evaluate(build_id, judged(document(index, asked(' \talpha  beta\n', 'K01'))))

    assert set(model.texts) == {'alpha  beta'}
    assert [row['query'] for one in report['results'].values() for row in one['queries']] == [' \talpha  beta\n'] * 3
    assert [row['searched_query'] for one in report['results'].values() for row in one['queries']] == [
        'alpha  beta'
    ] * 3


@pytest.mark.parametrize(
    ('vector', 'hybrid', 'passed'),
    [
        ((0.5, 0.5), (0.5, 0.5), True),
        ((0.6, 0.5), (0.5, 0.5), False),
        ((0.5, 0.6), (0.5, 0.5), False),
        ((0.5, 0.5), (0.6, 0.5), False),
        ((0.5, 0.5), (0.5, 0.6), False),
    ],
    ids=['reached', 'vector-hit', 'vector-mrr', 'hybrid-hit', 'hybrid-mrr'],
)
def test_each_floor_of_vector_and_hybrid_search_blocks_on_its_own(
    vector: tuple[float, float], hybrid: tuple[float, float], passed: bool
) -> None:
    index = memory()
    build_id = twelve(index)
    floors = {
        mode: {'hit_at_5': hit, 'mrr_at_10': mrr} for mode, (hit, mrr) in (('vector', vector), ('hybrid', hybrid))
    }
    # Hit@5 is 0.5 and MRR is 7/12 in every mode.
    content = document(index, asked('beta', 'K01'), asked('gamma', 'K06'), floors=floors)

    report = index.evaluate(build_id, judged(content))

    assert report['passed'] is passed
    assert reports(index, build_id) == {identity(index): report}


@pytest.mark.parametrize(('floor', 'passes'), [(0.8, True), (math.nextafter(0.8, 1.0), False)])
def test_evaluation_admits_an_exact_mrr_floor_but_not_the_next_float(
    tmp_path: Path, floor: float, passes: bool
) -> None:
    index = opened(SqliteStore(tmp_path / 'floors.sqlite3'))
    build_id = twelve(index)
    ranks = (10, 2, 1, 1, 1, 1, 1)
    floors = {mode: {'hit_at_5': 0.8, 'mrr_at_10': floor} for mode in ('vector', 'hybrid')}
    content = document(index, *(asked(f'unrelated{i}', f'K{rank:02}') for i, rank in enumerate(ranks)), floors=floors)

    report: Any = index.evaluate(build_id, judged(content))

    for mode in ('vector', 'hybrid'):
        assert [row['first_expected_rank'] for row in report['results'][mode]['queries']] == list(ranks)
    assert report['passed'] is passes
    if passes:
        _ = index.activate(build_id)
    else:
        with pytest.raises(IndexEvaluationError):
            _ = index.activate(build_id)
    assert report['score'] == 0.8  # (1/10 + 1/2 + 5) / 7


class Orthogonal(Model):
    """The query means the record ``C1``, and has its word in ``C2``."""

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        return [[1.0, 0.0] if text == 'query filler' else [0.0, 1.0] for text in texts]


@pytest.mark.parametrize(
    ('expected', 'vector_floor', 'hybrid_floor', 'passed'),
    [('C1', 1, 0.5, True), ('C1', 0.5, 1, False), ('C2', 0.5, 1, True), ('C2', 1, 0.5, False)],
)
def test_each_mode_has_its_own_floor_and_the_score_is_that_of_the_weaker_one(
    expected: str, vector_floor: float, hybrid_floor: float, passed: bool
) -> None:
    # The words weigh more than the vector, so that the two modes rank the records the other way round.
    index = memory(Orthogonal(2, revision='hashing-v1'), ranking=ORIGINAL)
    build_id = built(index, [record('C1', 'target'), record('C2', 'query filler')], kind='production').build_id
    floors = {
        'vector': {'hit_at_5': 1e-9, 'mrr_at_10': vector_floor},
        'hybrid': {'hit_at_5': 1e-9, 'mrr_at_10': hybrid_floor},
    }
    content = document(index, asked('query', expected), floors=floors)
    content['model'] |= {'model': 'hashing-2', 'dimensions': 2}

    report = index.evaluate(build_id, judged(content))

    assert (report['passed'], report['score']) == (passed, 0.5)


def test_an_expected_record_that_is_not_in_the_build_blocks_and_at_most_a_hundred_are_named() -> None:
    index = memory()
    build_id = twelve(index)
    absent = [f'Z{number:03}' for number in range(101, 0, -1)]
    content = document(index, asked('alpha', 'K01', *absent), asked('beta', 'Z001'), releases={SOURCE: None})

    report: Any = index.evaluate(build_id, judged(content))

    assert [row['first_expected_rank'] for row in report['results']['vector']['queries']] == [1, None]
    assert (report['passed'], report['releases']) == (False, {SOURCE: VERSION})
    assert report['missing'] == {
        'count': 101,
        'records': [{'source': SOURCE, 'key': f'Z{number:03}'} for number in range(1, 101)],
    }
    assert reports(index, build_id) == {identity(index): report}


def test_with_several_sources_a_record_is_found_and_missed_by_source_and_key() -> None:
    profile = Profile(
        kinds=PROFILE.kinds,
        policies={source: TextPolicy(name='reference-1') for source in ('a', 'b')},
        attributes=('status',),
    )
    index = memory()
    build_id = built(
        index,
        [record('C1', 'alpha', source='a'), record('C2', 'beta', source='b')],
        [SourceRelease('a', '1'), SourceRelease('b', '2')],
        profile,
        kind='production',
    ).build_id
    expected = [{'source': source, 'key': key} for source, key in (('a', 'Z2'), ('b', 'C1'), ('a', 'C1'), ('b', 'Z1'))]
    content = document(index, asked('alpha', *expected), releases={'a': ['0', '1'], 'b': None})
    content['profile'] = profile.digest

    report: Any = index.evaluate(build_id, judged(content))

    assert report['releases'] == {'a': '1', 'b': '2'}
    assert report['results']['vector']['queries'][0]['first_expected_rank'] == 1
    assert report['missing'] == {
        'count': 3,
        'records': [{'source': 'b', 'key': 'C1'}, {'source': 'b', 'key': 'Z1'}, {'source': 'a', 'key': 'Z2'}],
    }


# Binding


def test_the_binding_of_a_build_makes_a_set_that_the_build_accepts() -> None:
    ranking = Ranking(lexical_weight=0.6, vector_weight=0.4)
    index = memory(ranking=ranking)
    build_id = twelve(index)

    bound = index.evaluation_binding(build_id)

    assert bound == binding(index.store, ranking=ranking)
    assert index.evaluate(build_id, judged(document(index) | bound))['passed'] is True


def _other(content: dict[str, Any], name: str, value: object) -> tuple[str, dict[str, object]]:
    """Change one part of the document, and give the difference that this makes."""
    *parents, key = name.split('.')
    node = content
    for parent in parents:
        node[parent] = dict(node[parent])
        node = node[parent]
    build, node[key] = node[key], value
    return name, {'set': value, 'build': build}


@pytest.mark.parametrize(
    'others',
    [
        {'model.provider': 'other'},
        {'model.model': 'other'},
        {'model.revision': 'other'},
        {'model.dimensions': 64},
        {'model.similarity': 'dot'},
        {'profile': 'f' * 64},
        {'ranking.lexical_weight': 0.5},
        {'ranking.store': 'memory-1/window=20'},
        {'model.model': 'other', 'profile': 'f' * 64, 'ranking.words': 'words-0', 'ranking.fusion': 0},
    ],
    ids='+'.join,
)
def test_a_set_for_another_model_profile_or_ranking_names_every_difference(others: dict[str, object]) -> None:
    model = Model()
    index = memory(model)
    build_id = twelve(index)
    content = document(index)
    differences = dict(_other(content, name, value) for name, value in others.items())
    calls = model.calls

    with pytest.raises(IndexEvaluationError) as refusal:
        _ = index.evaluate(build_id, judged(content))

    assert (refusal.value.code, refusal.value.details['differences']) == ('calibration_mismatch', differences)
    told = str(refusal.value)
    assert told.startswith(f'Evaluation set {judged(content).version} was not measured for build {build_id}; ')
    assert all(name in told for name in differences)
    assert model.calls == calls and reports(index, build_id) == {}


@pytest.mark.parametrize(
    ('releases', 'named'),
    [({SOURCE: ['release/b']}, 'release/b'), ({'other': None}, 'other'), ({SOURCE: None, 'other': None}, 'other')],
    ids=['version', 'other-source', 'one-source-more'],
)
def test_a_set_for_other_releases_is_refused(releases: dict[str, object], named: str) -> None:
    model = Model()
    index = memory(model)
    build_id = twelve(index)
    content = document(index, asked('alpha', {'source': next(iter(releases)), 'key': 'K01'}), releases=releases)
    calls = model.calls

    with pytest.raises(IndexEvaluationError) as refusal:
        _ = index.evaluate(build_id, judged(content))

    differences: Any = refusal.value.details['differences']
    assert refusal.value.code == 'calibration_mismatch' and list(differences) == ['releases']
    assert named in json.dumps(differences['releases']['set']) and SOURCE in json.dumps(
        differences['releases']['build']
    )
    assert model.calls == calls and reports(index, build_id) == {}


def test_a_build_with_an_unknown_revision_differs_from_every_set() -> None:
    index = memory(Model(revision=None))
    build_id = twelve(index)

    with pytest.raises(IndexEvaluationError) as refusal:
        _ = index.evaluate(build_id, passing(index))

    assert refusal.value.details['differences'] == {'model.revision': {'set': 'hashing-v1', 'build': None}}
    assert reports(index, build_id) == {}


def test_a_set_for_tests_only_measures_every_build_and_admits_no_production_build() -> None:
    events = Events()
    index = memory(on_event=events)
    sample, production = twelve(index, 'sample'), twelve(index)
    zero = {'hit_at_5': 0, 'mrr_at_10': 0}
    measuring = judged(document(index, test_only=True, floors={'vector': zero, 'hybrid': zero}))

    measured: Any = index.evaluate(production, measuring)
    of_sample: Any = index.evaluate(sample, measuring)

    assert (measured['set']['test_only'], measured['passed'], of_sample['passed']) == (True, False, True)
    assert measured['results']['vector']['hit_at_5'] == 1.0
    assert (reports(index, production), reports(index, sample)) == ({}, {identity(index): of_sample})
    with pytest.raises(IndexEvaluationError):
        _ = index.activate(production)

    passed = index.evaluate(production, passing(index))
    _ = index.evaluate(production, measuring)
    _ = index.activate(production)
    _ = index.evaluate(production, measuring)
    assert reports(index, production) == {identity(index): passed}
    assert events.named('index_evaluation_regressed') == []


@pytest.mark.parametrize(
    ('name', 'value', 'difference'),
    [
        ('fusion', True, {'set': True, 'build': 1}),
        ('fusion', 1.0, {'set': 1.0, 'build': 1}),
        ('window', 'all', {'set': 'all'}),
        ('words', None, {'build': 'words-2'}),
    ],
    ids=['true-is-not-1', 'nor-is-a-float', 'one-part-more', 'one-part-less'],
)
def test_a_ranking_that_only_looks_the_same_is_refused(name: str, value: object, difference: object) -> None:
    index = memory()
    build_id = twelve(index)
    content = document(index)
    content['ranking'] = {key: part for key, part in (content['ranking'] | {name: value}).items() if part is not None}
    if value is True:  # which the file does not allow
        with pytest.raises(EvaluationSetError):
            _ = judged(content)
        return

    with pytest.raises(IndexEvaluationError) as refusal:
        _ = index.evaluate(build_id, judged(content))

    differences: Any = refusal.value.details['differences']
    assert json.dumps(differences) == json.dumps({f'ranking.{name}': difference})


def test_a_server_that_ranks_otherwise_after_the_questions_gives_no_report() -> None:
    class Upgraded(MemoryStore):
        version = 'server=18'

        @property
        @override
        def ranking(self) -> str:
            return self.version

    model, store = Meanwhile(), Upgraded(Database('m'))
    index = opened(store, model)
    build_id = twelve(index)
    given = passing(index)

    def change() -> None:
        store.version = 'server=19'

    model.pending = change
    with pytest.raises(IndexStateError, match='ranking'):
        _ = index.evaluate(build_id, given)

    assert reports(index, build_id) == {}


def test_the_ranking_of_an_index_cannot_be_changed_so_one_evaluation_measures_one_ranking() -> None:
    index = memory()
    fixed: Any = index

    with pytest.raises(AttributeError):
        fixed.ranking = Ranking(lexical_weight=0.6, vector_weight=0.4)

    assert index.ranking == Ranking()


def test_the_list_shows_the_report_that_admits_a_build_after_a_later_one_failed() -> None:
    index = memory()
    build_id = twelve(index)
    passed = index.evaluate(build_id, passing(index))
    _ = index.activate(build_id)
    failed = index.evaluate(build_id, failing(index))

    (status,) = index.list_builds()

    assert (status.admitted, status.reports, status.evidence) == (
        True,
        {identity(index): failed},
        {identity(index): passed},
    )


def test_a_sample_keeps_no_evidence_and_its_failures_are_not_announced() -> None:
    events = Events()
    index = memory(on_event=events)
    sample = twelve(index, 'sample')
    _ = index.evaluate(sample, passing(index))
    _ = index.activate(sample)
    _ = index.evaluate(sample, failing(index))

    (status,) = index.list_builds()

    assert (status.evidence, events.named('index_evaluation_regressed')) == ({}, [])


@pytest.mark.parametrize(
    ('provider', 'error'),
    [
        (None, IndexCapabilityError),
        (Model(model='other'), IndexCompatibilityError),
        (Model(revision='other'), IndexCompatibilityError),
    ],
    ids=['no-provider', 'other-model', 'other-revision'],
)
def test_an_index_without_the_model_of_the_build_does_not_evaluate(
    provider: Model | None, error: type[Exception]
) -> None:
    builder = memory()
    build_id = twelve(builder)
    index = SemanticIndex(builder.store, provider)

    with pytest.raises(error):
        _ = index.evaluate(build_id, passing(builder))

    assert reports(builder, build_id) == {} and (provider is None or provider.calls == 0)


def test_without_numpy_nothing_is_evaluated_or_embedded(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Model()
    index = memory(model)
    build_id = twelve(index)
    content, calls = passing(index), model.calls
    monkeypatch.setitem(sys.modules, 'numpy', None)

    for asked in (build_id, '0' * 32):  # what is missing from the installation is said first
        with pytest.raises(IndexCapabilityError):
            _ = index.evaluate(asked, content)

    assert model.calls == calls and reports(index, build_id) == {}


@pytest.mark.parametrize('state', ['unknown', 'discarded'])
def test_only_a_complete_build_is_evaluated(state: str) -> None:
    index = memory()
    build_id = twelve(index)
    if state == 'discarded':
        index.discard_build(build_id)

    with pytest.raises(IndexStateError):
        _ = index.evaluate('0' * 32 if state == 'unknown' else build_id, passing(index))


# One build


class Meanwhile(Model):
    """Runs the pending action the first time it embeds after the action was set."""

    def __init__(self) -> None:
        super().__init__()
        self.pending: Callable[[], object] | None = None

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        action, self.pending = self.pending, None
        if action is not None:
            _ = action()
        return super().embed(texts)


def test_one_evaluation_asks_the_named_build_also_when_another_one_is_activated() -> None:
    model = Meanwhile()
    index = memory(model)
    build_id = twelve(index, 'sample')
    _ = index.activate(build_id)
    other = built(index, [record('X1', 'alpha', 'beta')]).build_id
    competitor = SemanticIndex(index.store, Model())
    model.pending = lambda: competitor.activate(other)

    report: Any = index.evaluate(build_id, judged(document(index, asked('alpha', 'K01'), asked('beta', 'K01'))))

    assert model.pending is None and report['build_id'] == build_id
    ranked = {one['key'] for result in report['results'].values() for row in result['queries'] for one in row['ranked']}
    assert ranked == {f'K{number:02}' for number in range(1, 11)}


def test_an_evaluation_whose_build_is_removed_meanwhile_raises() -> None:
    model = Meanwhile()
    index = memory(model)
    build_id = twelve(index)
    content = passing(index)
    model.pending = lambda: SemanticIndex(index.store).discard_build(build_id)

    with pytest.raises(IndexStateError):
        _ = index.evaluate(build_id, content)

    assert model.pending is None and index.list_builds() == ()


def test_an_interrupted_evaluation_stores_nothing() -> None:
    model = Meanwhile()
    index = memory(model)
    build_id = twelve(index)
    content = passing(index)

    def interrupt() -> None:
        raise KeyboardInterrupt

    model.pending = interrupt

    with pytest.raises(KeyboardInterrupt):
        _ = index.evaluate(build_id, content)

    assert reports(index, build_id) == {}


# Admission


def test_before_the_first_activation_the_latest_report_decides_and_a_rebuild_has_none() -> None:
    events = Events()
    index = memory(on_event=events)
    build_id = twelve(index)

    _ = index.evaluate(build_id, passing(index))
    rebuilt = index.rebuild(build_id).build_id
    failed = index.evaluate(build_id, failing(index))

    assert reports(index, build_id) == {identity(index): failed} and reports(index, rebuilt) == {}
    for refused in (build_id, rebuilt):
        with pytest.raises(IndexEvaluationError):
            _ = index.activate(refused)
    assert events.named('index_evaluation_regressed') == []


def test_a_failed_evaluation_of_an_admitted_build_is_announced_each_time_and_does_not_block_a_rollback() -> None:
    events = Events()
    seen: list[object] = []

    def on_event(name: str, details: dict[str, object]) -> None:
        events(name, details)
        if name == 'index_evaluation_regressed':
            seen.append(reports(index, first)[identity(index)]['passed'])

    index = memory(on_event=on_event)
    first = twelve(index)
    _ = index.evaluate(first, passing(index))
    _ = index.activate(first)
    second = twelve(index)
    _ = index.evaluate(second, passing(index))
    _ = index.activate(second)

    _ = index.evaluate(first, failing(index))
    _ = index.evaluate(first, failing(index))
    _ = index.evaluate(first, passing(index))

    assert events.named('index_evaluation_regressed') == [{'build_id': first, 'version': 'set-2'}] * 2
    assert seen == [False, False]
    assert reports(index, first)[identity(index)]['passed'] is True
    assert index.rollback(second).manifest.build_id == first


def test_a_failed_evaluation_under_a_ranking_without_an_admission_is_not_announced() -> None:
    events = Events()
    index = memory()
    build_id = twelve(index)
    _ = index.evaluate(build_id, passing(index))
    _ = index.activate(build_id)
    ranking = Ranking(lexical_weight=0.6, vector_weight=0.4)
    other = SemanticIndex(index.store, Model(), ranking=ranking, on_event=events)

    _ = other.evaluate(build_id, failing(other))

    assert events.named('index_evaluation_regressed') == []
    assert set(reports(index, build_id)) == {identity(index), identity(other)}


# A sample never replaces a production build


def test_a_sample_gives_way_to_the_first_production_build_and_does_not_come_back() -> None:
    index = memory()
    sample = twelve(index, 'sample')
    _ = index.activate(sample)
    production = twelve(index)
    _ = index.evaluate(production, passing(index))

    _ = index.activate(production)

    for step in (index.activate, index.rollback):
        with pytest.raises(IndexEvaluationError) as refusal:
            _ = step(sample if step == index.activate else production)
        assert refusal.value.code == 'evaluation_required'
    assert {one.manifest.build_id: one.active for one in index.list_builds()} == {sample: False, production: True}
    index.discard_build(sample)
    assert [one.manifest.build_id for one in index.list_builds()] == [production]
