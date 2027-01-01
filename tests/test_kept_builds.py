"""A production build that has not served must survive a sample activation."""

from __future__ import annotations

from contextlib import closing
import json
from typing import TYPE_CHECKING
from typing import override

import pytest

from index_subject import PROFILE
from index_subject import RELEASE
from index_subject import SOURCE
from index_subject import VERSION
from index_subject import Events
from index_subject import Model
from index_subject import built
from index_subject import opened
from index_subject import record
from opensearch_subject import opensearch_subject
from postgres_subject import postgres_subject
from sqlite_subject import sqlite_subject
from terminology_semantic_index.evaluation_sets import read_set
from terminology_semantic_index.store import BuildGoneError

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence
    from pathlib import Path

    from store_contract import Subject
    from terminology_semantic_index.catalog import Manifest
    from terminology_semantic_index.engine import SemanticIndex


FULL = (('P1', 'cobalt', 'metal'), ('P2', 'copper', 'ore'), ('P3', 'silver', 'alloy'))


@pytest.fixture(params=['sqlite', 'postgres', 'opensearch'])
def collection(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Subject]:
    if request.param == 'sqlite':
        subject = sqlite_subject(tmp_path)
    elif request.param == 'postgres':
        subject = postgres_subject()
    else:
        subject = opensearch_subject()
    with closing(subject):
        yield subject


class BeforeEmbedding(Model):
    """Use a second handle after the sample has started but before its first vectors are written."""

    def __init__(self, action: Callable[[], None]) -> None:
        super().__init__()
        self.action: Callable[[], None] | None = action

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        action, self.action = self.action, None
        if action is not None:
            action()
        return super().embed(texts)


def production(index: SemanticIndex) -> Manifest:
    return built(index, [record(key, name, alias) for key, name, alias in FULL], kind='production')


def evaluate_full_build(index: SemanticIndex, build: str) -> None:
    floors = {'hit_at_5': 1.0, 'mrr_at_10': 0.3}
    document = {
        'format': 1,
        'version': 'names-1',
        'test_only': False,
        'releases': {SOURCE: [VERSION]},
        **index.evaluation_binding(build),
        'floors': {'vector': floors, 'hybrid': floors},
        'queries': [{'category': 'names', 'query': name, 'expected': [key]} for key, name, _ in FULL],
    }
    assert index.evaluate(build, read_set(json.dumps(document).encode()))['passed'] is True


def assert_waiting(index: SemanticIndex, manifest: Manifest) -> None:
    build = manifest.build_id
    held = {status.manifest.build_id: status for status in index.list_builds()}
    assert build in held, 'activating a sample removed the never-active production build'
    status = held[build]
    assert (status.manifest, status.state, status.activation, status.active, status.withdrawn) == (
        manifest,
        'complete',
        None,
        False,
        False,
    )
    assert index.store.counts(build) == manifest.counts


def assert_removed(index: SemanticIndex, build: str) -> None:
    assert build not in {status.manifest.build_id for status in index.list_builds()}
    with pytest.raises(BuildGoneError):
        _ = index.store.counts(build)


def activation(build: str, *superseded: str) -> dict[str, object]:
    return {'build_id': build, 'releases': {SOURCE: VERSION}, 'superseded_build_ids': list(superseded)}


@pytest.mark.parametrize('when', ['during-first-sample', 'during-sample-update', 'before-first-sample'])
def test_a_sample_can_finish_without_losing_a_full_build_that_has_not_served(collection: Subject, when: str) -> None:
    builder = opened(collection.open())
    if when == 'during-sample-update':
        _ = builder.upsert_records([record('S1', 'apricot')], (RELEASE,), PROFILE)
    waiting: list[Manifest] = []
    events = Events()

    def finish_production_during_embedding() -> None:
        [sample] = [status for status in builder.list_builds() if status.state == 'building']
        assert sample.manifest.kind == 'sample'
        waiting.append(production(builder))
        assert_waiting(builder, waiting[0])

    if when == 'before-first-sample':
        waiting.append(production(builder))
        model = Model()
    else:
        model = BeforeEmbedding(finish_production_during_embedding)
    index = opened(collection.open(), model, on_event=events)

    sample = index.upsert_records([record('S2', 'banana')], (RELEASE,), PROFILE)

    [full] = waiting
    assert index.get_active_manifest() == sample
    assert_waiting(index, full)
    assert events.named('index_activated') == [activation(sample.build_id)]
    with closing(index.read_vectors(full.build_id)) as texts:
        assert {(row.key, row.source, row.kind, row.text) for row in texts} == {
            (key, SOURCE, kind, text)
            for key, name, alias in FULL
            for kind, text in (('name', name), ('synonym', alias))
        }
    evaluate_full_build(index, full.build_id)
    assert index.get_active_manifest() == sample
    assert index.activate(full.build_id).manifest == full
    for key, name, _ in FULL:
        page = index.search_page(name, mode='lexical')
        assert page.manifest == full
        assert [(hit.record.key, hit.record.payload['label']) for hit in page.hits] == [(key, name)]


def test_sample_activation_and_two_upserts_leave_only_waiting_production_until_discarded(collection: Subject) -> None:
    events = Events()
    index = opened(collection.open(), on_event=events)
    full = production(index)
    waiting_sample = built(index, [record('W1', 'waiting sample')]).build_id
    first = built(index, [record('S1', 'apricot')]).build_id

    assert index.activate(first).pending == ()
    assert_waiting(index, full)
    assert_removed(index, waiting_sample)

    another_sample = built(index, [record('W2', 'second waiting sample')]).build_id
    second = index.upsert_records([record('S2', 'banana')], (RELEASE,), PROFILE)
    assert_waiting(index, full)
    assert_removed(index, another_sample)
    assert second.counts is not None and second.counts.records == 2

    third = index.upsert_records([record('S3', 'cherry')], (RELEASE,), PROFILE)
    assert_waiting(index, full)
    assert_removed(index, first)
    assert third.counts is not None and third.counts.records == 3
    assert events.named('index_activated') == [
        activation(first, waiting_sample),
        activation(second.build_id, another_sample),
        activation(third.build_id, first),
    ]

    index.discard_build(full.build_id)

    assert_removed(index, full.build_id)
    assert index.get_active_manifest() == third
    assert [hit.record.key for hit in index.search_page('cherry', mode='lexical').hits] == ['S3']


def test_production_activation_still_removes_and_names_a_waiting_production_build(collection: Subject) -> None:
    events = Events()
    index = opened(collection.open(), on_event=events)
    waiting = production(index)
    chosen = production(index)
    evaluate_full_build(index, chosen.build_id)

    assert index.activate(chosen.build_id).manifest == chosen

    assert_removed(index, waiting.build_id)
    assert index.verify_active().manifest == chosen
    assert events.named('index_activated') == [activation(chosen.build_id, waiting.build_id)]
