"""The command for operators, ``tsi``: what each step does, prints and exits with.

The functions of the operator are real modules in ``tmp_path``. The library sets up the stores before a step runs.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterator
from contextlib import closing
from importlib import import_module
from importlib.metadata import entry_points
from io import BytesIO
from io import StringIO
from io import TextIOWrapper
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from typing import override
import uuid

import numpy as np
import pytest

from operator_site import PROVIDER
from operator_site import Operator
from operator_site import installed
from postgres_client import OWNER
from postgres_client import connect
from postgres_subject import Server
from postgres_subject import server
from terminology_semantic_index import command
from terminology_semantic_index import evaluation_sets
from terminology_semantic_index.addresses import is_no_file
from terminology_semantic_index.command import main
from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.evaluation_sets import read_set
from terminology_semantic_index.fusion import Ranking
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.sources import load_source
from terminology_semantic_index.sources import profile_of
from terminology_semantic_index.sqlite_store import SCHEMA_VERSION
from terminology_semantic_index.sqlite_store import SqliteStore

if TYPE_CHECKING:
    from operator_site import Tsi

SENTINEL = 'SENTINEL-do-not-repeat'
NO_FLOOR = {'hit_at_5': 1e-9, 'mrr_at_10': 1e-9}
RETRIEVED = '2026-01-05T10:00:00Z'
ALL_MODES = ['lexical', 'vector', 'hybrid']
COLOURS = {'R': 'red', 'G': 'green', 'B': 'blue'}
SHAPES = {'S': 'square', 'T': 'triangle', 'C': 'circle'}


def source_file(name: str) -> str:
    return f"""format = 1
source = "{name}"
key = "id"
text_policy = "{name}-1"

[[text]]
kind = "name"
path = "label"
required = true
exact = true

[attributes]
status = "state"

[release]
address = "https://{name}.test/releases"
version = "[].version"
date = "[].date"

[pages]
address = "https://{name}.test/{{release}}/items?size={{size}}&from={{offset}}"
size = 2
total = "total"
records = "items"
"""


def raw(records: dict[str, str]) -> list[dict[str, str]]:
    return [{'id': key, 'label': label, 'state': 'active'} for key, label in records.items()]


# Functions of the operator


def provider_with(method: str, *, before: str = '') -> str:
    """A provider with the identity of the hashing model, and one method of its own."""
    return f"""
from terminology_semantic_index.embeddings import HashingEmbeddingProvider
{before}

class Provider(HashingEmbeddingProvider):
{method}

def make():
    return Provider()
"""


def pages(records: dict[str, str], version: str = '2', *, before_answer: str = '') -> str:
    """A function that serves the newest release and its records, and keeps the addresses that it got."""
    return f"""
import json
from urllib.parse import parse_qs, urlsplit

asked = []
RECORDS = {raw(records)!r}

def make(address):
    asked.append(address)
{before_answer}
    if urlsplit(address).path.endswith('/releases'):
        return json.dumps([{{'version': '{version}', 'date': '2026-02-01'}}]).encode()
    query = parse_qs(urlsplit(address).query)
    begin, size = int(query['from'][0]), int(query['size'][0])
    return json.dumps({{'total': len(RECORDS), 'items': RECORDS[begin:begin + size]}}).encode()
"""


class Site(Operator):
    """An operator with two sources, ``colours`` and ``shapes``, whose store the library reads."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        for name in ('colours', 'shapes'):
            _ = (self.etc / f'{name}.toml').write_text(source_file(name))
        self.store = self.etc / 'index.sqlite3'

    def records(self, records: dict[str, str], name: str = 'records.jsonl') -> str:
        return self.lines(name, raw(records))

    # What the library does before and after a step

    def index(self, ranking: Ranking | None = None) -> SemanticIndex:
        return SemanticIndex(SqliteStore(self.store), HashingEmbeddingProvider(), ranking=ranking or Ranking())

    def built(
        self,
        records: dict[str, str] | None = None,
        *,
        version: str = '1',
        kind: str = 'sample',
        activate: bool = False,
    ) -> str:
        source = load_source(self.etc / 'colours.toml')
        release = SourceRelease('colours', version)
        lines = [json.dumps(one).encode() for one in raw(records or COLOURS)]
        index = self.index()
        manifest = index.build(
            source.read_lines(lines, release),
            [release],
            profile_of([source]),
            kind='production' if kind == 'production' else 'sample',
        )
        if activate:
            if kind == 'production':
                _ = index.evaluate(manifest.build_id, read_set(self.judged(manifest.build_id).read_bytes()))
            _ = index.activate(manifest.build_id)
        return manifest.build_id

    def judged(
        self, build_id: str, *, expected: str = 'R', releases: list[str] | None = None, name: str = 'set.json'
    ) -> Path:
        """An evaluation set for this build, with floors that every build with the expected record reaches."""
        document = {
            'format': 1,
            'version': 'set-1',
            'test_only': False,
            'releases': {'colours': releases},
            **self.index().evaluation_binding(build_id),
            'floors': {'vector': NO_FLOOR, 'hybrid': NO_FLOOR},
            'queries': [{'query': 'red', 'category': 'name', 'expected': [expected]}],
        }
        path = self.etc / name
        _ = path.write_text(json.dumps(document))
        return path

    def listed(self) -> dict[str, dict[str, Any]]:
        return {status.manifest.build_id: status.to_dict() for status in self.index().list_builds()}

    def complete(self) -> set[str]:
        return {build_id for build_id, status in self.listed().items() if status['state'] == 'complete'}


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Site]:
    yield from installed(Site(tmp_path), monkeypatch)


# The whole way


def test_the_whole_way_from_the_first_release_to_the_return_from_the_second(site: Site, tsi: Tsi) -> None:
    # Every path in the file is relative to the file, and the current directory is another one.
    fetch = site.function('http', pages(COLOURS))
    file = site.deployment(fetch=fetch, evaluation='set.json')
    records = site.records({'R': 'red', 'G': 'green'})

    built = tsi('build', file, '--records', records, '--release', '1', '--retrieved', RETRIEVED)
    first = built.succeeded()
    a = first['build_id']
    assert first['kind'] == 'production'
    assert first['releases'] == [{'source': 'colours', 'version': '1', 'date': None, 'retrieved_at': RETRIEVED}]
    assert first['counts']['records'] == 2
    assert first == site.listed()[a]['manifest']
    assert site.store.is_file() and not list(site.work.glob('*.sqlite3'))

    _ = site.judged(a)
    report = tsi('evaluate', file, a).succeeded()
    assert (report['build_id'], report['passed']) == (a, True)
    assert list(site.listed()[a]['reports'].values()) == [report]

    activated = tsi('activate', file, a)
    assert activated.succeeded() == {'manifest': first, 'pending': []}
    assert [event['event'] for event in activated.events] == ['index_activated']
    assert activated.events[0]['details'] == {
        'build_id': a,
        'releases': {'colours': '1'},
        'superseded_build_ids': [],
    }

    # The second release comes from the pages of the newest one.
    read = tsi('build', file)
    second = read.succeeded()
    b = second['build_id']
    [release] = second['releases']
    assert (release['version'], release['date']) == ('2', '2026-02-01')
    assert release['retrieved_at'] is not None
    assert second['counts']['records'] == 3
    progress = [event['details'] for event in read.events if event['event'] == 'source_read']
    assert progress[-1] == {'source': 'colours', 'pages': 2, 'records': 3, 'total': 3}

    assert tsi('evaluate', file, b).succeeded()['passed'] is True
    assert tsi('activate', file, b).succeeded()['manifest']['build_id'] == b
    assert tsi('check', file).succeeded() == site.index().verify_active().to_dict()

    back = tsi('rollback', file, b)
    assert back.succeeded() == {'manifest': first, 'pending': []}
    assert tsi('check', file).succeeded()['manifest']['build_id'] == a

    discarded = tsi('discard', file, b)
    assert discarded.succeeded() is None
    assert site.complete() == {a}

    listed = tsi('list', file).succeeded()
    assert sorted(listed, key=lambda one: one['manifest']['build_id']) == [
        status for _, status in sorted(site.listed().items())
    ]


def test_the_release_that_is_named_is_read_without_asking_for_the_newest(site: Site, tsi: Tsi) -> None:
    fetch = site.function('http', pages(COLOURS))
    file = site.deployment(fetch=fetch)

    manifest = tsi('build', file, '--sample', '--release', '7').succeeded()

    assert manifest['kind'] == 'sample'
    assert [release['version'] for release in manifest['releases']] == ['7']
    assert manifest['releases'][0]['retrieved_at'] is not None
    assert import_module(fetch.partition(':')[0]).asked == [
        f'https://colours.test/7/items?size=2&from={offset}' for offset in (0, 2)
    ]


def test_two_sources_are_built_into_one_collection_each_from_its_own_records(site: Site, tsi: Tsi) -> None:
    file = site.deployment(sources=['colours.toml', 'shapes.toml'], fetch=site.function('http', pages(SHAPES)))
    records = site.records(COLOURS)

    manifest = tsi('build', file, '--sample', '--records', f'colours={records}', '--release', 'colours=1').succeeded()

    assert {one['source']: one['version'] for one in manifest['releases']} == {'colours': '1', 'shapes': '2'}
    assert manifest['counts']['records'] == 6
    for query, found in (('red', ('colours', 'R')), ('circle', ('shapes', 'C'))):
        [hit] = site.index().search_build(manifest['build_id'], query, mode='lexical').hits
        assert (hit.record.source, hit.record.key) == found


def test_a_value_can_hold_an_equals_sign_if_the_source_is_named(site: Site, tsi: Tsi) -> None:
    records = site.records(COLOURS, 'a=b.jsonl')

    named = tsi('build', site.deployment(), '--records', f'colours={records}', '--release', 'colours=1=2').succeeded()

    assert named['releases'][0]['version'] == '1=2'


def test_a_source_with_an_equals_sign_in_its_name_can_be_named(site: Site, tsi: Tsi) -> None:
    names = ['a', 'a=b']
    for number, name in enumerate(names):
        _ = (site.etc / f'{number}.toml').write_text(source_file(name))
    file = site.deployment(sources=['0.toml', '1.toml'])
    options = [
        part
        for name, records in zip(names, ({'R': 'red'}, COLOURS), strict=True)
        for part in ('--records', f'{name}={site.records(records, f"{len(name)}.jsonl")}', '--release', f'{name}=1')
    ]

    assert tsi('build', file, '--sample', *options).succeeded()['counts']['records'] == 4


def test_the_function_that_fetches_is_not_imported_if_every_record_comes_from_a_file(site: Site, tsi: Tsi) -> None:
    file = site.deployment(fetch=site.function('http', 'raise RuntimeError("must not be imported")'))

    manifest = tsi('build', file, '--sample', '--records', site.records(COLOURS), '--release', '1').succeeded()

    assert manifest['counts']['records'] == 3


def test_a_sample_grows_the_active_sample_and_a_build_can_be_rebuilt(site: Site, tsi: Tsi) -> None:
    old = site.built({'R': 'red'}, activate=True)
    file = site.deployment()
    records = site.records({'G': 'green'})

    grown = tsi('sample', file, '--records', records, '--release', '1', '--retrieved', RETRIEVED).succeeded()

    assert grown['build_id'] != old
    assert (grown['kind'], grown['counts']['records']) == ('sample', 2)
    assert site.listed()[grown['build_id']]['active'] is True

    again = tsi('rebuild', file, grown['build_id']).succeeded()

    assert again['build_id'] != grown['build_id']
    assert (again['releases'], again['counts']) == (grown['releases'], grown['counts'])
    assert again == site.listed()[again['build_id']]['manifest']


def test_sample_keeps_the_number_of_predecessors_in_the_deployment(site: Site, tsi: Tsi) -> None:
    file = site.deployment(keep='2')
    builds = [
        tsi('sample', file, '--records', site.records({'R': value}), '--release', '1').succeeded()['build_id']
        for value in ('red', 'green', 'blue', 'black')
    ]

    assert site.complete() == set(builds[-3:])
    index = site.index()
    assert index.search_build(builds[1], 'green', mode='lexical').total == 1
    assert index.search_build(builds[2], 'blue', mode='lexical').total == 1


def test_a_local_sample_update_keeps_the_date_from_the_same_paged_release(site: Site, tsi: Tsi) -> None:
    file = site.deployment(fetch=site.function('http', pages({'R': 'red'})))
    first = tsi('sample', file).succeeded()
    assert first['releases'][0]['date'] == '2026-02-01'

    updated = tsi('sample', file, '--records', site.records({'G': 'green'}), '--release', '2').succeeded()

    assert updated['counts']['records'] == 2
    assert updated['releases'] == [{'source': 'colours', 'version': '2', 'date': '2026-02-01', 'retrieved_at': None}]


def test_sample_refuses_an_active_production_build_without_fetching(site: Site, tsi: Tsi) -> None:
    production = site.built(kind='production', activate=True)
    before = site.listed()
    fetch = site.function('http', pages(COLOURS))
    file = site.deployment(fetch=fetch)

    result = tsi('sample', file)

    assert production in result.failed(5, 'evaluation_required')
    assert import_module(fetch.partition(':')[0]).asked == []
    assert site.listed() == before


@pytest.mark.parametrize('stated', [False, True], ids=['discovered-release', 'stated-release'])
def test_sample_checks_a_changed_profile_for_the_same_release_before_fetching_pages(
    site: Site, tsi: Tsi, stated: bool
) -> None:
    active = site.built(version='2', activate=True)
    path = site.etc / 'colours.toml'
    _ = path.write_text(path.read_text().replace('colours-1', 'colours-2'))
    fetch = site.function('http', pages(SHAPES))
    file = site.deployment(fetch=fetch)

    result = tsi('sample', file, *(['--release', '2'] if stated else []))

    assert active in result.failed(5, 'incompatible')
    asked = import_module(fetch.partition(':')[0]).asked
    assert asked == ([] if stated else ['https://colours.test/releases'])
    assert site.complete() == {active}


def test_sample_can_read_a_new_release_with_a_changed_profile(site: Site, tsi: Tsi) -> None:
    _ = site.built(version='1', activate=True)
    path = site.etc / 'colours.toml'
    _ = path.write_text(path.read_text().replace('colours-1', 'colours-2'))
    file = site.deployment(fetch=site.function('http', pages({'C': 'circle'})))

    sample = tsi('sample', file).succeeded()

    assert sample['counts']['records'] == 1
    assert site.listed()[sample['build_id']]['active'] is True
    assert site.index().search_page('circle', mode='lexical').total == 1


def test_sample_checks_a_changed_model_for_the_same_release_before_fetching_pages(site: Site, tsi: Tsi) -> None:
    active = site.built(version='2', activate=True)
    fetch = site.function('http', pages(SHAPES))
    provider = site.function('another', PROVIDER.replace('Provider()\n', 'Provider(64)\n'))
    file = site.deployment(fetch=fetch, provider=provider)

    result = tsi('sample', file, '--release', '2')

    assert active in result.failed(5, 'incompatible')
    assert import_module(fetch.partition(':')[0]).asked == []
    assert site.complete() == {active}


@pytest.mark.parametrize('empty', [False, True])
def test_a_multi_source_build_reports_which_source_contributed_no_records(site: Site, tsi: Tsi, empty: bool) -> None:
    file = site.deployment(sources=['colours.toml', 'shapes.toml'])
    colours = site.records({'R': 'red'}, 'colours.jsonl')
    shapes = site.records({} if empty else {'C': 'circle'}, 'shapes.jsonl')

    result = tsi(
        'build',
        file,
        '--sample',
        '--records',
        f'colours={colours}',
        '--records',
        f'shapes={shapes}',
        '--release',
        'colours=1',
        '--release',
        'shapes=1',
    )

    manifest = result.succeeded()
    assert manifest['counts']['records'] == (1 if empty else 2)
    assert {release['source'] for release in manifest['releases']} == {'colours', 'shapes'}
    reported = [event['details'] for event in result.events if event['event'] == 'index_sources_without_records']
    assert reported == ([{'build_id': manifest['build_id'], 'sources': ['shapes']}] if empty else [])


@pytest.mark.parametrize(
    ('in_file', 'argument', 'earlier'),
    [(None, None, 1), ('2', None, 2), ('2', '1', 1), (None, '2', 2)],
    ids=['neither', 'file', 'argument-over-file', 'argument'],
)
def test_an_activation_keeps_as_many_earlier_builds_as_the_argument_or_else_the_file_says(
    site: Site, tsi: Tsi, in_file: str | None, argument: str | None, earlier: int
) -> None:
    builds = [site.built()]
    _ = site.index().activate(builds[0])
    builds.append(site.built())
    _ = site.index().activate(builds[1], keep=2)
    builds.append(site.built())
    file = site.deployment(keep=in_file)

    _ = tsi('activate', file, builds[2], *([] if argument is None else ['--keep', argument])).succeeded()

    assert site.complete() == set(builds[2 - earlier :])


def test_the_binding_and_the_admission_are_those_of_the_ranking_of_the_file(site: Site, tsi: Tsi) -> None:
    build_id = site.built(kind='production', activate=True)
    file = site.deployment(ranking=(0.7, 0.3), sources=None, provider=None)

    bound = tsi('binding', file, build_id).succeeded()
    [status] = tsi('list', file).succeeded()

    assert bound == site.index(Ranking(lexical_weight=0.7, vector_weight=0.3)).evaluation_binding(build_id)
    assert bound['ranking']['lexical_weight'] == 0.7
    assert status['admitted'] is False


def test_a_build_asks_the_provider_of_the_operator_which_texts_it_shortened(site: Site, tsi: Tsi) -> None:
    method = """
    def shortened(self, texts):
        self.longest_input = '4 characters'  # as if the tokenizer were loaded only now
        return [len(text) > 4 for text in texts]
"""
    _ = site.records(COLOURS)

    run = tsi('build', site.deployment(provider=site.function('limited', provider_with(method))), '--sample', *FILE)

    manifest = run.succeeded()
    counted = {'limit': '4 characters', 'kinds': {'name': 1}}  # green; red and blue are not longer than 4
    assert manifest['shortened'] == counted
    assert [event['details'] for event in run.events if event['event'] == 'index_texts_shortened'] == [
        {'build_id': manifest['build_id'], **counted}
    ]


# Check and evaluate: a result that is not good enough


@pytest.mark.parametrize(
    ('arguments', 'has_provider', 'exit_code', 'modes'),
    [
        ([], True, 0, ALL_MODES),
        (['--mode', 'vector'], True, 0, ALL_MODES),
        (['--without-provider'], True, 0, ['lexical']),
        (['--without-provider', '--mode', 'lexical'], True, 0, ['lexical']),
        (['--without-provider', '--mode', 'vector'], True, 5, ['lexical']),
        (['--without-provider', '--mode', 'hybrid'], True, 5, ['lexical']),
        ([], False, 0, ['lexical']),
        (['--mode', 'vector'], False, 5, ['lexical']),
    ],
    ids=['any', 'vector', 'without', 'lexical', 'no-vector', 'no-hybrid', 'none-named', 'none-named-vector'],
)
def test_check_gives_the_modes_and_ends_with_5_if_the_wanted_one_cannot_be_served(  # noqa: PLR0913, PLR0917
    site: Site, tsi: Tsi, arguments: list[str], has_provider: bool, exit_code: int, modes: list[str]
) -> None:
    build_id = site.built(activate=True)
    file = site.deployment(sources=None, provider='' if has_provider else None)

    run = tsi('check', file, *arguments)

    assert run.code == exit_code, run.err
    assert (run.result['manifest']['build_id'], run.result['modes']) == (build_id, modes)
    assert run.events == []


def test_an_evaluation_that_does_not_pass_prints_its_report_and_no_error_and_ends_with_5(site: Site, tsi: Tsi) -> None:
    build_id = site.built(kind='production')
    _ = site.judged(build_id, expected='Z')

    run = tsi('evaluate', site.deployment(evaluation='set.json'), build_id)

    assert run.code == 5, run.err
    assert (run.result['build_id'], run.result['passed']) == (build_id, False)
    assert all(event['event'] != 'error' for event in run.events)


# Compare: rankings on the questions of a file

MANY = {f'K{number:02}': f'colour K{number:02}' for number in range(12)}


def question_file(site: Site) -> str:
    """Questions in the current directory that equal no name, about enough records that both parts have some."""
    queries = [{'query': f'{key} colour', 'category': 'name', 'expected': [key]} for key in MANY]
    document = {'format': 1, 'version': 'questions-1', 'sources': ['colours'], 'queries': queries}
    _ = (site.work / 'questions.json').write_text(json.dumps(document))
    return 'questions.json'


@pytest.mark.parametrize('final', [False, True], ids=['first-part', 'final'])
def test_compare_prints_the_report_of_the_ranking_of_the_file_and_ends_with_0(
    site: Site, tsi: Tsi, final: bool
) -> None:
    build_id = site.built(MANY)
    questions = question_file(site)
    file = site.deployment(sources=None, ranking=(0.7, 0.3))

    run = tsi('compare', file, build_id, '--questions', questions, *(['--final'] if final else []))

    report = run.succeeded()
    index = site.index(Ranking(lexical_weight=0.7, vector_weight=0.3))
    judged = evaluation_sets.load_questions(site.work / questions)
    assert report == index.compare(build_id, judged, final=final)
    assert report['ranking']['lexical_weight'] == 0.7
    assert (report['final'] is not None) is final
    assert run.events == []


@pytest.mark.parametrize('content', [None, '{"format": 1}', 'not JSON'], ids=['absent', 'wrong', 'not-json'])
def test_compare_names_a_file_of_questions_that_is_missing_or_wrong(site: Site, tsi: Tsi, content: str | None) -> None:
    build_id = site.built(MANY)
    if content is not None:
        _ = (site.work / 'asked.json').write_text(content)

    run = tsi('compare', site.deployment(sources=None), build_id, '--questions', 'asked.json')

    assert (run.code, run.out) == (2, ''), run.err
    error = run.events[-1]
    assert error['code'] != 'invalid_call' and 'asked.json' in f'{error["message"]} {error["details"]}', error


# Only what a step needs is imported

WITHOUT_MODEL = {
    'list': ['list'],
    'activate': ['activate', 'next'],
    'rollback': ['rollback', 'active'],
    'discard': ['discard', 'next'],
    'binding': ['binding', 'active'],
    'check': ['check', '--without-provider'],
}


def broken_model(site: Site) -> tuple[str, Path]:
    """A provider module that leaves a mark when it is imported, and fails."""
    mark = site.work / 'imported'
    body = f'from pathlib import Path\nPath({str(mark)!r}).touch()\nraise RuntimeError("the model cannot be loaded")\n'
    return site.function('broken', body), mark


@pytest.mark.parametrize('step', WITHOUT_MODEL.values(), ids=WITHOUT_MODEL)
def test_a_step_that_needs_no_model_works_with_a_provider_that_cannot_be_imported(
    site: Site, tsi: Tsi, step: list[str]
) -> None:
    _ = site.built(activate=True)
    builds = {'active': site.built(activate=True), 'next': site.built()}
    provider, mark = broken_model(site)
    file = site.deployment(provider=provider)
    name, *rest = step

    run = tsi(name, file, *[builds.get(one, one) for one in rest])

    _ = run.succeeded()
    assert not mark.exists()


def test_check_imports_the_provider_that_the_file_names(site: Site, tsi: Tsi) -> None:
    _ = site.built(activate=True)
    provider, mark = broken_model(site)

    run = tsi('check', site.deployment(provider=provider))

    message = run.failed(4, 'operator_function')
    assert provider in message and 'RuntimeError' in message
    assert 'the model cannot be loaded' not in run.out + run.err
    assert mark.exists()


# The vectors of a build


def test_export_writes_a_new_folder_and_prints_it_with_the_manifest_without_loading_the_model(
    site: Site, tsi: Tsi
) -> None:
    build_id = site.built()
    provider, mark = broken_model(site)

    result = tsi('export', site.deployment(provider=provider), build_id, '--to', 'out').succeeded()

    assert result.keys() == {'folder', 'manifest'}
    assert Path(result['folder']).resolve() == (site.work / 'out').resolve()
    assert result['manifest'] == site.listed()[build_id]['manifest']
    lines = (site.work / 'out' / 'texts.jsonl').read_text(encoding='utf-8').splitlines()
    assert [json.loads(line)['text'] for line in lines] == ['blue', 'green', 'red']  # in the order of the keys
    held = np.array(HashingEmbeddingProvider().embed(['blue', 'green', 'red']), dtype=np.float32)
    np.testing.assert_allclose(np.load(site.work / 'out' / 'vectors.npy'), held, atol=1e-6, rtol=0)
    assert not mark.exists()


# The folder that is asked for, what is made there before, and the reason in the words of the system.
NO_NEW_FOLDER = {
    'folder-there': ('out', 'out/', 'exist'),
    'file-there': ('out', 'out', 'exist'),
    'no-parent': ('absent/out', None, 'No such file'),
    'parent-is-a-file': ('file/out', 'file', 'Not a directory'),
    'parent-is-locked': ('locked/out', 'locked/', 'denied'),
}


@pytest.mark.parametrize('name', ['v1:2@home.sqlite3', '2026-12-24T10:15@host.sqlite3', 'my password = x.sqlite3'])
def test_a_file_that_is_there_is_no_address_whatever_its_name_is(site: Site, tsi: Tsi, name: str) -> None:
    _ = site.built()
    _ = site.store.rename(site.etc / name)
    file = site.etc / 'odd.toml'
    _ = file.write_text(f'format = 1\n[store]\nkind = "sqlite"\npath = "{name}"\n')

    assert len(tsi('list', str(file)).succeeded()) == 1


def test_a_disk_with_a_letter_is_no_address() -> None:
    assert not is_no_file('C:\\data\\a@b.sqlite3', Path())


ENDLESS = {
    'embed': """
    def embed(self, texts):
        while True:
            yield [1.0, 0.0]
""",
    'shortened': """
    def shortened(self, texts):
        while True:
            yield True
""",
}


@pytest.mark.parametrize('method', ENDLESS.values(), ids=ENDLESS)
def test_an_answer_of_the_model_without_an_end_ends_the_step(site: Site, tsi: Tsi, method: str) -> None:
    file = site.deployment(provider=site.function('endless', provider_with(method)))

    message = tsi('build', file, '--sample', '--records', site.records(COLOURS), '--release', '1').failed(
        5, 'incompatible'
    )

    assert 'unexpected' in message


REFILLED = """
    def embed(self, texts):
        row = [0.0] * 128
        for vector in super().embed(texts):
            row[:] = vector
            yield row
"""


def test_a_provider_may_fill_one_row_again_for_each_text(site: Site) -> None:
    provider = site.function('refills', provider_with(REFILLED))

    code = main(
        ['build', site.deployment(provider=provider), '--sample', '--records', site.records(COLOURS), '--release', '1']
    )

    assert code == 0
    index = SemanticIndex(SqliteStore(site.store))
    [status] = index.list_builds()
    vectors = list(index.read_vectors(status.manifest.build_id))
    [*expected] = HashingEmbeddingProvider().embed([one.text for one in vectors])
    assert len(vectors) > 2
    for one, vector in zip(vectors, expected, strict=True):
        assert one.vector.tolist() == pytest.approx(vector, abs=1e-6)


CHANGING = """
    def __init__(self):
        super().__init__()
        self.revision = None

    def embed(self, texts):
        for number, vector in enumerate(super().embed(texts)):
            self.revision = f'v{number}'
            yield vector
"""


def test_a_provider_whose_revision_changes_between_the_vectors_ends_the_build(site: Site, tsi: Tsi) -> None:
    file = site.deployment(provider=site.function('changing', provider_with(CHANGING)))

    message = tsi('build', file, '--sample', '--records', site.records(COLOURS), '--release', '1').failed(
        5, 'incompatible'
    )

    assert 'The model changed' in message


REPLACED = """
    left, used, shown = {reading}, set(), set()

    def now(self):
        return 'v1' if Provider.left > 0 else 'v2'

    @property
    def revision(self):
        Provider.left -= 1
        found = self.now() if self.used else None
        self.shown.add(found)
        return found

    @revision.setter
    def revision(self, value):
        pass

    def embed(self, texts):
        self.used.add(self.now())
        return super().embed(texts)
"""


def test_a_build_of_a_deployment_never_names_another_model_than_that_of_its_vectors(site: Site, tsi: Tsi) -> None:
    records, codes = site.records(COLOURS), set[int]()
    for reading in range(1, 30):
        name = site.function(f'replaced{reading}', provider_with(REPLACED.format(reading=reading)))
        run = tsi('build', site.deployment(provider=name), '--sample', '--records', records, '--release', '1')
        codes.add(run.code)
        if run.code == 0:
            model = import_module(name.partition(':')[0]).Provider
            built = {one.manifest.embedding for one in SemanticIndex(SqliteStore(site.store)).list_builds()}
            assert {one and one.revision for one in built} == model.used or not model.used & model.shown, reading
            site.store.unlink()

    assert codes == {0, 5}


@pytest.mark.parametrize(('folder', 'there', 'reason'), NO_NEW_FOLDER.values(), ids=NO_NEW_FOLDER)
def test_export_to_a_folder_that_cannot_be_made_ends_with_2_and_says_why(
    site: Site, tsi: Tsi, folder: str, there: str | None, reason: str
) -> None:
    build_id = site.built()
    file = site.deployment()
    if there is not None and there.endswith('/'):
        (site.work / there).mkdir()
    elif there is not None:
        _ = (site.work / there).write_text('kept')
    locked = site.work / 'locked'
    if locked.exists():
        locked.chmod(0o500)
    before = sorted(site.work.rglob('*'))

    run = tsi('export', file, build_id, '--to', folder)

    if locked.exists():
        locked.chmod(0o700)
    assert (run.code, run.out) == (2, ''), run.err
    error = run.events[-1]
    said = ' '.join([error['message'], *map(str, error['details'].values())])
    assert error['event'] == 'error' and folder in said and reason.lower() in said.lower(), said
    assert sorted(site.work.rglob('*')) == before
    assert there is None or there.endswith('/') or (site.work / there).read_text() == 'kept'


# What goes to which stream


def test_what_a_function_of_the_operator_prints_goes_to_standard_error(site: Site, tsi: Tsi) -> None:
    method = """
    def embed(self, texts):
        print('printed-by-embed')
        return super().embed(texts)
"""
    provider = provider_with(method, before="print('printed-by-import')")
    fetch = pages(COLOURS, before_answer="    print('printed-by-fetch')")
    file = site.deployment(provider=site.function('loud', provider), fetch=site.function('http', fetch))

    run = tsi('build', file, '--sample')

    assert run.succeeded()['counts']['records'] == 3
    for text in ('printed-by-import', 'printed-by-embed', 'printed-by-fetch'):
        assert text in run.err


# Wrong calls

ONE_SOURCE = ['colours.toml']
TWO_SOURCES = ['colours.toml', 'shapes.toml']
FILE = ['--records', 'records.jsonl', '--release', '1']
NAMED = ['--records', 'colours=records.jsonl', '--release', 'colours=1']
WRONG_SOURCES = {
    'records-without-source-of-two': (TWO_SOURCES, FILE, '--records', 'colours, shapes'),
    'release-without-source-of-two': (TWO_SOURCES, ['--release', '1'], '--release', 'colours, shapes'),
    'records-of-unknown': (
        ONE_SOURCE,
        ['--records', 'other=records.jsonl', '--release', 'other=1'],
        '--records',
        'colours',
    ),
    'release-without-value': (
        ONE_SOURCE,
        ['--records', 'records.jsonl', '--release', 'colours='],
        '--release needs',
        'colours',
    ),
    'release-of-unknown': (ONE_SOURCE, [*FILE, '--release', 'other=1'], '--release', 'colours'),
    'retrieved-of-unknown': (ONE_SOURCE, [*FILE, '--retrieved', f'other={RETRIEVED}'], '--retrieved', 'colours'),
    'records-twice': (TWO_SOURCES, [*NAMED, '--records', 'colours=records.jsonl'], '--records', 'colours'),
    'release-twice': (ONE_SOURCE, [*FILE, '--release', 'colours=2'], '--release', 'colours'),
    'retrieved-twice': (
        ONE_SOURCE,
        [*FILE, '--retrieved', RETRIEVED, '--retrieved', f'colours={RETRIEVED}'],
        '--retrieved',
        'colours',
    ),
    'file-without-release': (ONE_SOURCE, ['--records', 'records.jsonl'], '--release', 'colours'),
    'retrieved-without-file': (ONE_SOURCE, ['--release', '1', '--retrieved', RETRIEVED], '--records', 'colours'),
}


@pytest.mark.parametrize('step', ['build', 'sample'])
@pytest.mark.parametrize(('sources', 'arguments', 'option', 'named'), WRONG_SOURCES.values(), ids=WRONG_SOURCES)
def test_arguments_that_do_not_fit_the_sources_are_a_wrong_call(  # noqa: PLR0913, PLR0917
    site: Site, tsi: Tsi, step: str, sources: list[str], arguments: list[str], option: str, named: str
) -> None:
    file = site.deployment(sources=sources, fetch=site.function('http', pages(SHAPES)))
    _ = site.records(COLOURS)

    message = tsi(step, file, *arguments).failed(2, 'invalid_call')

    assert message.startswith(f'{option} ') and named in message
    assert not site.store.exists()


@pytest.mark.parametrize(
    ('arguments', 'pages_of_shapes', 'exit_code', 'code'),
    [
        (['--retrieved', 'shapes=2026-01-05'], True, 2, 'invalid_call'),
        (['--retrieved', 'shapes=yesterday'], True, 2, 'invalid_call'),
        ([], False, 2, 'invalid_configuration'),
    ],
    ids=['time-without-zone', 'no-time', 'no-pages'],
)
def test_what_is_wrong_for_the_second_source_is_told_before_the_first_is_read(  # noqa: PLR0913, PLR0917
    site: Site, tsi: Tsi, arguments: list[str], pages_of_shapes: bool, exit_code: int, code: str
) -> None:
    fetch = site.function('http', pages(COLOURS))
    file = site.deployment(sources=TWO_SOURCES, fetch=fetch)
    _ = site.records(SHAPES)
    if pages_of_shapes:
        arguments = ['--records', 'shapes=records.jsonl', '--release', 'shapes=1', *arguments]
    else:
        path = site.etc / 'shapes.toml'
        _ = path.write_text(path.read_text().split('[release]')[0])

    message = tsi('build', file, *arguments).failed(exit_code, code)

    assert 'shapes' in message
    asked = import_module(fetch.partition(':')[0]).asked
    assert asked == []


@pytest.mark.parametrize(
    ('retrieved', 'reason'), [('2026-01-05', 'time zone'), ('yesterday', 'ISO 8601')], ids=['no-zone', 'no-time']
)
def test_a_time_of_retrieval_that_is_refused_says_why(site: Site, tsi: Tsi, retrieved: str, reason: str) -> None:
    _ = site.records(COLOURS)

    message = tsi('build', site.deployment(), *FILE, '--retrieved', retrieved).failed(2, 'invalid_call')

    assert '--retrieved' in message and reason in message


def test_a_source_without_a_release_section_is_read_from_its_pages_if_the_release_is_named(
    site: Site, tsi: Tsi
) -> None:
    path = site.etc / 'colours.toml'
    before, _, after = path.read_text().partition('[release]')
    _ = path.write_text(before + '[pages]' + after.partition('[pages]')[2])
    file = site.deployment(fetch=site.function('http', pages(COLOURS)))

    message = tsi('build', file, '--sample').failed(2, 'invalid_configuration')
    named = tsi('build', file, '--sample', '--release', '7').succeeded()

    assert 'colours' in message and '--release' in message
    assert [release['version'] for release in named['releases']] == ['7']


WRONG_CALLS = {
    'nothing': [],
    'unknown-step': ['destroy', 'FILE'],
    'no-file': ['list'],
    'no-build-id': ['activate', 'FILE'],
    'one-argument-too-many': ['list', 'FILE', 'more'],
    'unknown-option': ['list', 'FILE', '--force'],
    'unknown-mode': ['check', 'FILE', '--mode', 'fuzzy'],
    'keep-zero': ['activate', 'FILE', 'ID', '--keep', '0'],
    'keep-text': ['activate', 'FILE', 'ID', '--keep', 'all'],
    'abbreviated-option': ['check', 'FILE', '--without'],
    'export-without-a-folder': ['export', 'FILE', 'ID'],
    'compare-without-questions': ['compare', 'FILE', 'ID'],
}
# What the message of a wrong call has to name.
TOLD = {'keep-zero': '--keep', 'export-without-a-folder': '--to', 'compare-without-questions': '--questions'}


@pytest.mark.parametrize(('case', 'arguments'), WRONG_CALLS.items(), ids=WRONG_CALLS)
def test_a_wrong_call_returns_2_with_an_error_line(site: Site, tsi: Tsi, case: str, arguments: list[str]) -> None:
    _ = site.built(activate=True)
    given = {'FILE': site.deployment(), 'ID': site.built()}

    run = tsi(*[given.get(one, one) for one in arguments])

    message = run.failed(2, 'invalid_call')
    assert len(run.events) == 1  # no traceback before it
    assert TOLD.get(case, '') in message


@pytest.mark.parametrize(
    'arguments',
    [['--help'], ['build', '--help'], ['check', '--help'], ['activate', '--help']],
    ids=['command', 'build', 'check', 'activate'],
)
def test_help_is_printed_and_ends_with_0(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as ended:
        _ = main(arguments)

    assert ended.value.code == 0
    assert 'usage' in capsys.readouterr().out.lower()


# What a step with records shows and explains.
RECORDS = ['--records [SOURCE=]FILE', '--release [SOURCE=]VERSION', '--retrieved [SOURCE=]TIME']
EXPLAINED = ['json lines', 'for a file it is needed', 'was retrieved']
# The arguments, what is shown as it is written, and what is explained in some words.
HELP = {
    'tsi': ([], ['usage: tsi [-h] step '], ['build, evaluate and serve an index', 'list all builds']),
    'list': (['list'], ['usage: tsi list '], ['list all builds', 'the deployment file', 'traceback']),
    'activate': (['activate'], [' deployment build '], ['the id of a build', 'earlier builds stay']),
    'check': (['check'], [], ['mode that is needed', 'not load the model']),
    'build': (['build'], RECORDS, ['needs no evaluation', *EXPLAINED]),
    'sample': (['sample'], RECORDS, EXPLAINED),
    'export': (['export'], ['--to FOLDER'], ['a folder that is not there']),
    'compare': (['compare'], ['--questions FILE'], ['questions with their answers', 'half that was set aside']),
}


@pytest.mark.parametrize(('arguments', 'shown', 'explained'), HELP.values(), ids=HELP)
def test_the_help_names_the_command_its_arguments_and_what_they_are_for(
    arguments: list[str],
    shown: list[str],
    explained: list[str],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv('FORCE_COLOR', raising=False)
    monkeypatch.setenv('NO_COLOR', '1')
    with pytest.raises(SystemExit):
        _ = main([*arguments, '--help'])

    said = ' '.join(capsys.readouterr().out.split())
    assert [text for text in shown if text not in said] == []
    assert [text for text in explained if text not in said.lower()] == []


def test_without_arguments_in_the_call_those_of_the_process_are_read(
    site: Site, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    build_id = site.built()
    monkeypatch.setattr(sys, 'argv', ['tsi', 'list', site.deployment()])

    assert main() == 0

    assert [status['manifest']['build_id'] for status in json.loads(capsys.readouterr().out)] == [build_id]


# The deployment, source and set files

SQLITE = 'kind = "sqlite"\npath = "index.sqlite3"'
POSTGRES = 'kind = "postgresql"\nschema = "terms"\nrole = "owner"\nconnect = "operator.database:connect"'
OPENSEARCH = 'kind = "opensearch"\nprefix = "terms"\nsend = "operator.search:send"'
HEAD = f'format = 1\n[store]\n{SQLITE}\n'


def with_top(line: str) -> str:
    return HEAD.replace('[store]', f'{line}\n[store]')


WRONG_DEPLOYMENTS = {
    'not-toml': 'format = ',
    'no-format': HEAD.replace('format = 1\n', ''),
    'format-2': HEAD.replace('format = 1', 'format = 2'),
    'format-text': HEAD.replace('format = 1', 'format = "1"'),
    'format-true': HEAD.replace('format = 1', 'format = true'),
    'no-store': 'format = 1\n',
    'no-kind': 'format = 1\n[store]\npath = "index.sqlite3"\n',
    'unknown-kind': 'format = 1\n[store]\nkind = "files"\npath = "index.sqlite3"\n',
    'sqlite-without-path': 'format = 1\n[store]\nkind = "sqlite"\n',
    'sqlite-with-an-address': HEAD.replace(SQLITE, 'kind = "sqlite"\npath = "postgresql://me:word@db.test/x"'),
    'sqlite-with-schema': HEAD + 'schema = "terms"\n',
    'sqlite-with-connect': HEAD + 'connect = "operator.database:connect"\n',
    'postgresql-without-schema': f'format = 1\n[store]\n{POSTGRES}\n'.replace('schema = "terms"\n', ''),
    'postgresql-without-connect': 'format = 1\n[store]\nkind = "postgresql"\nschema = "terms"\nrole = "owner"\n',
    'postgresql-without-role': f'format = 1\n[store]\n{POSTGRES}\n'.replace('role = "owner"\n', ''),
    'sqlite-with-role': HEAD + 'role = "owner"\n',
    'sqlite-with-statement-timeout': HEAD + 'statement_timeout = 5\n',
    'opensearch-with-role': f'format = 1\n[store]\n{OPENSEARCH}\nrole = "owner"\n',
    'opensearch-with-statement-timeout': f'format = 1\n[store]\n{OPENSEARCH}\nstatement_timeout = 5\n',
    'postgresql-with-path': f'format = 1\n[store]\n{POSTGRES}\npath = "index.sqlite3"\n',
    'postgresql-with-send': f'format = 1\n[store]\n{POSTGRES}\nsend = "operator.search:send"\n',
    'opensearch-without-prefix': f'format = 1\n[store]\n{OPENSEARCH}\n'.replace('prefix = "terms"\n', ''),
    'opensearch-without-send': 'format = 1\n[store]\nkind = "opensearch"\nprefix = "terms"\n',
    'opensearch-with-connect': f'format = 1\n[store]\n{OPENSEARCH}\nconnect = "operator.database:connect"\n',
    'prefix-name': f'format = 1\n[store]\n{OPENSEARCH}\n'.replace('"terms"', '"Terms"'),
    'provider-with-send': f'format = 1\nprovider = "operator.search:model"\n[store]\n{OPENSEARCH}\n',
    'keep-zero': with_top('keep = 0'),
    'keep-negative': with_top('keep = -1'),
    'keep-float': with_top('keep = 1.0'),
    'keep-text': with_top('keep = "1"'),
    'keep-true': with_top('keep = true'),
    'one-weight': HEAD + '[ranking]\nlexical_weight = 1.0\n',
    'weights-sum': HEAD + '[ranking]\nlexical_weight = 0.9\nvector_weight = 0.9\n',
    'weight-text': HEAD + '[ranking]\nlexical_weight = "1"\nvector_weight = 0\n',
    'sources-text': with_top('sources = "a.toml"'),
    'sources-number': with_top('sources = [1]'),
    'schema-name': f'format = 1\n[store]\n{POSTGRES}\n'.replace('"terms"', '"no name"'),
    'unknown-kind-with-connect': f'format = 1\n[store]\n{POSTGRES}\n'.replace('"postgresql"', '"mysql"'),
    'function-without-colon': with_top('provider = "operator.model"'),
    'function-without-module': with_top('provider = ":make"'),
    'function-without-name': with_top('fetch = "operator.http:"'),
    'provider-with-fetch': with_top('provider = "operator.one:model"\nfetch = "operator.one:fetch"'),
    'provider-with-connect-below': (
        f'format = 1\nprovider = "operator.database:model"\n[store]\n{POSTGRES}\n'.replace(
            'operator.database:connect', 'operator.database.pool:connect'
        )
    ),
    'provider-with-connect': f'format = 1\nprovider = "operator.database:model"\n[store]\n{POSTGRES}\n',
}


@pytest.mark.parametrize('content', WRONG_DEPLOYMENTS.values(), ids=WRONG_DEPLOYMENTS)
def test_a_wrong_deployment_file_is_refused_and_named(site: Site, tsi: Tsi, content: str) -> None:
    _ = (site.etc / 'wrong.toml').write_text(content)

    message = tsi('list', '../etc/wrong.toml').failed(2, 'invalid_configuration')

    assert 'wrong.toml' in message
    assert not site.store.exists()


@pytest.mark.parametrize(
    ('content', 'key'),
    [
        ('format = 1\nstore = 1\n', 'store'),
        ('format = 1\n[store]\nkind = " "\n', 'store.kind'),
        ('format = 1\n[store]\nkind = "sqlite"\n', 'store.path'),
        ('format = 1\n[store]\nkind = "sqlite"\npath = 3\n', 'store.path'),
        ('format = 1\n[store]\nkind = "sqlite"\npath = "postgresql://db.test/x"\n', 'store.path'),
        ('format = 1\n[store]\nkind = "sqlite"\npath = "postgresql:/me:word@db.test/x"\n', 'store.path'),
        ('format = 1\n[store]\nkind = "sqlite"\npath = "me:word@db.test/x"\n', 'store.path'),
        ('format = 1\n[store]\nkind = "sqlite"\npath = "host=db.test password=word"\n', 'store.path'),
        (with_top('sources = ["a.toml", "https://me:word@db.test/x"]'), 'sources[1]'),
        ('format = 1\n[store]\nkind = "sqlite"\npath = "me:wo/rd@db.test/x"\n', 'store.path'),
        ('format = 1\n[store]\nkind = "sqlite"\npath = "PGPASSWORD=word"\n', 'store.path'),
        ('format = 1\n[store]\nkind = "sqlite"\npath = "server=x;pwd=word"\n', 'store.path'),
        (with_top('evaluation = "https://me:word@db.test/x"'), 'evaluation'),
        (f'format = 1\n[store]\n{POSTGRES}\n'.replace('"terms"', '"no name"'), 'store.schema'),
        ('format = 1\n[store]\nkind = "postgresql"\nschema = "terms"\nrole = "owner"\nconnect = 1\n', 'store.connect'),
        (
            'format = 1\n[store]\nkind = "postgresql"\nschema = "terms"\nrole = "owner"\nconnect = "x"\n',
            'store.connect',
        ),
        ('format = 1\n[store]\nkind = "opensearch"\nprefix = "terms"\n', 'store.send'),
        (f'format = 1\n[store]\n{OPENSEARCH}\n'.replace('"terms"', '"Terms"'), 'store.prefix'),
        (f'format = 1\n[store]\n{POSTGRES}\n'.replace('role = "owner"\n', ''), 'store.role'),
        (f'format = 1\n[store]\n{POSTGRES}\n'.replace('"owner"', '""'), 'store.role'),
        (f'format = 1\n[store]\n{POSTGRES}\n'.replace('"owner"', '"none"'), 'store.role'),
        (f'format = 1\n[store]\n{POSTGRES}\n'.replace('"owner"', '1'), 'store.role'),
        (f'format = 1\n[store]\n{POSTGRES}\n'.replace('"owner"', '"a%b"'), 'store.role'),
        (f'format = 1\n[store]\n{POSTGRES}\nstatement_timeout = "5"\n', 'store.statement_timeout'),
        (f'format = 1\n[store]\n{POSTGRES}\nstatement_timeout = true\n', 'store.statement_timeout'),
        (f'format = 1\n[store]\n{POSTGRES}\nstatement_timeout = 0\n', 'store.statement_timeout'),
        (f'format = 1\n[store]\n{POSTGRES}\nstatement_timeout = nan\n', 'store.statement_timeout'),
        (with_top('provider = " "'), 'provider'),
        (with_top('evaluation = 1'), 'evaluation'),
        (with_top('sources = [""]'), 'sources[0]'),
        (with_top('sources = ["a.toml", "b\\u0000.toml"]'), 'sources[1]'),
        (with_top('ranking = 1'), 'ranking'),
        (HEAD + '[ranking]\nlexical_weight = 1.0\n', 'ranking.vector_weight'),
        (HEAD + '[ranking]\nlexical_weight = "1"\nvector_weight = 0\n', 'ranking'),
        (HEAD + '[ranking]\nlexical_weight = 0.9\nvector_weight = 0.9\n', 'ranking'),
        ('format = 1\n[store]\nkind = "opensearch"\nprefix = "terms"\nsend = "x"\n', 'store.send'),
        (with_top('keep = 0'), 'keep'),
        (with_top('sources = "a.toml"'), 'sources'),
        (with_top('provider = "operator.one:model"\nfetch = "operator.one:fetch"'), 'provider'),
    ],
)
def test_the_message_names_the_key_at_fault(site: Site, tsi: Tsi, content: str, key: str) -> None:
    _ = (site.etc / 'wrong.toml').write_text(content)

    assert f'wrong.toml: {key} ' in tsi('list', '../etc/wrong.toml').failed(2, 'invalid_configuration').replace(
        f'{key}:', f'{key} '
    )


def test_sqlite_store_path_must_name_a_file(site: Site, tsi: Tsi) -> None:
    _ = (site.etc / 'wrong.toml').write_text('format = 1\n[store]\nkind = "sqlite"\npath = "/"\n')

    message = tsi('list', '../etc/wrong.toml').failed(2, 'invalid_configuration')

    assert 'wrong.toml: store.path' in message


def on_the_server(address: str, settings: str = '') -> str:
    """A module whose function connects to the test server."""
    return f"""
from postgres_client import connect

def make():
    return connect({address!r}{settings})
"""


@pytest.mark.parametrize('limit', ['', 'statement_timeout = 30\n', 'statement_timeout = 1.5\n'])
def test_the_role_of_the_deployment_file_is_the_one_of_the_store(site: Site, tsi: Tsi, limit: str) -> None:
    name = site.function('database', on_the_server(server()))
    role = f'tsi_test_{uuid.uuid4().hex}'
    store = f'kind = "postgresql"\nschema = "terms"\nrole = "{role}"\n{limit}connect = "{name}"'

    message = tsi('list', site.deployment(store=store, provider=None)).failed(3, 'store_role')

    assert role in message


NOTING = """
sent = []

class DatabaseError(Exception):
    pass

class Connection:
    def commit(self):
        pass

    def rollback(self):
        pass

    def close(self):
        pass

    def cursor(self):
        return self

    def execute(self, query, values=()):
        sent.append(str(query))
        if 'client_encoding' not in sent[-1]:
            raise DatabaseError('the server went away')

    def fetchone(self):
        return ('UTF8',)

def make():
    return Connection()
"""


@pytest.mark.parametrize(
    ('limit', 'said'),
    [('', []), ('statement_timeout = 1.5\n', ['statement_timeout = 1500'])],
    ids=['no-limit', 'limit'],
)
def test_the_time_limit_of_the_deployment_file_is_sent_to_the_server(
    site: Site, tsi: Tsi, limit: str, said: list[str]
) -> None:
    name = site.function('database', NOTING)
    store = f'kind = "postgresql"\nschema = "terms"\nrole = "owner"\n{limit}connect = "{name}"'

    _ = tsi('list', site.deployment(store=store, provider=None)).failed(3, 'storage')

    sent = '\n'.join(import_module(name.partition(':')[0]).sent)
    assert 'SET LOCAL ROLE' in sent
    assert re.findall(r'statement_timeout = \d+', sent) == said


def test_the_time_limit_of_the_deployment_file_ends_a_statement(site: Site, tsi: Tsi) -> None:
    """The limit of the connection for a lock ends the wait if the store has none, as another error."""
    made = Server(server())
    schema = made.schema()
    try:
        _ = PostgresStore(made.connect, schema, role=OWNER).replace_catalog('{}', None)
        name = site.function('database', on_the_server(made.address, ", lock_timeout='5s'"))
        store = (
            f'kind = "postgresql"\nschema = "{schema}"\nrole = "{OWNER}"\nstatement_timeout = 0.3\nconnect = "{name}"'
        )
        with closing(connect(made.address)) as blocking:
            blocking.cursor().execute(f'LOCK TABLE {schema}.catalog')

            _ = tsi('list', site.deployment(store=store, provider=None)).failed(3, 'store_timeout')
    finally:
        made.close()


def test_an_unknown_kind_of_store_is_answered_with_the_kinds_that_there_are(site: Site, tsi: Tsi) -> None:
    _ = (site.etc / 'wrong.toml').write_text('format = 1\n[store]\nkind = "files"\n')

    message = tsi('list', '../etc/wrong.toml').failed(2, 'invalid_configuration')

    assert 'store.kind' in message and 'sqlite, postgresql or opensearch' in message


@pytest.mark.parametrize(
    'content',
    [
        with_top(f'password = "{SENTINEL}"'),
        HEAD + f'password = "{SENTINEL}"\n',
        HEAD + f'[ranking]\nlexical_weight = 0.5\nvector_weight = 0.5\npassword = "{SENTINEL}"\n',
    ],
    ids=['top', 'store', 'ranking'],
)
def test_an_unknown_key_is_refused_by_name_and_its_value_never_appears(site: Site, tsi: Tsi, content: str) -> None:
    _ = (site.etc / 'deployment.toml').write_text(content)

    run = tsi('list', '../etc/deployment.toml')

    assert 'password' in run.failed(2, 'invalid_configuration')
    assert SENTINEL not in run.out + run.err


def _no_source_file(site: Site) -> tuple[list[str], str]:
    return ['build', site.deployment(sources=['absent.toml']), *FILE], 'absent.toml'


def _wrong_source_file(site: Site) -> tuple[list[str], str]:
    _ = (site.etc / 'wrong.toml').write_text('format = 2\n')
    return ['build', site.deployment(sources=['wrong.toml']), *FILE], 'wrong.toml'


def _no_records_file(site: Site) -> tuple[list[str], str]:
    return ['build', site.deployment(), '--records', 'absent.jsonl', '--release', '1'], 'absent.jsonl'


def _locked_records_file(site: Site) -> tuple[list[str], str]:
    (site.work / 'records.jsonl').chmod(0)
    return ['build', site.deployment(), *FILE], 'records.jsonl'


def _no_set_file(site: Site) -> tuple[list[str], str]:
    return ['evaluate', site.deployment(evaluation='absent.json'), site.built()], 'absent.json'


def _wrong_set_file(site: Site) -> tuple[list[str], str]:
    _ = (site.etc / 'wrong.json').write_text('{"format": 1}')
    return ['evaluate', site.deployment(evaluation='wrong.json'), site.built()], 'wrong.json'


def _no_deployment_file(site: Site) -> tuple[list[str], str]:
    return ['list', 'absent-deployment.toml'], 'absent-deployment.toml'


@pytest.mark.parametrize(
    'make',
    [
        _no_deployment_file,
        _no_source_file,
        _wrong_source_file,
        _no_records_file,
        _locked_records_file,
        _no_set_file,
        _wrong_set_file,
    ],
    ids=['no-deployment', 'no-source', 'wrong-source', 'no-records', 'locked-records', 'no-set', 'wrong-set'],
)
def test_a_file_that_is_wrong_or_cannot_be_read_is_named(
    site: Site, tsi: Tsi, make: Callable[[Site], tuple[list[str], str]]
) -> None:
    _ = site.records(COLOURS)
    arguments, name = make(site)

    assert name in tsi(*arguments).failed(2, 'invalid_configuration')


LACKING = {
    'sources': ('build', {'sources': None}, FILE),
    'fetch': ('build', {'fetch': None}, ['--release', '1']),
    'provider': ('build', {'provider': None}, FILE),
    'evaluation': ('evaluate', {'evaluation': None}, ['ID']),
}


@pytest.mark.parametrize(('step', 'keys', 'arguments'), LACKING.values(), ids=LACKING)
def test_a_step_that_needs_what_the_file_does_not_name_ends_with_2(
    site: Site, tsi: Tsi, step: str, keys: dict[str, Any], arguments: list[str]
) -> None:
    build_id = site.built()
    _ = site.records(COLOURS)

    run = tsi(step, site.deployment(**keys), *[build_id if one == 'ID' else one for one in arguments])

    [key] = keys
    assert key in run.failed(2, 'invalid_configuration')
    assert site.complete() == {build_id}


# Refusals by a rule, and stores that cannot be used


def _not_evaluated(site: Site) -> list[str]:
    return ['activate', site.deployment(), site.built(kind='production')]


def _nothing_active(site: Site) -> list[str]:
    _ = site.built()
    return ['check', site.deployment()]


def _active_discarded(site: Site) -> list[str]:
    return ['discard', site.deployment(), site.built(activate=True)]


def _unknown_build(site: Site) -> list[str]:
    _ = site.built()
    return ['rebuild', site.deployment(), '0' * 32]


def _export_of_unknown_build(site: Site) -> list[str]:
    _ = site.built()
    return ['export', site.deployment(), '0' * 32, '--to', 'out']


def _sample_over_production(site: Site) -> list[str]:
    _ = site.built(kind='production', activate=True)
    return ['sample', site.deployment(), *FILE]


def _record_without_name(site: Site) -> list[str]:
    _ = (site.work / 'bad.jsonl').write_text('{"id": "R"}\n')
    return ['build', site.deployment(), '--records', 'bad.jsonl', '--release', '1']


def _page_without_total(site: Site) -> list[str]:
    fetch = site.function('http', 'def make(address):\n    return b"{}"\n')
    return ['build', site.deployment(fetch=fetch), '--release', '1']


def _set_of_another_release(site: Site) -> list[str]:
    build_id = site.built()
    _ = site.judged(build_id, releases=['9'])
    return ['evaluate', site.deployment(evaluation='set.json'), build_id]


def _another_model(site: Site) -> list[str]:
    _ = site.built(activate=True)
    body = PROVIDER.replace('Provider()\n', 'Provider(64)\n')
    return ['check', site.deployment(provider=site.function('other', body))]


REFUSALS = {
    'evaluation_required': _not_evaluated,
    'no_active_build': _nothing_active,
    'build_state': _active_discarded,
    'build_state-unknown': _unknown_build,
    'build_state-export': _export_of_unknown_build,
    'evaluation_required-sample': _sample_over_production,
    'invalid_record': _record_without_name,
    'invalid_page': _page_without_total,
    'calibration_mismatch': _set_of_another_release,
    'incompatible': _another_model,
}


@pytest.mark.parametrize(('case', 'make'), REFUSALS.items(), ids=REFUSALS)
def test_a_refusal_by_a_rule_ends_with_5_and_the_code_of_the_rule(
    site: Site, tsi: Tsi, case: str, make: Callable[[Site], list[str]]
) -> None:
    _ = site.records(COLOURS)

    _ = tsi(*make(site)).failed(5, case.partition('-')[0])


def schema(number: int) -> Callable[[Site], None]:
    def make(site: Site) -> None:
        _ = site.built()
        connection = sqlite3.connect(site.store)
        _ = connection.execute(f'PRAGMA user_version = {number}').fetchall()
        connection.close()

    return make


def _missing(site: Site) -> None:
    pass


def _damaged(site: Site) -> None:
    _ = site.store.write_bytes(b'this is no database\n' * 100)


UNUSABLE: dict[str, tuple[Callable[[Site], None], str, str]] = {
    'missing-list': (_missing, 'list', 'no_collection'),
    'missing-check': (_missing, 'check', 'no_collection'),
    'damaged': (_damaged, 'list', 'storage'),
    'older-schema': (schema(SCHEMA_VERSION - 1), 'list', 'unsupported_format'),
    'newer-schema': (schema(SCHEMA_VERSION + 1), 'list', 'unsupported_format'),
}


@pytest.mark.parametrize(('make', 'step', 'code'), UNUSABLE.values(), ids=UNUSABLE)
def test_a_store_that_cannot_be_used_ends_with_3_and_is_not_changed(
    site: Site, tsi: Tsi, make: Callable[[Site], None], step: str, code: str
) -> None:
    make(site)
    before = site.store.read_bytes() if site.store.exists() else None

    _ = tsi(step, site.deployment()).failed(3, code)

    assert (site.store.read_bytes() if site.store.exists() else None) == before


# Failures of the functions of the operator

MANY = {f'K{number:03}': f'name {number}' for number in range(70)}
TEXT = f'password={SENTINEL}'
SECRET = f'raise RuntimeError("{TEXT}")'
RAISES = f'def make():\n    {SECRET}\n'
EMBED_RAISES = f"""
    def embed(self, texts):
        {SECRET}
"""
EMBED_LATER = f"""
    def embed(self, texts):
        {SECRET}
        yield
"""
SHORTENED_RAISES = f"""
    def shortened(self, texts):
        {SECRET}
"""
SHORTENED_LATER = f"""
    def shortened(self, texts):
        {SECRET}
        yield
"""
REVISION_RAISES = f"""
    @property
    def revision(self):
        {SECRET}
"""
NO_IDENTITY = """
from terminology_semantic_index.embeddings import EmbeddingProvider

class Provider(EmbeddingProvider):
    def embed(self, texts):
        return [[1.0] for _ in texts]

def make():
    return Provider()
"""
FETCH_RAISES = f"""
def make(address):
    {SECRET}
"""
FAILING_FUNCTIONS = {
    'provider-no-module': ('provider', None, 'ModuleNotFoundError'),
    'provider-no-function': ('provider', 'other = 1\n', 'AttributeError'),
    'provider-import-raises': ('provider', SECRET, 'RuntimeError'),
    'provider-import-raises-an-error-of-the-package': (
        'provider',
        'from terminology_semantic_index.ingest import IngestError\n' + SECRET.replace('RuntimeError', 'IngestError'),
        'IngestError',
    ),
    'provider-raises': ('provider', RAISES, 'RuntimeError'),
    'provider-is-none-of-its-kind': ('provider', 'def make():\n    return object()\n', 'another kind'),
    'embed-raises': ('provider', provider_with(EMBED_RAISES), 'RuntimeError'),
    'embed-raises-later': ('provider', provider_with(EMBED_LATER), 'RuntimeError'),
    'embed-ends-the-process': (
        'provider',
        provider_with(EMBED_RAISES.replace('RuntimeError', 'SystemExit')),
        'SystemExit',
    ),
    'revision-raises': ('provider', provider_with(REVISION_RAISES), 'RuntimeError'),
    'shortened-raises': ('provider', provider_with(SHORTENED_RAISES), 'RuntimeError'),
    'shortened-raises-later': ('provider', provider_with(SHORTENED_LATER), 'RuntimeError'),
    'provider-without-identity': ('provider', NO_IDENTITY, 'AttributeError'),
    'fetch-is-no-function': ('fetch', 'make = 1\n', None),
    'fetch-gives-text': ('fetch', 'def make(address):\n    return "{}"\n', None),
    'fetch-no-module': ('fetch', None, 'ModuleNotFoundError'),
    'fetch-no-function': ('fetch', 'other = 1\n', 'AttributeError'),
    'fetch-import-raises': ('fetch', SECRET, 'RuntimeError'),
    'fetch-without-argument': ('fetch', RAISES, None),
    'provider-is-no-function': ('provider', 'make = 1\n', None),
    'fetch-call-raises': ('fetch', FETCH_RAISES, 'RuntimeError'),
    'fetch-is-cancelled': (
        'fetch',
        FETCH_RAISES.replace('raise ', 'import asyncio; raise asyncio.').replace('RuntimeError', 'CancelledError'),
        'CancelledError',
    ),
    'embed-is-cancelled': (
        'provider',
        provider_with(
            EMBED_RAISES.replace('raise ', 'import asyncio; raise asyncio.').replace('RuntimeError', 'CancelledError')
        ),
        'CancelledError',
    ),
    'fetch-import-raises-an-error-of-the-package': (
        'fetch',
        'from terminology_semantic_index.ingest import IngestError\n' + SECRET.replace('RuntimeError', 'IngestError'),
        'IngestError',
    ),
    'fetch-raises-an-error-of-the-package': (
        'fetch',
        'from terminology_semantic_index.ingest import IngestError\n'
        + FETCH_RAISES.replace('RuntimeError', 'IngestError'),
        'IngestError',
    ),
}
CALLED = {
    'provider': 'without arguments that returns an EmbeddingProvider',
    'fetch': 'takes an address and returns bytes',
}


@pytest.mark.parametrize(('key', 'body', 'kind'), FAILING_FUNCTIONS.values(), ids=FAILING_FUNCTIONS)
def test_a_failing_function_of_the_operator_ends_with_4_and_is_told_without_its_text(
    site: Site, tsi: Tsi, key: str, body: str | None, kind: str | None
) -> None:
    kept = site.built()
    name = f'{site.package}.absent:make' if body is None else site.function('failing', body)
    keys: dict[str, Any] = {key: name}
    arguments = ['--release', '1'] if key == 'fetch' else FILE
    _ = site.records(COLOURS)

    run = tsi('build', site.deployment(**keys), '--sample', *arguments)

    _ = run.failed(4, 'operator_function')
    line = run.events[-1]
    assert name in line['message'] and re.search(rf'failed with .*\b{kind or ""}\b', line['message'])
    assert CALLED[key] in line['details']['expected']
    assert SENTINEL not in run.out + run.err
    assert site.complete() == {kept}


# The request that failed: the sources, the arguments, when the function raises, and what is told about it.
KEY = 'KEY-do-not-repeat'
FAILED_REQUESTS = {
    'newest-release': (ONE_SOURCE, [], "'/releases' in address", 'colours', 'https://colours.test/releases', 1),
    'second-page': (ONE_SOURCE, [], "'from=2' in address", 'colours', 'https://colours.test/2/items', 3),
    'named-release': (
        ONE_SOURCE,
        ['--release', '1'],
        "'from=2' in address",
        'colours',
        'https://colours.test/1/items',
        2,
    ),
    'second-source': (
        TWO_SOURCES,
        [],
        "'shapes.test' in address and 'from=2' in address",
        'shapes',
        'https://shapes.test/2/items',
        3,
    ),
}


@pytest.mark.parametrize(
    ('sources', 'arguments', 'when', 'source', 'address', 'request_number'),
    FAILED_REQUESTS.values(),
    ids=FAILED_REQUESTS,
)
def test_a_request_that_the_function_cannot_fetch_is_named_without_its_query(  # noqa: PLR0913, PLR0917
    site: Site,
    tsi: Tsi,
    sources: list[str],
    arguments: list[str],
    when: str,
    source: str,
    address: str,
    request_number: int,
) -> None:
    for name in ('colours', 'shapes'):
        path = site.etc / f'{name}.toml'
        text = path.read_text().replace('items?', f'items?key={KEY}&')
        keyed = text.replace('/releases"', f'/releases?key={KEY}?v=1"')  # a query can hold a second question mark
        _ = path.write_text(keyed)
    raising = f'    if {when}:\n        raise OSError(f"{TEXT} at {{address}}")'
    fetch = site.function('http', pages(COLOURS, before_answer=raising))

    run = tsi('build', site.deployment(sources=sources, fetch=fetch), '--sample', *arguments)

    _ = run.failed(4, 'operator_function')
    assert KEY not in run.out + run.err and SENTINEL not in run.out + run.err
    line = run.events[-1]
    assert fetch in line['message'] and 'OSError' in line['message']
    assert address in line['message'] and source in line['message'].replace(address, '')
    told = {key: line['details'].get(key) for key in ('source', 'address', 'request')}
    assert told == {'source': source, 'address': address, 'request': request_number}
    assert CALLED['fetch'] in line['details']['expected']


def test_a_request_without_a_query_is_named_as_it_was_made(site: Site, tsi: Tsi) -> None:
    fetch = site.function('http', FETCH_RAISES)

    run = tsi('build', site.deployment(fetch=fetch), '--sample')

    _ = run.failed(4, 'operator_function')
    assert run.events[-1]['details']['address'] == 'https://colours.test/releases'


@pytest.mark.parametrize(
    ('key', 'body', 'reason'),
    [
        ('provider', 'make = 1\n', 'TypeError: it is no function'),
        ('fetch', 'def make(address):\n    return "{}"\n', 'TypeError: it returned no bytes'),
    ],
    ids=['no-function', 'no-bytes'],
)
def test_show_errors_says_what_a_function_of_the_operator_got_wrong(
    site: Site, tsi: Tsi, key: str, body: str, reason: str
) -> None:
    keys: dict[str, Any] = {key: site.function('failing', body)}
    arguments = ['--release', '1'] if key == 'fetch' else ['--records', site.records(COLOURS), '--release', '1']

    run = tsi('build', site.deployment(**keys), '--sample', *arguments, '--show-errors')

    assert run.code == 4, run.err
    assert reason in run.err


@pytest.mark.parametrize(
    ('error', 'exit_code', 'code'),
    [
        ('store.CatalogConflictError', 3, 'catalog_conflict'),
        ('errors.IndexStorageError', 3, 'storage'),
        ('errors.IndexCompatibilityError', 5, 'incompatible'),
    ],
)
def test_an_error_of_the_package_keeps_its_code_also_out_of_a_function(
    site: Site, tsi: Tsi, error: str, exit_code: int, code: str
) -> None:
    module, _, name = error.partition('.')
    method = f"""
    def embed(self, texts):
        from terminology_semantic_index import {module}
        error = {module}.{name}('the reason')
        error.details['cause'] = object()
        raise error
"""
    _ = site.records(COLOURS)
    call = ['build', site.deployment(provider=site.function('failing', provider_with(method))), *FILE]

    plain, shown = tsi(*call), tsi(*call, '--show-errors')

    assert 'the reason' in plain.failed(exit_code, code)
    assert plain.events[-1]['details']['cause'] == 'object'
    trace = '\n'.join(line for line in shown.err.splitlines() if not line.startswith('{'))  # without the events
    assert f'{name}: the reason' in trace


@pytest.mark.parametrize(
    ('details', 'unreadable'),
    [
        ("{(1, 2): 'x'}", 'TypeError'),
        ("float('nan')", 'ValueError'),
        ('[]; error.details["cause"].append(error.details)', 'ValueError'),
    ],
    ids=['key-no-text', 'not-a-number', 'holds-itself'],
)
def test_details_that_are_no_json_do_not_hide_the_error(site: Site, tsi: Tsi, details: str, unreadable: str) -> None:
    method = f"""
    def embed(self, texts):
        from terminology_semantic_index import errors
        error = errors.IndexCompatibilityError('the reason')
        error.details['cause'] = {details}
        raise error
"""
    _ = site.records(COLOURS)
    provider = site.function('failing', provider_with(method))

    run = tsi('build', site.deployment(provider=provider), *FILE)

    assert 'the reason' in run.failed(5, 'incompatible')
    assert run.events[-1]['details'] == {'unreadable': unreadable}


def test_a_model_that_changes_during_a_build_is_noticed(site: Site, tsi: Tsi) -> None:
    method = """
    def embed(self, texts):
        self.revision = f'after {getattr(self, "revision", "")}'
        return super().embed(texts)
"""
    _ = site.records(MANY)

    _ = tsi('build', site.deployment(provider=site.function('changing', provider_with(method))), *FILE).failed(
        5, 'incompatible'
    )


def test_a_model_that_changes_during_an_evaluation_is_noticed(site: Site, tsi: Tsi) -> None:
    build_id = site.built()
    _ = site.judged(build_id)
    method = """
    def embed_query(self, text):
        self.revision = 'another'
        return super().embed_query(text)
"""
    provider = site.function('changing', provider_with(method))

    _ = tsi('evaluate', site.deployment(provider=provider, evaluation='set.json'), build_id).failed(
        5, 'model_revision_mismatch'
    )


def test_a_query_that_the_provider_cannot_embed_ends_an_evaluation_with_4(site: Site, tsi: Tsi) -> None:
    build_id = site.built()
    _ = site.judged(build_id)
    method = f"""
    def embed_query(self, text):
        {SECRET}
"""
    provider = site.function('failing', provider_with(method))

    run = tsi('evaluate', site.deployment(provider=provider, evaluation='set.json'), build_id)

    message = run.failed(4, 'operator_function')
    assert provider in message and 'RuntimeError' in message
    assert SENTINEL not in run.out + run.err


def connecting(connect: str = 'pass', module: str = '') -> str:
    """A module with the function of the connection, which fails at one place with the password in the message."""
    return f"""
class DatabaseError(Exception):
    pass

class OperationalError(DatabaseError):
    pass

{module}

def make():
    {connect}
"""


CONNECTIONS = {
    'no-module': (None, 4, 'operator_function', 'ModuleNotFoundError'),
    'no-function': ('other = 1\n', 4, 'operator_function', 'AttributeError'),
    'import': (connecting(module=SECRET), 4, 'operator_function', 'RuntimeError'),
    'no-function-at-the-name': ('make = 1\n', 4, 'operator_function', 'returns a DB-API connection'),
    'function-that-makes-the-function': (
        connecting(connect='return lambda: None'),
        4,
        'operator_function',
        'without arguments that returns a DB-API connection',
    ),
    'connect': (connecting(connect=SECRET), 4, 'operator_function', 'RuntimeError'),
    'connect-gives-none': (connecting(), 4, 'operator_function', 'returns a DB-API connection'),
    'package-error': (
        connecting(
            connect=f'from terminology_semantic_index import errors; raise errors.IndexStorageError("{SENTINEL}")'
        ),
        3,
        'storage',
        'IndexStorageError',
    ),
    'locked': (
        connecting(
            connect=f'from terminology_semantic_index import errors; raise errors.StoreLockedError("{SENTINEL}")'
        ),
        3,
        'store_locked',
        'StoreLockedError',
    ),
    'locked-by-the-driver': (
        connecting(connect=f'error = OperationalError("{SENTINEL}"); error.sqlstate = "55P03"; raise error'),
        3,
        'store_locked',
        'OperationalError',
    ),
    'package-error-of-another-kind': (
        connecting(
            connect=f'from terminology_semantic_index import errors; raise errors.IndexStateError("{SENTINEL}")'
        ),
        4,
        'operator_function',
        'IndexStateError',
    ),
    'network-in-module': (
        connecting(module=SECRET.replace('RuntimeError', 'ConnectionError')),
        4,
        'operator_function',
        'ConnectionError',
    ),
    'driver-in-module': (
        connecting(module=SECRET.replace('RuntimeError', 'OperationalError')),
        3,
        'storage',
        'OperationalError',
    ),
    'driver': (
        connecting(connect=SECRET.replace('RuntimeError', 'OperationalError')),
        3,
        'storage',
        'OperationalError',
    ),
}


@pytest.mark.parametrize(('body', 'exit_code', 'code', 'kind'), CONNECTIONS.values(), ids=CONNECTIONS)
def test_a_failing_connection_is_told_by_its_type_and_never_by_its_message(  # noqa: PLR0913, PLR0917
    site: Site, tsi: Tsi, body: str | None, exit_code: int, code: str, kind: str
) -> None:
    name = f'{site.package}.absent:make' if body is None else site.function('database', body)
    store = f'kind = "postgresql"\nschema = "terms"\nrole = "owner"\nconnect = "{name}"'

    run = tsi('list', site.deployment(store=store, provider=None))

    message = run.failed(exit_code, code)
    assert name in message and kind in message
    assert SENTINEL not in run.out + run.err


def sending(send: str = 'pass', module: str = '') -> str:
    """A module with the function that sends a request."""
    return f"""
{module}

def make(method, path, body):
    {send}
"""


UNLUCKY = f'raise ConnectionResetError("password={SENTINEL}")'
STATED = 'takes a method, a path and a body and returns a status and bytes'
SENDERS = {
    'no-module': (None, 4, 'operator_function', 'ModuleNotFoundError'),
    'import': (sending(module=SECRET), 4, 'operator_function', 'RuntimeError'),
    'no-function-at-the-name': ('make = 1\n', 4, 'operator_function', STATED),
    'function-without-arguments': ('def make():\n    pass\n', 4, 'operator_function', STATED),
    'defect': (sending(SECRET), 4, 'operator_function', 'RuntimeError'),
    'exit': (sending('raise SystemExit(0)'), 4, 'operator_function', 'SystemExit'),
    'nothing-returned': (sending(), 4, 'operator_function', STATED),
    'text-returned': (sending('return 200, "{}"'), 4, 'operator_function', STATED),
    'no-answer': (sending(UNLUCKY), 3, 'storage', 'gave no answer: ConnectionResetError'),
    'refusal': (sending(f'return 401, b"password={SENTINEL}"'), 3, 'storage', '401'),
    'time-out': (sending(f'raise TimeoutError("password={SENTINEL}")'), 3, 'store_timeout', 'TimeoutError'),
}


@pytest.mark.parametrize(('body', 'exit_code', 'code', 'said'), SENDERS.values(), ids=SENDERS)
def test_a_request_that_fails_is_told_without_the_message_of_the_function(  # noqa: PLR0913, PLR0917
    site: Site, tsi: Tsi, body: str | None, exit_code: int, code: str, said: str
) -> None:
    name = f'{site.package}.absent:make' if body is None else site.function('search', body)
    store = f'kind = "opensearch"\nprefix = "terms"\nsend = "{name}"'

    run = tsi('list', site.deployment(store=store, provider=None))

    message = run.failed(exit_code, code)
    assert said in message + run.err
    assert SENTINEL not in run.out + run.err


def test_the_function_that_sends_gets_the_method_the_path_and_the_body_of_each_request(site: Site, tsi: Tsi) -> None:
    answering = """
asked.append((method, path, body))
if path == '/':
    return 200, b'{"version": {"distribution": "opensearch", "number": "3.10.1"}}'
if method == 'GET':
    return 404, b'{"found": false}'
return 500, b'{}'
"""
    name = site.function('search', sending(answering.strip().replace('\n', '\n    '), module='asked = []'))
    _ = site.records(COLOURS)

    run = tsi('build', site.deployment(store=OPENSEARCH_OF.format(name)), '--sample', *FILE)

    _ = run.failed(3, 'storage')
    asked = import_module(name.partition(':')[0]).asked
    read, write = asked[0], next(request for request in asked if request[0] == 'PUT')
    assert read[0] == 'GET' and read[1].startswith('/terms-catalog/') and read[2] is None
    assert write[1].startswith('/terms-') and json.loads(write[2])


def test_the_named_function_opens_a_connection_that_the_store_closes(site: Site, tsi: Tsi) -> None:
    connection = """
opened, closed = [], []

class DatabaseError(Exception):
    pass

class Connection:
    def commit(self):
        pass

    def rollback(self):
        pass

    def cursor(self):
        raise DatabaseError('the server went away')

    def close(self):
        closed.append(self)

def make():
    opened.append(Connection())
    return opened[-1]
"""
    name = site.function('database', connection)
    store = f'kind = "postgresql"\nschema = "terms"\nrole = "owner"\nconnect = "{name}"'

    message = tsi('list', site.deployment(store=store, provider=None)).failed(3, 'storage')

    module = import_module(name.partition(':')[0])
    assert 'PostgreSQL schema terms' in message
    assert module.closed == module.opened != []


LATE = """
class DatabaseError(Exception):
    pass

class Connection:
    def commit(self):
        pass

    def rollback(self):
        pass

    def cursor(self):
        return self

    def execute(self, *_):
        {raises}

    def close(self):
        pass

def make():
    return Connection()
"""


@pytest.mark.parametrize('at', ['autocommit', 'statement'])
def test_a_connection_that_connects_only_when_it_is_used_hides_the_text_of_the_driver(
    site: Site, tsi: Tsi, at: str
) -> None:
    raises = SECRET.replace('RuntimeError', 'DatabaseError')
    late = LATE.format(raises=raises if at == 'statement' else 'pass')
    if at == 'autocommit':
        late = late.replace(
            'def rollback(self):', f'@property\n    def autocommit(self):\n        {raises}\n\n    def rollback(self):'
        )
    name = site.function('database', late)

    call = ['list', site.deployment(store=POSTGRES_OF.format(name), provider=None)]

    run, shown = tsi(*call), tsi(*call, '--show-errors')

    assert 'DatabaseError' in run.failed(3, 'storage')
    assert SENTINEL not in run.out + run.err
    assert any(line.endswith(f'DatabaseError: {TEXT}') for line in shown.err.splitlines())
    assert SENTINEL not in shown.out + shown.err.splitlines()[-1]


def test_an_interrupt_while_the_arguments_are_read_ends_with_130(tsi: Tsi, monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(*_: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr('argparse.ArgumentParser.parse_known_args', interrupted)

    _ = tsi('list', 'deployment.toml').failed(130, 'interrupted')


def test_show_errors_ends_also_if_two_errors_name_each_other_as_their_cause(site: Site, tsi: Tsi) -> None:
    fetch = f"""
def make(address):
    try:
        {SECRET}
    except RuntimeError as first:
        try:
            raise OSError('again') from first
        except OSError as second:
            raise first from second
"""
    file = site.deployment(fetch=site.function('failing', fetch))

    run = tsi('build', file, '--sample', '--release', '1', '--show-errors')

    _ = run.failed(4, 'operator_function')
    assert TEXT in run.err


@pytest.mark.parametrize('error', ['SystemExit', 'CancelledError'])
def test_what_would_end_the_process_ends_it_with_a_last_line(site: Site, tsi: Tsi, error: str) -> None:
    raises = f'from asyncio import CancelledError; raise {error}("ended")'
    name = site.function('database', LATE.format(raises=raises))

    run = tsi('list', site.deployment(store=POSTGRES_OF.format(name), provider=None))

    assert error in run.failed(1, 'unexpected')
    assert 'Traceback (most recent call last):' in run.err and f'{error}: ended' in run.err


def test_show_errors_prints_also_the_error_that_a_function_left_out(site: Site, tsi: Tsi) -> None:
    fetch = f"""
def make(address):
    try:
        {SECRET}
    except RuntimeError:
        raise OSError('again') from None
"""
    file = site.deployment(fetch=site.function('failing', fetch))

    run = tsi('build', file, '--sample', '--release', '1', '--show-errors')

    _ = run.failed(4, 'operator_function')
    assert f'RuntimeError: {TEXT}' in run.err


# The errors of the functions, on request

POSTGRES_OF = 'kind = "postgresql"\nschema = "terms"\nrole = "owner"\nconnect = "{}"'
OPENSEARCH_OF = 'kind = "opensearch"\nprefix = "terms"\nsend = "{}"'
# The key of the file that names the function, its module, and how the call ends.
SHOWN = {
    'provider-import': ('provider', SECRET, 4, 'operator_function', 'RuntimeError'),
    'provider': ('provider', RAISES, 4, 'operator_function', 'RuntimeError'),
    'embed': ('provider', provider_with(EMBED_RAISES), 4, 'operator_function', 'RuntimeError'),
    'fetch': ('fetch', FETCH_RAISES, 4, 'operator_function', 'RuntimeError'),
    'connect': ('connect', connecting(connect=SECRET), 4, 'operator_function', 'RuntimeError'),
    'connect-driver': (
        'connect',
        connecting(connect=SECRET.replace('RuntimeError', 'OperationalError')),
        3,
        'storage',
        'OperationalError',
    ),
    'connect-time-limit': (
        'connect',
        connecting(connect=SECRET.replace('RuntimeError', 'TimeoutError')),
        3,
        'store_timeout',
        'TimeoutError',
    ),
    'send': ('send', sending(SECRET), 4, 'operator_function', 'RuntimeError'),
    'send-no-answer': ('send', sending(UNLUCKY), 3, 'storage', 'ConnectionResetError'),
}


@pytest.mark.parametrize(('key', 'body', 'exit_code', 'code', 'kind'), SHOWN.values(), ids=SHOWN)
def test_show_errors_prints_the_error_of_the_function_before_the_same_last_line(  # noqa: PLR0913, PLR0917
    site: Site, tsi: Tsi, key: str, body: str, exit_code: int, code: str, kind: str
) -> None:
    name = site.function('failing', body)
    if key in {'connect', 'send'}:
        store = (POSTGRES_OF if key == 'connect' else OPENSEARCH_OF).format(name)
        call = ['list', site.deployment(store=store, provider=None)]
    else:
        keys: dict[str, Any] = {key: name}
        arguments = ['--release', '1'] if key == 'fetch' else ['--records', site.records(COLOURS), '--release', '1']
        call = ['build', site.deployment(**keys), '--sample', *arguments]

    plain = tsi(*call)
    shown = tsi(*call, '--show-errors')

    _ = plain.failed(exit_code, code)
    assert (shown.code, shown.out) == (exit_code, ''), shown.err
    *before, last = shown.err.splitlines()
    assert last == plain.err.splitlines()[-1]
    assert 'Traceback (most recent call last):' in before
    assert any(line.endswith(f'{kind}: {TEXT}') for line in before), shown.err
    assert any('failing.py", line ' in line for line in before), shown.err
    assert SENTINEL not in plain.out + plain.err


# The arguments after the file, where ``active`` and ``next`` stand for builds.
EVERY_STEP = {
    'list': [],
    'check': [],
    'build': ['--sample', '--release', '2'],
    'binding': ['active'],
    'evaluate': ['active'],
    'compare': ['active', '--questions', 'questions.json'],
    'activate': ['next'],
    'rollback': ['active'],
    'discard': ['next'],
    'export': ['active', '--to', 'out'],
    'rebuild': ['active'],
    'sample': ['--release', '2'],
}


@pytest.mark.parametrize(('step', 'arguments'), EVERY_STEP.items(), ids=EVERY_STEP)
def test_every_step_accepts_show_errors_and_prints_no_more_if_no_function_fails(
    site: Site, tsi: Tsi, step: str, arguments: list[str]
) -> None:
    records = MANY if step == 'compare' else COLOURS
    _ = site.built(records, activate=True)
    builds = {'active': site.built(records, activate=True), 'next': site.built(records)}
    _ = site.judged(builds['active'], expected=next(iter(records)))
    _ = question_file(site)
    file = site.deployment(fetch=site.function('http', pages(records)), evaluation='set.json')
    call = [step, file, *[builds.get(one, one) for one in arguments]]

    run = tsi(*call, '--show-errors')

    _ = run.succeeded()
    _ = run.events  # every line of standard error is an event
    if step in {'list', 'check', 'binding', 'compare'}:
        assert run == tsi(*call)


# An interrupt, and what nobody expected

INTERRUPTED_EMBED = """
    def embed(self, texts):
        calls.append(None)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return super().embed(texts)
"""


@pytest.mark.parametrize('place', ['embed', 'fetch'])
def test_an_interrupted_build_ends_with_130_and_leaves_no_complete_build(site: Site, tsi: Tsi, place: str) -> None:
    kept = site.built()
    if place == 'embed':
        provider = site.function('interrupted', provider_with(INTERRUPTED_EMBED, before='calls = []'))
        file = site.deployment(provider=provider)
        arguments = ['--records', site.records(MANY), '--release', '1']
    else:
        interrupt = "    if 'from=2' in address:\n        raise KeyboardInterrupt"
        file = site.deployment(fetch=site.function('http', pages(COLOURS, before_answer=interrupt)))
        arguments = ['--release', '1']

    _ = tsi('build', file, '--sample', *arguments).failed(130, 'interrupted')

    assert site.complete() == {kept}


def test_a_number_of_the_model_that_fails_is_a_failure_of_its_function(site: Site, tsi: Tsi) -> None:
    method = """
    def embed(self, texts):
        class Odd:
            def __float__(self):
                raise RuntimeError('not a number after all')

        return [[Odd()] for _ in texts]
"""
    file = site.deployment(provider=site.function('odd', provider_with(method)))

    _ = tsi('build', file, '--sample', '--records', site.records(COLOURS), '--release', '1').failed(
        4, 'operator_function'
    )


def test_an_unexpected_exception_ends_with_1(
    site: Site, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_path: object) -> object:
        raise RuntimeError('a bug')

    monkeypatch.setattr(command, 'load_deployment', broken)

    assert main(['list', site.deployment(provider=None)]) == 1

    assert json.loads(capsys.readouterr().err.splitlines()[-1])['code'] == 'unexpected'


# The installed command


def test_the_package_installs_the_command_tsi() -> None:
    commands = entry_points(group='console_scripts', name='tsi')

    assert [command.value for command in commands] == ['terminology_semantic_index.command:main']


def run_module(site: Site, *arguments: str, stdout: int = subprocess.PIPE) -> subprocess.CompletedProcess[str]:
    environment = {key: value for key, value in os.environ.items() if key not in {'PYTHONPATH', 'PYTHONSAFEPATH'}}
    return subprocess.run(  # noqa: S603 - our own interpreter and arguments
        [sys.executable, '-P', '-m', 'terminology_semantic_index', *arguments],
        cwd=site.work,
        env=environment,
        stdout=stdout,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )


def test_the_module_is_the_command(site: Site) -> None:
    build_id = site.built()

    done = run_module(site, 'list', site.deployment(provider=None))

    assert done.returncode == 0, done.stderr
    assert [status['manifest']['build_id'] for status in json.loads(done.stdout)] == [build_id]


@pytest.mark.parametrize('closed', [True, False], ids=['closed-pipe', 'not-writable'])
def test_a_result_that_cannot_be_written_is_an_error_and_not_a_success(site: Site, closed: bool) -> None:
    _ = site.built()
    reading, writing = os.pipe()
    if closed:
        os.close(reading)
    else:
        os.close(writing)

    done = run_module(site, 'list', site.deployment(provider=None), stdout=writing if closed else reading)

    os.close(writing if closed else reading)
    assert done.returncode == 1, done.stderr
    line = json.loads(done.stderr.splitlines()[-1])
    assert (line['code'], line['details']) == ('unexpected', {})
    assert ('Broken pipe' if closed else 'Bad file descriptor') in line['message']


class Gone(StringIO):
    """The writing end of a pipe that nobody reads any more."""

    @override
    def write(self, text: str, /) -> int:
        raise BrokenPipeError('Broken pipe')


@pytest.mark.parametrize('stream', [Gone, lambda: None], ids=['broken', 'closed'])
def test_a_step_that_was_done_is_a_success_also_if_nobody_reads_the_events(
    site: Site, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, stream: Callable[[], Any]
) -> None:
    file = site.deployment()
    monkeypatch.setattr(sys, 'stderr', stream())

    code = main(['build', file, '--sample', '--records', site.records(COLOURS), '--release', '1'])

    assert (code, json.loads(capsys.readouterr().out)['counts']['records']) == (0, 3)


def test_a_character_that_standard_error_cannot_write_does_not_silence_the_step(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    talking = PROVIDER.replace(
        'def make():', 'import sys\n\ndef make():\n    print(sys.stderr.encoding)\n    print("\\u00e9")'
    )
    file = site.deployment(provider=site.function('talking', talking))
    written = BytesIO()
    monkeypatch.setattr(sys, 'stderr', TextIOWrapper(written, encoding='ascii', errors='strict', write_through=True))

    code = main(['build', file, '--sample', '--records', site.records(COLOURS), '--release', '1'])

    lines = written.getvalue().decode().splitlines()
    assert lines[0] == 'ascii'
    assert (code, json.loads(lines[-1])['code']) == (4, 'operator_function')


class Unread(StringIO):
    """Takes a text into its buffer, and finds out only later that nobody reads it."""

    @override
    def flush(self) -> None:
        raise BrokenPipeError('Broken pipe')


def test_a_rest_that_nobody_reads_any_more_does_not_change_the_exit_code(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = site.deployment(
        provider=site.function(
            'short', PROVIDER.replace('def make():', 'import sys\n\ndef make():\n    sys.stderr.write(".")')
        )
    )
    unread = Unread()
    monkeypatch.setattr(sys, 'stderr', unread)

    assert main(['build', file, '--sample', '--records', site.records(COLOURS), '--release', '1']) == 0

    assert sys.stderr is not unread, 'Python would write the rest at its end, and fail'


def test_what_nobody_reads_is_not_collected() -> None:
    for stream in (None, Gone()):
        heard = command._Heard(stream)  # pyright: ignore[reportPrivateUsage]
        for _ in range(3):
            _ = heard.write('x' * 1000)

        assert heard.is_lost and cast('Any', heard).getvalue() == ''


def test_lines_arrive_as_they_were_written() -> None:
    stream = StringIO()

    command._Heard(stream).writelines(['one\n', 'two'])  # pyright: ignore[reportPrivateUsage]

    assert stream.getvalue() == 'one\ntwo'


def test_a_function_that_closes_standard_error_does_not_fail_the_step(
    site: Site, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    closing = PROVIDER.replace('def make():', 'import sys\n\ndef make():\n    sys.stderr.close()\n    print("late")')
    file = site.deployment(provider=site.function('closing', closing))
    monkeypatch.setattr(sys, 'stderr', StringIO())

    code = main(['build', file, '--sample', '--records', site.records(COLOURS), '--release', '1'])

    assert (code, json.loads(capsys.readouterr().out)['counts']['records']) == (0, 3)


def test_a_function_that_prints_does_not_fail_the_step_if_nobody_reads_it(
    site: Site, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    talking = PROVIDER.replace(
        'def make():',
        'import sys\n\ndef make():\n    print("a", flush=True)\n    print("b", file=sys.stderr)\n    sys.stderr.writelines(["c"])',
    )
    file = site.deployment(provider=site.function('talking', talking))
    monkeypatch.setattr(sys, 'stderr', Gone())

    code = main(['build', file, '--sample', '--records', site.records(COLOURS), '--release', '1'])

    assert (code, json.loads(capsys.readouterr().out)['counts']['records']) == (0, 3)


@pytest.mark.parametrize('stream', [Gone, lambda: None], ids=['broken', 'closed'])
@pytest.mark.parametrize(('arguments', 'code'), [(['list', 'absent.toml'], 2), (['list', 'failing.toml'], 1)])
def test_an_error_keeps_its_exit_code_and_stays_out_of_the_result_if_nobody_reads_it(  # noqa: PLR0913, PLR0917
    site: Site,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    stream: Callable[[], Any],
    arguments: list[str],
    code: int,
) -> None:
    raises = site.function('database', LATE.format(raises='raise SystemExit("ended")'))
    file = site.deployment(store=POSTGRES_OF.format(raises), provider=None)
    monkeypatch.setattr(sys, 'stderr', stream())

    ended = main([arguments[0], file if 'failing' in arguments[1] else arguments[1]])

    assert (ended, capsys.readouterr().out) == (code, '')


def test_a_closed_standard_output_is_an_error_and_not_a_success(
    site: Site, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = site.built()
    file = site.deployment(provider=None)
    monkeypatch.setattr(sys, 'stdout', None)

    assert main(['list', file]) == 1

    assert 'its result was not written' in json.loads(capsys.readouterr().err.splitlines()[-1])['message']


def test_a_function_that_closes_standard_output_does_not_hide_that_the_step_was_done(
    site: Site, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    closing = PROVIDER.replace('def make():', 'import sys\n\ndef make():\n    sys.output_of_this_test.close()')
    file = site.deployment(provider=site.function('closes_output', closing))
    output = StringIO()
    monkeypatch.setattr(sys, 'stdout', output)
    # Not `sys.__stdout__` itself, which also belongs to whatever runs the tests.
    monkeypatch.setattr(sys, 'output_of_this_test', output, raising=False)

    assert main(['build', file, '--sample', '--records', site.records(COLOURS), '--release', '1']) == 1

    assert 'The step was done, but its result was not written' in capsys.readouterr().err.splitlines()[-1]


def test_a_result_that_fails_when_it_is_flushed_is_an_error_and_not_a_success(
    site: Site, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    class Full(StringIO):
        @override
        def flush(self) -> None:
            raise OSError('No space left on device')

    _ = site.built()
    file = site.deployment(provider=None)
    monkeypatch.setattr(sys, 'stdout', Full())

    assert main(['list', file]) == 1

    line = json.loads(capsys.readouterr().err.splitlines()[-1])
    assert (line['event'], line['code'], line['details']) == ('error', 'unexpected', {})
    assert 'No space left on device' in line['message']


def test_a_module_in_the_current_directory_is_not_imported(site: Site) -> None:
    _ = site.built(activate=True)
    mark = site.work / 'imported'
    name = f'tsi_here_{uuid.uuid4().hex}'
    _ = (site.work / f'{name}.py').write_text(f'from pathlib import Path\nPath({str(mark)!r}).touch()\n{PROVIDER}')

    done = run_module(site, 'check', site.deployment(provider=f'{name}:make'))

    assert done.returncode == 4, done.stderr
    assert 'ModuleNotFoundError' in json.loads(done.stderr.splitlines()[-1])['message']
    assert not mark.exists()
