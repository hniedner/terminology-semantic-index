"""The index from records to rollback with sources other than NCIt, on every store, through the command ``tsi``.

Three collections with invented vocabularies: a registry with composite keys, two ontologies in one build, and a change
of the embedding model. An operator runs each step with ``tsi``; an application searches the same store through
``SemanticIndex`` with the same provider.

``STORES`` is the table of stores. PostgreSQL is skipped unless ``TSI_TEST_POSTGRES`` names a server, and OpenSearch
unless ``TSI_TEST_OPENSEARCH`` does.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
import json
from typing import TYPE_CHECKING
from typing import Any

import pytest

from opensearch_subject import Server as OpenSearchServer
from opensearch_subject import server as opensearch_server
from operator_site import Operator
from operator_site import installed
from postgres_client import OWNER
from postgres_subject import Server
from postgres_subject import server
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.fusion import MODES
from terminology_semantic_index.opensearch_store import OpenSearchStore
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.sqlite_store import SqliteStore
from terminology_semantic_index.store import Filter

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Sequence
    from contextlib import AbstractContextManager
    from pathlib import Path

    from operator_site import Tsi
    from terminology_semantic_index.store import Store

ANY = Filter()
# The set asks exact names and words that only one record answers, so each expected record has to be first.
FIRST = {'hit_at_5': 1.0, 'mrr_at_10': 1.0}

# Stores


@dataclass(frozen=True)
class Place:
    """A new collection: the table ``[store]`` of the deployment file, and the same store for the application."""

    table: str
    open: Callable[[], Store]


@contextmanager
def sqlite_place(operator: Operator) -> Iterator[Place]:
    path = operator.etc / 'index.sqlite3'
    yield Place('kind = "sqlite"\npath = "index.sqlite3"', partial(SqliteStore, path))


CONNECTION = """
import os

from postgres_client import connect

def make():
    return connect(os.environ['TSI_TEST_POSTGRES'])
"""


@contextmanager
def postgresql_place(operator: Operator) -> Iterator[Place]:
    made = Server(server())
    schema = made.schema()
    connection = operator.function('database', CONNECTION)
    try:
        table = f'kind = "postgresql"\nschema = "{schema}"\nrole = "{OWNER}"\nconnect = "{connection}"'
        yield Place(table, partial(PostgresStore, made.connect, schema, role=OWNER))
    finally:
        made.close()


SEND = """
import os

from opensearch_client import send as request

def send(method, path, body):
    return request(os.environ['TSI_TEST_OPENSEARCH'], method, path, body)
"""


@contextmanager
def opensearch_place(operator: Operator) -> Iterator[Place]:
    made = OpenSearchServer(opensearch_server())
    prefix = made.prefix()
    send = operator.function('database', SEND, 'send')
    try:
        table = f'kind = "opensearch"\nprefix = "{prefix}"\nsend = "{send}"'
        yield Place(table, partial(OpenSearchStore, made.send, prefix))
    finally:
        made.close()


STORES: dict[str, Callable[[Operator], AbstractContextManager[Place]]] = {
    'sqlite': sqlite_place,
    'postgresql': postgresql_place,
    'opensearch': opensearch_place,
}

# The operator and the application


@dataclass
class Deployed:
    """An operator with a store, who runs ``tsi``."""

    operator: Operator
    place: Place
    tsi: Tsi

    def file(self, provider: str, sources: Sequence[str], *, name: str = 'deployment', keep: str | None = None) -> str:
        """A deployment file, whose evaluation set is ``<name>.json``."""
        return self.operator.deployment(
            provider=provider,
            sources=sources,
            evaluation=f'{name}.json',
            keep=keep,
            store=self.place.table,
            name=f'{name}.toml',
        )

    def source(self, name: str, content: str) -> str:
        _ = (self.operator.etc / f'{name}.toml').write_text(content)
        return f'{name}.toml'

    def run(self, *arguments: str) -> Any:
        return self.tsi(*arguments).succeeded()

    def released(self, file: str, built: dict[str, Any], questions: Sequence[tuple[str, object]]) -> None:
        """Evaluate the build with a set that is written from ``tsi binding``, and activate it."""
        build_id = built['build_id']
        document = {
            'format': 1,
            'version': f'set-{build_id[:8]}',
            'test_only': False,
            'releases': {release['source']: [release['version']] for release in built['releases']},
            **self.run('binding', file, build_id),
            'floors': {'vector': FIRST, 'hybrid': FIRST},
            'queries': [{'query': query, 'category': 'name', 'expected': [expected]} for query, expected in questions],
        }
        _ = (self.operator.etc / file.replace('.toml', '.json').rpartition('/')[2]).write_text(json.dumps(document))
        report = self.run('evaluate', file, build_id)
        assert report['passed'] is True, report['results']
        assert self.run('activate', file, build_id)['manifest'] == built
        assert self.run('check', file, '--mode', 'hybrid')['manifest'] == built

    def index(self, provider: str) -> SemanticIndex:
        """What the application opens: the same store, and the provider that the same function returns."""
        return SemanticIndex(self.place.open(), self.operator.made(provider))


@pytest.fixture(params=STORES)
def deployed(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tsi: Tsi
) -> Iterator[Deployed]:
    for operator in installed(Operator(tmp_path), monkeypatch):
        with STORES[request.param](operator) as place:
            yield Deployed(operator, place, tsi)


type Found = list[tuple[str, str, str]]


def found(index: SemanticIndex, query: str, mode: str, condition: Filter = ANY) -> Found:
    """The records of the page as source, key and release."""
    page = index.search_page(query, mode=mode, condition=condition)  # pyright: ignore[reportArgumentType]
    assert page.total == len(page.hits)
    return [(hit.record.source, hit.record.key, hit.record.release) for hit in page.hits]


def answers(index: SemanticIndex, queries: Sequence[str], conditions: Sequence[Filter] = (ANY,)) -> list[object]:
    """Every answer as plain data, to compare the ones before and after."""
    return [
        index.search_page(query, mode=mode, condition=condition).to_dict()
        for query in queries
        for condition in conditions
        for mode in MODES
    ]


# A registry: composite keys, which the source writes as one text (a path takes one value), two statuses, two names and permissible values

REGISTRY = r"""format = 1
source = "registry"
key = "cde"
key_pattern = "[0-9]+/[0-9]+\\.[0-9]+"
text_policy = "registry-1"

[[text]]
kind = "name"
path = "longName"
required = true
single = true
exact = true

[[text]]
kind = "short_name"
path = "shortName"
single = true
exact = true

[[text]]
kind = "value"
path = "permissibleValues[].value"

[[text]]
kind = "definition"
path = "definition"

[attributes]
workflow = "workflowStatus"
registration = "registration.status"
"""


def element(  # noqa: PLR0913, PLR0917 - the parts of a record
    cde: str, long: str, short: str, workflow: str, registration: str, definition: str, *values: str
) -> dict[str, object]:
    return {
        'cde': cde,
        'longName': long,
        'shortName': short,
        'workflowStatus': workflow,
        'registration': {'status': registration},
        'definition': definition,
        'permissibleValues': [{'value': value} for value in values],
    }


FORMER = element(
    '2003304/2.31', 'Mooring Style Former', 'MOOR_OLD', 'Retired', 'Standard', 'how a boat had its mooring'
)
STYLE = element('2003304/3.0', 'Mooring Style', 'MOOR_STYLE', 'Released', 'Standard', 'how a boat lies at its mooring')
# Its permissible value is the short name of the fee class, and its key comes first: only exactness puts that one first.
TARIFF = element(
    '2003300/1.0', 'Tariff Category', 'TARIFF', 'Released', 'Candidate', 'group of a berth tariff', 'FEE_CLASS'
)
FEE = element('2003310/1.0', 'Mooring Fee Class', 'FEE_CLASS', 'Released', 'Candidate', 'price band of a mooring')
HULL = element(
    '2003320/1.0',
    'Vessel Hull Colour',
    'HULL_COLOUR',
    'Released',
    'Standard',
    'colour of a hull seen at its mooring',
    'Vermilion',
    'Teal',
)
# The next release: the fee class is now a standard, the colour is retired, and a new version of it takes its place.
FEE_STANDARD = FEE | {'registration': {'status': 'Standard'}}
HULL_RETIRED = HULL | {'workflowStatus': 'Retired'}
HULL_NEXT = element(
    '2003320/2.0',
    'Vessel Hull Shade',
    'HULL_SHADE',
    'Released',
    'Standard',
    'shade of a hull seen at its mooring',
    'Ochre',
    'Teal',
)

RELEASED = Filter(any_of={'workflow': ('Released',)})
STANDARD = Filter(any_of={'registration': ('Standard',)})
BOTH = Filter(any_of={'workflow': ('Released',), 'registration': ('Standard',)})
NEITHER_OUT = Filter(none_of={'workflow': ('Retired',), 'registration': ('Candidate',)})


def cdes(release: str, *keys: str) -> set[tuple[str, str, str]]:
    return {('registry', key, release) for key in keys}


def test_a_registry_is_searched_by_both_names_values_and_both_statuses_until_the_rollback(deployed: Deployed) -> None:
    provider = deployed.operator.provider()
    file = deployed.file(provider, [deployed.source('registry', REGISTRY)])
    records = deployed.operator.lines('first.jsonl', [TARIFF, FORMER, STYLE, FEE, HULL])
    questions = [('Mooring Style', '2003304/3.0'), ('FEE_CLASS', '2003310/1.0'), ('Teal', '2003320/1.0')]

    first = deployed.run('build', file, '--records', records, '--release', '2026-01')
    assert first['counts']['records'] == 5
    deployed.released(file, first, questions)

    index = deployed.index(provider)
    for mode in MODES:
        # Exact names first: the long name and the short name, also where another record has the same text.
        assert found(index, 'Mooring Style', mode)[0] == ('registry', '2003304/3.0', '2026-01'), mode
        assert found(index, 'Mooring Style Former', mode)[0] == ('registry', '2003304/2.31', '2026-01'), mode
        assert found(index, 'FEE_CLASS', mode)[0] == ('registry', '2003310/1.0', '2026-01'), mode
        # A permissible value finds its item, also one that is not the first of the list.
        hit = index.search_page('Teal', mode=mode).hits[0]
        assert (hit.record.key, hit.matched_on) == ('2003320/1.0', 'value'), mode
        assert hit.record.payload == HULL
        # Each status alone and both together. All five but the tariff say "mooring".
        everything = {'2003304/2.31', '2003304/3.0', '2003310/1.0', '2003320/1.0'}
        others = set() if mode == 'lexical' else {'2003300/1.0'}
        assert set(found(index, 'mooring', mode)) == cdes('2026-01', *everything, *others), mode
        released = {'2003304/3.0', '2003310/1.0', '2003320/1.0'}
        assert set(found(index, 'mooring', mode, RELEASED)) == cdes('2026-01', *released, *others), mode
        standard = {'2003304/2.31', '2003304/3.0', '2003320/1.0'}
        assert set(found(index, 'mooring', mode, STANDARD)) == cdes('2026-01', *standard), mode
        both = cdes('2026-01', '2003304/3.0', '2003320/1.0')
        assert set(found(index, 'mooring', mode, BOTH)) == both, mode
        assert set(found(index, 'mooring', mode, NEITHER_OUT)) == both, mode
    # The two versions of one public id are two records.
    assert index.get_record_snapshot('2003304/2.31').record.payload == FORMER  # pyright: ignore[reportOptionalMemberAccess]
    assert index.get_record_snapshot('2003304/3.0').record.payload == STYLE  # pyright: ignore[reportOptionalMemberAccess]

    queries = ['mooring', 'Mooring Style', 'FEE_CLASS', 'Teal', 'Ochre']
    conditions = [ANY, RELEASED, BOTH]
    before = answers(index, queries, conditions)

    records = deployed.operator.lines('second.jsonl', [TARIFF, FORMER, STYLE, FEE_STANDARD, HULL_RETIRED, HULL_NEXT])
    second = deployed.run('build', file, '--records', records, '--release', '2026-02')
    deployed.released(file, second, [('Mooring Style', '2003304/3.0'), ('Ochre', '2003320/2.0')])

    index = deployed.index(provider)
    for mode in MODES:
        assert found(index, 'Ochre', mode)[0] == ('registry', '2003320/2.0', '2026-02'), mode
        assert found(index, 'Mooring Style', mode)[0] == ('registry', '2003304/3.0', '2026-02'), mode
        now = cdes('2026-02', '2003304/3.0', '2003310/1.0', '2003320/2.0')
        assert set(found(index, 'mooring', mode, BOTH)) == now, mode

    assert deployed.run('rollback', file, second['build_id'])['manifest'] == first
    assert deployed.run('check', file, '--mode', 'hybrid')['manifest'] == first
    assert answers(deployed.index(provider), queries, conditions) == before


# Two ontologies in one build, and the next release of each


def ontology(name: str) -> str:
    return f"""format = 1
source = "{name}"
key = "id"
text_policy = "{name}-1"

[[text]]
kind = "name"
path = "label"
required = true
single = true
exact = true

[[text]]
kind = "synonym"
path = "synonyms[]"
exact = true

[[text]]
kind = "definition"
path = "definition"

[attributes]
status = "state"
"""


def term(key: str, label: str, definition: str, *synonyms: str, state: str = 'current') -> dict[str, object]:
    return {'id': key, 'label': label, 'synonyms': list(synonyms), 'definition': definition, 'state': state}


# Both ontologies have the keys T1 and T2.
RIGGING = {
    '1': [
        term('T1', 'Halyard', 'line that hoists a sail'),
        term('T2', 'Sheet', 'line that trims a sail'),
        term('T3', 'Gaff', 'spar at the head of a sail'),
    ],
    '2': [
        term('T1', 'Halyard', 'line that hoists a sail'),
        term('T2', 'Sheet', 'line that trims a sail'),
        term('T3', 'Gaff', 'spar at the head of a sail', state='retired'),
        term('T4', 'Downhaul', 'line that pulls down a sail'),
    ],
}
WEATHER = {
    '1': [term('T1', 'Squall', 'sudden hard wind', 'Norther'), term('T2', 'Haze', 'dry dim air')],
    '2': [
        term('T1', 'Squall', 'sudden hard wind', 'Norther'),
        term('T2', 'Haze', 'dry dim air'),
        term('T3', 'Waterspout', 'whirl of wind over water'),
    ],
}
CURRENT = Filter(none_of={'status': ('retired',)})


def named(source: str, key: str) -> dict[str, str]:
    return {'source': source, 'key': key}


def build_both(
    deployed: Deployed, file: str, rigging: str, weather: str, *questions: tuple[str, object]
) -> dict[str, Any]:
    """Build from one release of each, with all records of both, and evaluate and activate the build."""
    arguments: list[str] = []
    for name, release, terms in (('rigging', rigging, RIGGING), ('weather', weather, WEATHER)):
        records = deployed.operator.lines(f'{name}-{release}.jsonl', terms[release])
        arguments += ['--records', f'{name}={records}', '--release', f'{name}={release}']
    built = deployed.run('build', file, *arguments)
    deployed.released(file, built, questions)
    return built


def test_two_ontologies_follow_their_releases_one_after_the_other_and_go_back_the_same_way(deployed: Deployed) -> None:
    provider = deployed.operator.provider()
    sources = [deployed.source(name, ontology(name)) for name in ('rigging', 'weather')]
    # Two earlier builds are kept, to go back over both releases.
    file = deployed.file(provider, sources, keep='2')

    queries = ['Halyard', 'Squall', 'sail', 'wind', 'Gaff', 'Downhaul', 'Waterspout']
    conditions = [ANY, CURRENT]
    halyard, squall = ('Halyard', named('rigging', 'T1')), ('Squall', named('weather', 'T1'))

    first = build_both(deployed, file, '1', '1', halyard, squall)
    assert first['counts']['records'] == 5
    index = deployed.index(provider)
    for mode in MODES:
        assert found(index, 'Halyard', mode)[0] == ('rigging', 'T1', '1'), mode
        assert found(index, 'Squall', mode)[0] == ('weather', 'T1', '1'), mode
        assert found(index, 'Norther', mode)[0] == ('weather', 'T1', '1'), mode
        assert found(index, 'Gaff', mode, CURRENT)[0] == ('rigging', 'T3', '1'), mode
    for source, label in (('rigging', 'Halyard'), ('weather', 'Squall')):
        record = index.get_record_snapshot('T1', source=source).record
        assert record is not None
        assert (record.source, record.key, record.payload['label']) == (source, 'T1', label)
    before_second = answers(index, queries, conditions)

    second = build_both(deployed, file, '2', '1', halyard, squall, ('Downhaul', named('rigging', 'T4')))
    index = deployed.index(provider)
    for mode in MODES:
        assert found(index, 'Downhaul', mode)[0] == ('rigging', 'T4', '2'), mode
        assert found(index, 'Squall', mode)[0] == ('weather', 'T1', '1'), mode
        # The retired record is there, and the filter leaves it out.
        assert found(index, 'Gaff', mode)[0] == ('rigging', 'T3', '2'), mode
        assert ('rigging', 'T3', '2') not in found(index, 'Gaff', mode, CURRENT), mode
        lines = {('rigging', key, '2') for key in ('T1', 'T2', 'T4')}
        assert lines <= set(found(index, 'sail', mode, CURRENT)), mode
        assert ('rigging', 'T3', '2') in found(index, 'sail', mode), mode
    before_third = answers(index, queries, conditions)

    third = build_both(deployed, file, '2', '2', halyard, squall, ('Waterspout', named('weather', 'T3')))
    index = deployed.index(provider)
    for mode in MODES:
        assert found(index, 'Waterspout', mode)[0] == ('weather', 'T3', '2'), mode
        assert found(index, 'Halyard', mode)[0] == ('rigging', 'T1', '2'), mode
        assert ('rigging', 'T3', '2') not in found(index, 'Gaff', mode, CURRENT), mode

    assert deployed.run('rollback', file, third['build_id'])['manifest'] == second
    assert answers(deployed.index(provider), queries, conditions) == before_third
    assert deployed.run('rollback', file, second['build_id'])['manifest'] == first
    assert deployed.run('check', file, '--mode', 'hybrid')['manifest'] == first
    assert answers(deployed.index(provider), queries, conditions) == before_second


# Two embedding providers: another width, and a query that is not treated like a record

NARROW = """
from terminology_semantic_index.embeddings import HashingEmbeddingProvider

def make():
    return HashingEmbeddingProvider(64)
"""

# Its model knows everyday words only in a text with the prefix of a query. The word "anchor" is in a record too, which
# would be the same as the flare if the records were embedded with the prefix.
ASKING = """
from terminology_semantic_index.embeddings import HashingEmbeddingProvider

PREFIX = 'question: '
EVERYDAY = {'lamp': 'lantern', 'rocket': 'flare', 'anchor': 'flare'}

def read(text):
    if not text.startswith(PREFIX):
        return text
    return ' '.join(EVERYDAY.get(word, word) for word in text.removeprefix(PREFIX).split())

class Asking(HashingEmbeddingProvider):
    revision = 'hashing-v1 query-prefix-1'

    def embed(self, texts):
        return super().embed(map(read, texts))

    def embed_query(self, text):
        return self.embed([PREFIX + text])[0]

def make():
    return Asking(256)
"""

CHANDLERY = """format = 1
source = "chandlery"
key = "id"
text_policy = "chandlery-1"

[[text]]
kind = "name"
path = "label"
required = true
exact = true
"""

GOODS = {'G1': 'anchor windlass', 'G2': 'signal flare', 'G3': 'binnacle lantern', 'G4': 'brass compass'}


def test_another_model_is_taken_over_by_rebuild_and_left_by_rollback(deployed: Deployed) -> None:
    sources = [deployed.source('chandlery', CHANDLERY)]
    old, new = deployed.operator.function('narrow', NARROW), deployed.operator.function('asking', ASKING)
    old_file = deployed.file(old, sources, name='old')
    new_file = deployed.file(new, sources, name='new')
    records = deployed.operator.lines('goods.jsonl', [{'id': key, 'label': label} for key, label in GOODS.items()])
    by_name = [('binnacle lantern', 'G3'), ('signal flare', 'G2')]
    queries = ['lantern', 'signal flare', 'lamp', 'rocket', 'brass']

    first = deployed.run('build', old_file, '--records', records, '--release', '7')
    assert first['embedding']['dimensions'] == 64
    deployed.released(old_file, first, by_name)

    index = deployed.index(old)
    for mode in MODES:
        assert found(index, 'signal flare', mode)[0] == ('chandlery', 'G2', '7'), mode
        assert found(index, 'lantern', mode)[0] == ('chandlery', 'G3', '7'), mode
    assert found(index, 'rocket', 'vector')[0] != ('chandlery', 'G2', '7')
    before = answers(index, queries)

    second = deployed.run('rebuild', new_file, first['build_id'])
    assert second['embedding']['dimensions'] == 256
    assert (second['releases'], second['counts']) == (first['releases'], first['counts'])
    # Words that no record has: only the vector of a query with the prefix finds them.
    deployed.released(new_file, second, [*by_name, ('lamp', 'G3'), ('rocket', 'G2')])

    index = deployed.index(new)
    record = index.get_record_snapshot('G3').record
    assert record is not None and record.payload == {'id': 'G3', 'label': 'binnacle lantern'}
    for mode in MODES:
        assert found(index, 'signal flare', mode)[0] == ('chandlery', 'G2', '7'), mode
        assert found(index, 'lantern', mode)[0] == ('chandlery', 'G3', '7'), mode
    assert found(index, 'lamp', 'lexical') == []
    for mode in ('vector', 'hybrid'):
        assert found(index, 'lamp', mode)[0] == ('chandlery', 'G3', '7'), mode
        assert found(index, 'rocket', mode)[0] == ('chandlery', 'G2', '7'), mode
    _ = deployed.tsi('check', old_file).failed(5, 'incompatible')

    assert deployed.run('rollback', old_file, second['build_id'])['manifest'] == first
    assert deployed.run('check', old_file, '--mode', 'hybrid')['manifest'] == first
    _ = deployed.tsi('check', new_file).failed(5, 'incompatible')
    assert answers(deployed.index(old), queries) == before
