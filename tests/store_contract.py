"""The conformance suite of ``Store``: what every store has to do, one check for each promise.

A check is a plain function of a ``Subject`` in ``CHECKS``, so that ``test_store_contract`` runs each of them on each
subject and ``test_store_contract_catches`` runs them on broken stores. To add a store, write one function that returns a
``Subject`` with new, empty collections and add it to the subjects of ``test_store_contract``.

A subject with a window must have one of at least ``SMALL`` records, or the checks of small builds would see a part.
The checks keep to the rules of the engine that ``store`` states: a build id is not used again after ``remove``, and an
iterator is read to its end before the next call.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import contextlib
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import replace
import functools
import itertools
import json
import math
import random
import re
import string
import sys
import threading
import traceback
from typing import TYPE_CHECKING
from typing import Any
import unicodedata
from urllib.parse import quote
from urllib.parse import quote_plus

import numpy as np
import pytest

from terminology_semantic_index.catalog import Counts
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.store import LONGEST_ID
from terminology_semantic_index.store import BuildGoneError
from terminology_semantic_index.store import CatalogConflictError
from terminology_semantic_index.store import FieldRow
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import Layout
from terminology_semantic_index.store import RecordId
from terminology_semantic_index.store import RecordRow
from terminology_semantic_index.store import Store
from terminology_semantic_index.store import StoredCatalog
from terminology_semantic_index.words import LONGEST_WORD
from terminology_semantic_index.words import split_words

if TYPE_CHECKING:
    from collections.abc import Generator

    from terminology_semantic_index.embeddings import Similarity

SMALL = 8
THREADS = 8
BUILD = '0' * 31 + '1'
OTHER_BUILD = '0' * 31 + '2'
NOT_BUILT = '0' * 31 + 'f'
# Names of attributes: the shortest and the longest, two that differ only in case, and words of query languages.
NAMES = ('status', 'Status', 'n' * 64, '-', 'Semantic-Type', 'semantic_type', 'order', 'source')
ATTRIBUTES = (*NAMES, 'type')
ALIGNED = (1.0, 0.0, 0.0)
ACROSS = (0.0, 1.0, 0.0)
ALL = Filter()
# More records than any test stores.
EVERY = 1_000_000


@dataclass(frozen=True, kw_only=True)
class Subject:
    """One store under test, on collections that are empty at the start.

    ``open`` returns a new handle on the same collection, ``other`` one on a second collection. What a store cannot do
    is stated here: ``tells_abandoned``, ``weighs_rarity`` and ``narrows``; whether it has a window is its ``window``. ``secrets``
    are the credentials that the handles were given. The three hooks make the database misbehave; a subject that cannot
    do one leaves it out, and the check that needs it is skipped.
    """

    open: Callable[[], Store]
    other: Callable[[], Store]
    tells_abandoned: bool
    weighs_rarity: bool = True
    # The store has the ability ``Narrowing``: it need not send every field.
    narrows: bool = False
    secrets: tuple[str, ...] = ()
    # The next ``write`` fails after it has stored some of its rows, with ``IndexStorageError``.
    fail_next_write: Callable[[], None] | None = None
    # A finished build loses one record behind the back of the store.
    lose_record: Callable[[str, RecordId], None] | None = None
    # Runs the action once, in the middle of the next read of rows: between two requests of the store to its database,
    # never inside an open transaction, or a removal could wait for the reader that waits for it.
    during_next_read: Callable[[Callable[[], None]], None] | None = None
    # Removes what the subject left in its database. The tests call it after every check.
    close: Callable[[], None] = lambda: None


type Check = Callable[[Subject], None]
CHECKS: dict[str, Check] = {}


# Those among them about an optional ability, which nobody need run on a store without it.
ABOUT_NARROWING: set[str] = set()


def check(function: Check) -> Check:
    CHECKS[function.__name__] = function
    return function


def check_of_narrowing(function: Check) -> Check:
    ABOUT_NARROWING.add(function.__name__)
    return check(function)


def require[T](ability: T | None, what: str) -> T:
    if ability is None:
        pytest.skip(f'the subject cannot {what}')
    return ability


# Rows and builds.


def cell(
    text: str = 'alpha',
    *,
    kind: int = 0,
    searched: bool = True,
    name: str | None = None,
    vector: Sequence[float] | None = ALIGNED,
) -> FieldRow:
    packed = None if vector is None else np.array(vector, dtype='<f4').tobytes()
    words = tuple(text.split()) if searched else None
    return FieldRow(kind=kind, text=text, words=words, name=name, vector=packed)


def record(
    key: str,
    *fields: FieldRow,
    source: str = 's',
    payload: str = '{}',
    attributes: Mapping[str, tuple[str, ...]] | None = None,
) -> RecordRow:
    return RecordRow(
        id=RecordId(key, source), payload=payload, fields=fields or (cell(),), attributes=dict(attributes or {})
    )


def rid(key: str, source: str = 's') -> RecordId:
    return RecordId(key, source)


def layout(similarity: Similarity = 'cosine', dimensions: int = 3) -> Layout:
    return Layout(attributes=ATTRIBUTES, dimensions=dimensions, similarity=similarity)


def collection(store: Store) -> Store:
    """The store with a catalog, which the engine writes before it creates the first build."""
    if store.catalog_version() is None:
        _ = store.replace_catalog('{}', None)
    return store


def built(
    store: Store, rows: Sequence[RecordRow], build: str = BUILD, similarity: Similarity = 'cosine', dimensions: int = 3
) -> None:
    """A finished build. The rows are written against their order, so that no store passes by keeping it."""
    collection(store).create(build, layout(similarity, dimensions))
    store.write(build, list(reversed(rows)))
    store.finish(build)


def filled(subject: Subject, *rows: RecordRow, similarity: Similarity = 'cosine') -> Store:
    """Another handle than the one that built these rows."""
    built(subject.open(), rows, similarity=similarity)
    return subject.open()


# What Python starts while a check looks: compiled or executed code, modules, pickles and programs.

# Audit events of Python itself. A module that is there already gives no ``import``, so a test does everything once before.
_STARTS = (
    'compile',
    'exec',
    'import',
    'pickle.',
    'marshal.',
    'subprocess.',
    'ctypes.',
    'os.system',
    'os.exec',
    'os.posix_spawn',
)
_looking: list[list[str]] = []


def _note(event: str, arguments: tuple[object, ...]) -> None:
    if _looking and event.startswith(_STARTS):
        _looking[-1].append(f'{event} {arguments!r:.200}')


sys.addaudithook(_note)  # which stays until the process ends


@contextmanager
def started_code() -> Generator[list[str]]:
    """The list of what was started, which is complete when the block ends."""
    started: list[str] = []
    _looking.append(started)
    try:
        yield started
    finally:
        _ = _looking.pop()


# Answers of reads in a comparable form.


def pack(vector: Sequence[float]) -> bytes:
    return np.array(vector, dtype='<f4').tobytes()


def number(value: float) -> float | None:
    return None if math.isnan(value) else value


def table(
    store: Store,
    words: Sequence[str] = (),
    query: Sequence[float] = ALIGNED,
    condition: Filter = ALL,
    build: str = BUILD,
) -> list[tuple[RecordId, int, float | None, float | None]]:
    """The candidates, one row for each field: record, kind, lexical score and similarity."""
    found = store.candidates(build, words, pack(query), condition)
    rows = zip(
        found.record.tolist(), found.kind.tolist(), found.lexical.tolist(), found.similarity.tolist(), strict=True
    )
    answer = [(found.records[at], kind, number(lexical), number(similar)) for at, kind, lexical, similar in rows]
    return sorted(answer, key=lambda row: (row[0], row[1]))


def hits(store: Store, *words: str, condition: Filter = ALL, build: str = BUILD) -> list[tuple[RecordId, int, float]]:
    return sorted(store.words(build, words, condition))


def fields_hit(store: Store, *words: str) -> list[tuple[str, int]]:
    return [(found.key, kind) for found, kind, _ in hits(store, *words)]


def keys_hit(store: Store, *words: str) -> set[str]:
    return {found.key for found, _, _ in hits(store, *words)}


def finds(store: Store, *words: str) -> set[str]:
    """The keys of the records that hold one of the words, which all three searches have to agree on.

    With a window, it needs a query that no more records match.
    """
    keys = keys_hit(store, *words)
    assert {row[0].key for row in table(store, words) if row[2] is not None} == keys, 'candidates differ from words'
    assert store.total(BUILD, words, None, ALL) == len(keys), 'the total differs from words'
    return keys


type Read = Callable[[Store, str], object]

# Every read of a build, consumed to its end, with the answer of a build that holds nothing.
READS: dict[str, tuple[Read, object]] = {
    'counts': (lambda store, build: store.counts(build), Counts(records=0, fields=0, vectors=0)),
    'read': (lambda store, build: dict(store.read(build, [rid('K1'), rid('K2')])), {}),
    'scan': (lambda store, build: list(store.scan(build)), []),
    'exact': (lambda store, build: dict(store.exact(build, 'alpha', ALL, EVERY)), {}),
    'words': (lambda store, build: hits(store, 'alpha', build=build), []),
    'candidates': (lambda store, build: table(store, ['alpha'], build=build), []),
    'total': (lambda store, build: store.total(build, None, None, ALL), 0),
    'embedded': (lambda store, build: list(store.embedded(build)), []),
}

SAMPLE = (
    record('K1', cell(name='alpha'), cell('beta', kind=1, vector=None)),
    record('K2', cell('alpha gamma', name='alpha')),
)


# Catalog.


@check
def a_missing_collection_has_no_version_and_no_catalog(subject: Subject) -> None:
    store = subject.open()

    assert store.catalog_version() is None
    assert store.read_catalog() is None
    assert subject.open().read_catalog() is None, 'reading created the collection'


@check
def the_first_replacement_creates_the_catalog(subject: Subject) -> None:
    store = subject.open()

    version = store.replace_catalog('first', None)

    assert store.catalog_version() == version
    assert store.read_catalog() == StoredCatalog(version, 'first')


def refused(store: Store, document: str, expected: str | None) -> None:
    before = store.read_catalog()
    with pytest.raises(CatalogConflictError):
        _ = store.replace_catalog(document, expected)
    assert store.read_catalog() == before, 'a refused replacement changed the catalog'


@check
def a_second_creation_is_refused(subject: Subject) -> None:
    _ = subject.open().replace_catalog('first', None)

    refused(subject.open(), 'second', None)


@check
def a_version_for_a_missing_collection_is_refused(subject: Subject) -> None:
    version = subject.other().replace_catalog('first', None)  # a version of the right form

    refused(subject.open(), 'first', version)


@check
def a_stale_version_is_refused_and_changes_nothing(subject: Subject) -> None:
    store = subject.open()
    first = store.replace_catalog('first', None)
    second = store.replace_catalog('second', first)

    refused(subject.open(), 'third', first)

    assert store.read_catalog() == StoredCatalog(second, 'second')


@check
def any_other_version_text_is_a_lost_race(subject: Subject) -> None:
    store = subject.open()
    refused(store, 'first', 'abc')
    version = store.replace_catalog('first', None)

    for other in ('abc', '', f' {version}', f'{version} ', f'{version}0', f'{version}.0', '-1', "' OR '1'='1"):
        refused(subject.open(), 'second', other)


@check
def every_replacement_changes_the_version(subject: Subject) -> None:
    store = subject.open()

    versions = [store.replace_catalog('same', None)]
    for document in ('same', 'other', 'same'):
        versions.append(store.replace_catalog(document, versions[-1]))

    assert len(set(versions)) == len(versions), versions
    assert store.catalog_version() == versions[-1]


@check
def every_handle_reads_the_new_catalog_at_once(subject: Subject) -> None:
    writer, reader = subject.open(), subject.open()
    first = writer.replace_catalog('first', None)
    assert reader.read_catalog() == StoredCatalog(first, 'first')

    second = writer.replace_catalog('second', first)

    assert reader.catalog_version() == second
    assert reader.read_catalog() == StoredCatalog(second, 'second')


@check
def the_catalog_text_comes_back_unchanged(subject: Subject) -> None:
    document = ' {"a":  1} \u00e9 e\u0301 \u2603 \U0001f600 "\'\\ %s\r\n\t' + 'x' * 2**20 + ' \n'

    version = subject.open().replace_catalog(document, None)

    assert subject.open().read_catalog() == StoredCatalog(version, document)


@check
def two_collections_do_not_share_a_catalog(subject: Subject) -> None:
    first = subject.open().replace_catalog('first', None)

    assert subject.other().read_catalog() is None
    second = subject.other().replace_catalog('second', None)

    assert subject.open().read_catalog() == StoredCatalog(first, 'first')
    assert subject.other().read_catalog() == StoredCatalog(second, 'second')


def race(subject: Subject, expected: str | None) -> None:
    """Several handles replace the same version at the same moment."""
    barrier = threading.Barrier(THREADS)

    def replace(one: int) -> str | None:
        store = subject.open()
        _ = barrier.wait(timeout=30)
        try:
            _ = store.replace_catalog(f'{expected} {one}', expected)
        except CatalogConflictError:
            return None
        return f'{expected} {one}'

    with ThreadPoolExecutor(THREADS) as pool:
        winners = [won for won in pool.map(replace, range(THREADS)) if won is not None]

    assert len(winners) == 1, winners
    stored = subject.open().read_catalog()
    assert stored is not None and stored.document == winners[0]


@check
def of_concurrent_replacements_of_one_version_exactly_one_wins(subject: Subject) -> None:
    race(subject, None)
    race(subject, subject.open().catalog_version())


# The life of a build.


@check
def every_handle_reads_a_finished_build(subject: Subject) -> None:
    reader = subject.open()
    built(subject.open(), SAMPLE)

    assert [row.id for row in reader.scan(BUILD)] == [rid('K1'), rid('K2')]
    assert reader.total(BUILD, ['alpha'], None, ALL) == 2


@check
def several_writes_make_one_build(subject: Subject) -> None:
    store = subject.open()
    collection(store).create(BUILD, layout())

    for key in ('K2', 'K3', 'K1'):
        store.write(BUILD, [record(key)])
    store.finish(BUILD)

    assert [row.id.key for row in subject.open().scan(BUILD)] == ['K1', 'K2', 'K3']
    assert keys_hit(subject.open(), 'alpha') == {'K1', 'K2', 'K3'}


def unchanged(store: Store) -> None:
    """The finished build of ``SAMPLE`` is as it was."""
    assert [row.id for row in store.scan(BUILD)] == [rid('K1'), rid('K2')]
    assert store.counts(BUILD) == Counts(records=2, fields=3, vectors=2)
    assert store.total(BUILD, None, None, ALL) == 2


@check
def a_finished_build_takes_no_further_write(subject: Subject) -> None:
    store = filled(subject, *SAMPLE)

    for handle in (store, subject.open()):
        with pytest.raises(IndexStateError):
            handle.write(BUILD, [record('K3')])
        with contextlib.suppress(IndexStateError):  # to finish again may be refused or do nothing
            handle.finish(BUILD)

    unchanged(subject.open())


@check
def creating_a_build_again_is_refused_and_changes_nothing(subject: Subject) -> None:
    builder = subject.open()
    collection(builder).create(BUILD, layout())
    builder.write(BUILD, SAMPLE)

    with pytest.raises(IndexStateError):
        subject.open().create(BUILD, layout())
    builder.finish(BUILD)
    for similarity in ('cosine', 'dot'):
        with pytest.raises(IndexStateError):
            subject.open().create(BUILD, layout(similarity))

    unchanged(subject.open())


@check
def counts_counts_records_fields_and_vectors(subject: Subject) -> None:
    store = filled(subject, *SAMPLE, record('K3', cell(vector=None), cell(kind=1), cell(kind=2)))

    assert store.counts(BUILD) == Counts(records=3, fields=6, vectors=4)


@check
def counts_counts_a_vector_of_zeros(subject: Subject) -> None:
    store = filled(subject, record('K1', cell(vector=(0.0, 0.0, 0.0)), cell(kind=1)))

    assert store.counts(BUILD) == Counts(records=1, fields=2, vectors=2)


@check
def counts_notices_a_lost_record(subject: Subject) -> None:
    lose = require(subject.lose_record, 'lose a row')
    store = filled(subject, *SAMPLE)
    assert store.counts(BUILD) == Counts(records=2, fields=3, vectors=2)

    lose(BUILD, rid('K2'))

    with contextlib.suppress(IndexStorageError):  # a store may also see that its rows do not match each other
        assert subject.open().counts(BUILD) == Counts(records=1, fields=2, vectors=1)


def cannot_finish(store: Store) -> None:
    with pytest.raises((IndexStateError, IndexStorageError)):
        store.finish(BUILD)


@check
def a_failed_write_never_leads_to_a_finished_build(subject: Subject) -> None:
    fail = require(subject.fail_next_write, 'fail a write')
    builder = subject.open()
    collection(builder).create(BUILD, layout())
    builder.write(BUILD, SAMPLE)

    fail()
    with pytest.raises(IndexStorageError):
        builder.write(BUILD, [record(f'K{one}') for one in range(3, 9)])

    cannot_finish(builder)
    with contextlib.suppress(IndexStateError, IndexStorageError):  # a later write may be refused as well
        builder.write(BUILD, [record('K9')])
    cannot_finish(subject.open())


def removed(subject: Subject) -> str:
    built(subject.open(), SAMPLE)
    subject.open().remove(BUILD)
    return BUILD


@check
def write_and_finish_of_a_build_that_is_not_there_raise(subject: Subject) -> None:
    store = subject.open()
    for build in (removed(subject), NOT_BUILT):
        with pytest.raises(BuildGoneError):
            store.write(build, [record('K3')])
        with pytest.raises(BuildGoneError):
            store.finish(build)


@check
def a_refused_write_leaves_nothing_for_a_later_build(subject: Subject) -> None:
    """Only for a build that never existed: the id of a removed one is not used again."""
    store = collection(subject.open())
    with pytest.raises(BuildGoneError):
        store.write(NOT_BUILT, SAMPLE)
    with pytest.raises(BuildGoneError):
        store.finish(NOT_BUILT)

    store.create(NOT_BUILT, layout())
    store.finish(NOT_BUILT)

    for name, (read, nothing) in READS.items():
        assert read(subject.open(), NOT_BUILT) == nothing, name


@check
def every_read_of_a_build_that_is_not_there_raises(subject: Subject) -> None:
    store = subject.open()
    built(store, SAMPLE)
    for read, _ in READS.values():  # so that a store that remembers its answers has them
        _ = read(store, BUILD)
    subject.open().remove(BUILD)

    for build in (BUILD, NOT_BUILT):
        for name, (read, _) in READS.items():
            with pytest.raises(BuildGoneError, match=build):
                _ = read(store, build)
                pytest.fail(f'{name} answered for a build that is not there')


@check
def remove_may_be_repeated_and_leaves_other_builds(subject: Subject) -> None:
    store = subject.open()
    built(store, SAMPLE)
    built(store, SAMPLE, OTHER_BUILD)

    store.remove(BUILD)
    store.remove(BUILD)
    subject.open().remove(NOT_BUILT)

    assert [row.id for row in subject.open().scan(OTHER_BUILD)] == [rid('K1'), rid('K2')]
    assert subject.open().total(OTHER_BUILD, ['alpha'], None, ALL) == 2


@check
def builds_do_not_see_each_others_rows(subject: Subject) -> None:
    store = subject.open()

    built(store, [record('K1', cell('alpha', name='n'), payload='1')])
    built(store, [record('K1', cell('beta', name='n'), payload='2'), record('K2', cell('beta'))], OTHER_BUILD)

    assert dict(store.read(BUILD, [rid('K1'), rid('K2')])) == {rid('K1'): '1'}
    assert [row.payload for row in store.scan(BUILD)] == ['1']
    assert hits(store, 'beta') == []
    assert store.total(BUILD, None, None, ALL) == 1
    assert store.total(OTHER_BUILD, None, None, ALL) == 2


@check
def two_collections_do_not_share_builds(subject: Subject) -> None:
    built(subject.open(), [record('K1', payload='1')])
    with pytest.raises(BuildGoneError):
        _ = list(collection(subject.other()).scan(BUILD))
    built(subject.other(), [record('K2', payload='2')])
    subject.other().remove(BUILD)

    assert [row.id for row in subject.open().scan(BUILD)] == [rid('K1')]


# What is written comes back.


@check
def a_payload_comes_back_to_the_byte(subject: Subject) -> None:
    payload = '{"b": 1,  "a":"\\u00e9 \u00e9 e\u0301", "a": 1e400, "n": 123456789012345678901, "z":"\\u0000"}\n'

    store = filled(subject, record('K1', payload=payload))

    assert dict(store.read(BUILD, [rid('K1')])) == {rid('K1'): payload}
    assert [row.payload for row in store.scan(BUILD)] == [payload]


# Texts that Python, a shell, a template or a database would run. The last one is a pickle.
PROGRAMS = (
    '__import__("tsi_must_not_run")',
    '$(tsi-must-not-run)',
    '{{ self.tsi_must_not_run() }}',
    "'); SELECT tsi_must_not_run(); --",
    'ctsi_must_not_run\nrun\n(tR.',
)


@check
def a_stored_value_is_never_run(subject: Subject) -> None:
    def everything(build: str, texts: Sequence[str]) -> list[object]:
        rows = [
            record(text, cell(text, name=text), payload=json.dumps(text), attributes={'status': (text,)})
            for text in sorted(texts)
        ]
        built(subject.open(), rows, build)
        store = subject.open()
        ids = [row.id for row in rows]
        assert dict(store.read(build, ids)) == {row.id: row.payload for row in rows}
        assert {row.id.key for row in store.scan(build)} == set(texts)
        for text in texts:
            only = Filter(any_of={'status': (text,)})
            assert [found.key for found in store.exact(build, text, only, EVERY)] == [text]
        return [read(store, build) for read, _ in READS.values()]

    _ = everything(OTHER_BUILD, ['harmless'])  # which imports what the store needs

    with started_code() as started:
        _ = everything(BUILD, PROGRAMS)

    assert started == []


@check
def scan_gives_the_fields_as_written_and_in_their_order(subject: Subject) -> None:
    fields = (
        cell(' Text\r\n\twith  spaces ', kind=2, searched=False, vector=None),
        cell(unicodedata.normalize('NFD', 'Café'), kind=0, searched=False, name='café'),
        cell('second of kind 2', kind=2),
        cell('again', kind=1, searched=False, name='Again  '),
    )

    store = filled(subject, record('K1', *fields))

    [row] = store.scan(BUILD)
    assert [(one.kind, one.text, one.name) for one in row.fields] == [(one.kind, one.text, one.name) for one in fields]


@check
def scan_gives_the_fields_without_vectors(subject: Subject) -> None:
    store = filled(subject, record('K1', cell(), cell(kind=1, vector=(0.0, 0.0, 0.0)), cell(kind=2, vector=None)))

    [row] = store.scan(BUILD)
    assert [(one.kind, one.vector) for one in row.fields] == [(0, None), (1, None), (2, None)]


@check
def attributes_with_several_values_come_back(subject: Subject) -> None:
    attributes = {
        'status': ('b', 'a', ' C d '),
        'Status': ('z',),
        'n' * 64: ('é',),
        'semantic_type': ("o'k",),
    }

    store = filled(subject, record('K1', attributes=attributes))

    [row] = store.scan(BUILD)
    assert dict(row.attributes) == attributes


ODD_KEYS = (
    'with space',
    ' led and trailed ',
    'qu"ote',
    "apo'strophe",
    'a/b',
    'a\\b',
    'a:b',
    '100%',
    'a%41',
    'a*?#',
    '\u00e9',  # composed and, below, decomposed: two keys
    'e\u0301',
    'x' * 200,
    'x' * 199 + 'y',
    'é' * 100,
)


@check
def keys_with_any_characters_stay_apart(subject: Subject) -> None:
    rows = [record(key, cell(name=f'name {at}'), payload=str(at)) for at, key in enumerate(ODD_KEYS)]

    store = filled(subject, *rows)

    ids = [row.id for row in rows]
    assert dict(store.read(BUILD, ids)) == {row.id: row.payload for row in rows}
    assert [row.id for row in store.scan(BUILD)] == sorted(ids)
    for row in rows:
        [name] = [one.name for one in row.fields]
        assert dict(store.exact(BUILD, name or '', ALL, EVERY)) == {row.id: 0}, row.id


@check
def the_same_key_in_two_sources_is_two_records(subject: Subject) -> None:
    store = filled(subject, record('K1', source='one', payload='1'), record('K1', source='two', payload='2'))

    assert dict(store.read(BUILD, [rid('K1', 'one'), rid('K1', 'two')])) == {
        rid('K1', 'one'): '1',
        rid('K1', 'two'): '2',
    }
    assert [row.id for row in store.scan(BUILD)] == [rid('K1', 'one'), rid('K1', 'two')]
    assert store.total(BUILD, None, None, ALL) == 2


@check
def the_longest_key_and_source_are_kept_whole(subject: Subject) -> None:
    """Texts that hardly get shorter if a database compresses them to fit into its index."""
    chosen = random.Random(1)  # noqa: S311 - the same texts each time
    noise = ''.join(chosen.choices(string.ascii_letters + string.digits + string.punctuation, k=LONGEST_ID))
    wide = ''.join(chr(chosen.randrange(0x20000, 0x2A000)) for _ in range(LONGEST_ID // 4))
    ids = [
        rid(noise[: LONGEST_ID - 1]),
        rid(noise[: LONGEST_ID - 2] + '-'),
        rid(noise[: LONGEST_ID - 2]),
        rid('K1', noise[: LONGEST_ID - 2]),
        rid('K1', noise[: LONGEST_ID - 3]),
        rid(wide[: (LONGEST_ID - 1) // 4]),
    ]
    rows = [record(one.key, cell(), cell(kind=1), source=one.source, payload=str(at)) for at, one in enumerate(ids)]

    store = filled(subject, *rows)

    assert dict(store.read(BUILD, ids)) == {row.id: row.payload for row in rows}
    assert [row.id for row in store.scan(BUILD)] == sorted(ids)
    assert [found for found, *_ in hits(store, 'alpha')] == sorted([*ids, *ids])


SEPARATORS = ('', '/', ':', '|', '#', '-', '_', ' ', '\t', '\x1f')


@check
def a_key_and_a_source_do_not_run_together(subject: Subject) -> None:
    ids = [rid(f'a{mark}b', 'c') for mark in SEPARATORS] + [rid('a', f'b{mark}c') for mark in SEPARATORS]
    rows = [record(one.key, source=one.source, payload=str(at)) for at, one in enumerate(ids)]

    store = filled(subject, *rows)

    assert dict(store.read(BUILD, ids)) == {row.id: row.payload for row in rows}
    assert [row.id for row in store.scan(BUILD)] == sorted(ids)
    assert store.total(BUILD, None, None, ALL) == len(ids)


@check
def scan_is_in_the_order_of_record_id_by_code_point(subject: Subject) -> None:
    ids = [rid(key) for key in ('B', 'a', 'A10', 'A9', '_', 'é', 'z', '\uffff', '\U00010000', 'a1')]
    ids += [rid('a', 'z'), rid('a!', 'a')]

    store = filled(subject, *(record(one.key, source=one.source) for one in ids))

    assert [row.id for row in store.scan(BUILD)] == sorted(ids)


@check
def read_leaves_out_unknown_ids(subject: Subject) -> None:
    store = filled(subject, record('K1', payload='1'), record('K2', payload='2'))

    asked = [rid('K1'), rid('K9'), rid('K2', 'other'), rid('k1'), rid('K')]
    asked += [rid('K' * 1000), rid("K1' OR '1'='1"), rid('K%'), rid('K1', ''), rid('', 's')]

    assert dict(store.read(BUILD, asked)) == {rid('K1'): '1'}
    assert dict(store.read(BUILD, [])) == {}


@check
def read_answers_thousands_of_ids_at_once(subject: Subject) -> None:
    keys = [f'K{one:05}' for one in range(3000)]
    store = filled(subject, *(record(key, payload=f'"{key}"') for key in keys))

    asked = [rid(key, source) for key in keys for source in ('s', 'unknown')]

    assert dict(store.read(BUILD, iter(asked))) == {rid(key): f'"{key}"' for key in keys}


CUT = 10_005  # more than the usual silent limits, of which 10,000 is the largest


@check
def no_result_is_cut_without_a_word(subject: Subject) -> None:
    """``words`` and ``candidates`` of a store with a window take as many records as that, and no fewer."""
    store = filled(subject, *(record(f'K{one:05}', cell('apple', name='n')) for one in range(CUT)))
    taken = CUT if store.window is None else min(store.window, CUT)

    assert len(store.exact(BUILD, 'n', ALL, EVERY)) == CUT
    assert len(list(store.scan(BUILD))) == CUT
    assert [one[0] for one in store.embedded(BUILD)] == [rid(f'K{one:05}') for one in range(CUT)]
    assert store.counts(BUILD) == Counts(records=CUT, fields=CUT, vectors=CUT)
    for words, name in ((['apple'], None), (None, 'n'), (None, None)):
        assert store.total(BUILD, words, name, ALL) == CUT, (words, name)
    assert len(hits(store, 'apple')) == taken
    found = store.candidates(BUILD, ['apple'], pack(ALIGNED), ALL)
    assert (len(found.records), len(found.record)) == (taken, taken)


@check
def no_field_of_a_record_is_cut(subject: Subject) -> None:
    """105 fields, more than the usual limits for the parts of one hit."""
    store = filled(subject, record('K1', *(cell('apple', kind=one) for one in range(105))))
    kinds = list(range(105))

    assert [kind for _, kind, _ in hits(store, 'apple')] == kinds
    assert [(row[1], row[2] is None, row[3]) for row in table(store, ['apple'])] == [(at, False, 1.0) for at in kinds]
    [row] = store.scan(BUILD)
    assert [one.kind for one in row.fields] == kinds
    assert store.counts(BUILD) == Counts(records=1, fields=105, vectors=105)


@check
def one_handle_serves_several_threads(subject: Subject) -> None:
    store = texts(subject, *(f'w{one}' for one in range(THREADS)))
    barrier = threading.Barrier(THREADS)

    def search(one: int) -> tuple[set[str], set[str], int]:
        word = f'w{one}'
        _ = barrier.wait(timeout=30)
        scored = {row[0].key for row in table(store, [word]) if row[2] is not None}
        return keys_hit(store, word), scored, store.total(BUILD, [word], None, ALL)

    with ThreadPoolExecutor(THREADS) as pool:
        found = list(pool.map(search, range(THREADS)))

    assert found == [({f'K{one + 1}'}, {f'K{one + 1}'}, 1) for one in range(THREADS)]


# Word search.


def texts(subject: Subject, *values: str) -> Store:
    """Records K1, K2, ... with one searched field each."""
    return filled(subject, *(record(f'K{at}', cell(text)) for at, text in enumerate(values, 1)))


@check
def a_word_finds_the_fields_that_hold_it(subject: Subject) -> None:
    store = texts(subject, 'alpha beta', 'alphabet', 'gamma', 'alpha1', 'an alpha')

    assert fields_hit(store, 'alpha') == [('K1', 0), ('K5', 0)]


@check
def several_words_are_joined_by_or(subject: Subject) -> None:
    store = filled(
        subject,
        record('K1', cell('alpha'), cell('beta', kind=1)),
        record('K2', cell('beta delta')),
        record('K3', cell('delta')),
    )

    assert fields_hit(store, 'alpha', 'beta') == [('K1', 0), ('K1', 1), ('K2', 0)]
    assert store.total(BUILD, ['alpha', 'beta'], None, ALL) == 2


@check
def every_field_of_a_record_that_holds_the_word_is_returned(subject: Subject) -> None:
    store = filled(
        subject,
        record('K1', cell('alpha one'), cell('other', kind=1), cell('alpha two', kind=1), cell('alpha', kind=2)),
    )

    assert fields_hit(store, 'alpha') == [('K1', 0), ('K1', 1), ('K1', 2)]


@check
def the_words_of_a_field_are_indexed_not_its_text(subject: Subject) -> None:
    store = filled(subject, record('K1', replace(cell('Alpha-one'), words=('alpha', 'two'))))

    for word in ('alpha', 'two'):
        assert finds(store, word) == {'K1'}, word
    for word in ('one', 'Alpha-one'):
        assert finds(store, word) == set(), word


@check
def words_are_not_stemmed_or_completed(subject: Subject) -> None:
    forms = (
        'run',
        'runs',
        'running',
        'cell',
        'cells',
        'biopsy',
        'biopsies',
        'diabete',
        'diabetes',
        'cellular',
        'zelle',
        'zellen',
    )
    store = texts(subject, *forms)

    for at, word in enumerate(forms, 1):
        assert finds(store, word) == {f'K{at}'}, word
    assert finds(store, 'ru', 'cel', 'biops') == set()


SYNTAX = (
    'alph*',
    'alph%',
    'al_ha',
    'alp?a',
    'alpha~1',
    '"',
    '*',
    '%',
    "'",
    '(',
    ')',
    ':',
    '\\',
    '"alpha',
    'alpha)',
    '-alpha',
    '!alpha',
    'alpha^2',
    'alph:*',
    '[a TO z]',
    'text:alpha',
    '{text}:alpha',
    '/al.*/',
    "alpha' OR '1'='1",
)
SYNTAX_TEXTS = ('alpha', 'gamma', 'text')


def may_find(word: str) -> set[str]:
    """The records of ``SYNTAX_TEXTS`` that hold a run of letters and digits of the word."""
    runs = set(re.findall(r'[^\W_]+', word.lower()))
    return {f'K{at}' for at, text in enumerate(SYNTAX_TEXTS, 1) if text in runs}


# Safety rules: words are data. A store may split such a word or find nothing, not raise or find other letters.


@check
def query_syntax_in_a_word_has_no_effect_on_words(subject: Subject) -> None:
    store = texts(subject, *SYNTAX_TEXTS)

    for word in SYNTAX:
        assert keys_hit(store, word) <= may_find(word), word


@check
def query_syntax_in_a_word_has_no_effect_on_candidates(subject: Subject) -> None:
    store = texts(subject, *SYNTAX_TEXTS)

    for word in SYNTAX:
        assert {row[0].key for row in table(store, [word]) if row[2] is not None} <= may_find(word), word


@check
def query_syntax_in_a_word_has_no_effect_on_total(subject: Subject) -> None:
    store = texts(subject, *SYNTAX_TEXTS)

    for word in SYNTAX:
        assert store.total(BUILD, [word], None, ALL) <= len(may_find(word)), word


@functools.cache
def characters() -> tuple[str, ...]:
    """Every character that a word of the engine can hold."""
    everything = map(chr, range(sys.maxunicode + 1))
    return tuple(sorted({one for text in everything for word in split_words(text) for one in word}))


@functools.cache
def marks() -> tuple[str, ...]:
    """Every accent, vowel sign and other mark that this version of Python knows. No word of ``words-2`` holds one."""
    return tuple(one for one in map(chr, range(sys.maxunicode + 1)) if unicodedata.category(one)[0] == 'M')


def parts(size: int) -> list[str]:
    return [''.join(some) for some in itertools.batched(characters(), size)]


def queries(store: Store, words: Sequence[str]) -> list[tuple[str, ...]]:
    """The words in queries of up to 64, or fewer for a smaller window."""
    return list(itertools.batched(words, min(64, store.window or 64)))


@check
def a_word_is_never_split(subject: Subject) -> None:
    """Each character stands between two letters. A store that splits there, or leaves it out, finds a piece."""
    rows = [record(f'K{at}', cell(' '.join(f'a{one}b' for one in some))) for at, some in enumerate(parts(1000))]

    assert finds(filled(subject, *rows), 'a', 'b', 'ab') == set()


@check
def every_word_finds_its_field(subject: Subject) -> None:
    """Every character is in one word. A query holds one word of each record, so every word has to be found."""
    words = parts(64)
    store = filled(subject, *(record(f'K{at:02}', cell(' '.join(words[at::64]))) for at in range(64)))

    for some in queries(store, words):
        assert len(finds(store, *some)) == len(some), ascii(some)


@check
def a_word_with_a_mark_is_kept_whole(subject: Subject) -> None:
    """So that a later analyser can keep the marks in the words of Hindi or Thai, without a change in any store."""
    rows = [
        record(f'K{at}', cell(' '.join(f'a{one}b' for one in some)))
        for at, some in enumerate(itertools.batched(marks(), 1000))
    ]
    store = filled(subject, *rows)

    assert finds(store, 'a', 'b', 'ab') == set()
    for at, some in enumerate(itertools.batched(marks(), 1000)):
        for one in (some[0], some[-1]):
            assert finds(store, f'a{one}b') == {f'K{at}'}, ascii(one)


@check
def a_long_field_is_indexed_to_its_end(subject: Subject) -> None:
    words = [f'w{one}' for one in range(20_000)]
    store = texts(subject, ' '.join(words))

    for word in words[::1999]:
        assert finds(store, word) == {'K1'}, word


# Letters that some databases replace although Unicode has no rule for it.
LOOKALIKES = {'ø': 'o', 'ł': 'l', 'đ': 'd', 'ß': 'ss', 'æ': 'ae', 'œ': 'oe', 'þ': 'th', '\u0131': 'i'}


def other_forms(one: str) -> set[str]:
    """What a database could take for the same character. Words are in lower case, so capitals are not among them."""
    forms = {unicodedata.normalize(form, one) for form in ('NFD', 'NFKC', 'NFKD')}
    forms |= {''.join(letter for letter in form if not unicodedata.combining(letter)) for form in forms}
    forms |= {form.casefold() for form in forms} | {LOOKALIKES.get(one, one)}
    return {word for form in forms if (word := ''.join(form.split()))} - {one}


@check
def words_are_compared_by_code_point(subject: Subject) -> None:
    """The index holds each character that has another form, and no other form finds it."""
    forms = {one: others for one in characters() if (others := other_forms(one))}
    asked = sorted({other for others in forms.values() for other in others} - set(forms))
    held = itertools.batched(forms, 1000)
    store = filled(subject, *(record(f'K{at}', cell(' '.join(some))) for at, some in enumerate(held)))

    for some in itertools.batched(asked, 64):
        assert finds(store, *some) == set(), ascii(some)


@check
def the_longest_word_is_compared_whole(subject: Subject) -> None:
    wide = '\U00010428'  # four bytes
    values = ('a' * LONGEST_WORD, 'a' * (LONGEST_WORD - 1) + 'b', 'a' * (LONGEST_WORD - 1), wide * LONGEST_WORD)
    store = texts(subject, *values)

    for at, word in enumerate(values, 1):
        assert finds(store, word) == {f'K{at}'}, at


@check
def all_of_64_words_are_searched(subject: Subject) -> None:
    words = [f'w{one:02}' for one in range(64)]
    held = (0, 31, 32, 62, 63)
    store = texts(subject, *(words[one] for one in held))
    every = {f'K{at}' for at in range(1, len(held) + 1)}

    assert finds(store, *words) == every


ORDINARY = ('and', 'or', 'not', 'near', 'AND', 'OR', 'NOT', 'NEAR', 'a', 'c', 'the', 'of', 'in', 'to', 'with', 'no')


@check
def operators_stop_words_and_single_letters_are_ordinary_words(subject: Subject) -> None:
    """A field holds one of them and a word of its own. A store may compare ASCII letters without case."""
    store = texts(subject, *(f'{word} w{at}' for at, word in enumerate(ORDINARY, 1)))

    for at, word in enumerate(ORDINARY, 1):
        same = {f'K{other}' for other, one in enumerate(ORDINARY, 1) if one.lower() == word.lower()}
        assert {f'K{at}'} <= finds(store, word) <= same, word
        assert {'K1', f'K{at}', 'K16'} <= finds(store, 'w1', word, 'w16'), word


@check
def a_word_that_nothing_holds_finds_nothing(subject: Subject) -> None:
    store = texts(subject, 'alpha', 'beta')

    assert hits(store, 'omega') == []
    assert hits(store) == []
    assert store.total(BUILD, ['omega'], None, ALL) == 0
    assert store.total(BUILD, [], None, ALL) == 0


@check
def fields_that_are_not_searched_are_not_found_by_words(subject: Subject) -> None:
    store = filled(
        subject,
        record('K1', cell('alpha', searched=False, name='alpha')),
        record('K2', cell('beta'), cell('alpha', kind=1, searched=False)),
    )

    assert hits(store, 'alpha') == []
    assert [row[2] for row in table(store, ['alpha'])] == [None, None, None]
    assert store.total(BUILD, ['alpha'], None, ALL) == 0


def scores(store: Store, *words: str) -> dict[str, float]:
    return {found.key: score for found, _, score in hits(store, *words)}


@check
def lexical_scores_are_finite_numbers(subject: Subject) -> None:
    """Also for a word that every field holds, where a formula with a plain inverse frequency gives its edge value."""
    store = texts(subject, 'alpha', 'alpha', 'alpha')

    found = scores(store, 'alpha')

    assert len(found) == 3
    assert all(isinstance(score, float) and math.isfinite(score) for score in found.values()), found


@check
def a_rarer_word_scores_higher(subject: Subject) -> None:
    if not subject.weighs_rarity:
        pytest.skip('the subject states that its scores ignore how rare a word is')
    store = texts(subject, 'rare filler', 'common filler', 'common one', 'common two', 'common three', 'x', 'y', 'z')

    found = scores(store, 'rare', 'common')

    assert found['K1'] > found['K2'], found


@check
def a_more_frequent_word_scores_higher(subject: Subject) -> None:
    store = texts(subject, 'alpha alpha beta', 'alpha gamma beta')

    found = scores(store, 'alpha')

    assert found['K1'] > found['K2'], found


@check
def a_word_that_is_asked_twice_counts_twice(subject: Subject) -> None:
    store = texts(subject, 'alpha', 'beta', 'x', 'y', 'z')

    once, twice = scores(store, 'alpha', 'beta'), scores(store, 'alpha', 'beta', 'beta')

    assert once['K1'] == once['K2'], once
    assert twice['K1'] < twice['K2'], twice


# Exact names.


@check
def exact_finds_only_a_field_with_that_whole_name(subject: Subject) -> None:
    names = ('alpha', 'Alpha', 'alpha ', 'alpha beta', 'alph', None, 'a%', 'a_pha')
    store = filled(subject, *(record(f'K{at}', cell('alpha', name=name)) for at, name in enumerate(names, 1)))

    assert dict(store.exact(BUILD, 'alpha', ALL, EVERY)) == {rid('K1'): 0}
    assert dict(store.exact(BUILD, 'a%', ALL, EVERY)) == {rid('K7'): 0}
    assert dict(store.exact(BUILD, 'omega', ALL, EVERY)) == {}


ODD_NAMES = ("x' or '1'='1", "it's", '%', '_', 'e\u0301', '\u00e9', 'n' * 1000, 'n' * 999 + 'm')


@check
def a_name_is_compared_as_text_character_by_character(subject: Subject) -> None:
    store = filled(subject, *(record(f'K{at}', cell(name=name)) for at, name in enumerate(ODD_NAMES)))

    for at, name in enumerate(ODD_NAMES):
        assert dict(store.exact(BUILD, name, ALL, EVERY)) == {rid(f'K{at}'): 0}, ascii(name[:20])
        assert store.total(BUILD, None, name, ALL) == 1, ascii(name[:20])
        assert store.total(BUILD, ['omega'], name, ALL) == 1, ascii(name[:20])


@check
def exact_gives_the_first_kind_in_the_order_of_priority(subject: Subject) -> None:
    fields = (cell(kind=3, name='n'), cell(kind=0, name='other'), cell(kind=1, name='n'), cell(kind=2, name='n'))

    store = filled(subject, record('K1', *fields))

    assert dict(store.exact(BUILD, 'n', ALL, EVERY)) == {rid('K1'): 1}


@check
def exact_gives_only_the_first_records_in_their_order(subject: Subject) -> None:
    """Very many records can share a name. The last record that is given still has the first of its kinds."""
    ids = [rid(key, source) for key in ('K2', 'K10', '\u00e9', 'a', 'B', 'K1') for source in ('t', 's')]
    rows = [record(key, cell(kind=2, name='n'), cell(kind=1, name='n'), source=source) for key, source in ids]
    store = filled(subject, *rows, record('A', cell(name='other')))

    for limit in range(1, len(ids) + 2):
        assert list(store.exact(BUILD, 'n', ALL, limit).items()) == [(one, 1) for one in sorted(ids)[:limit]], limit


@check
def exact_does_not_depend_on_the_word_index(subject: Subject) -> None:
    store = filled(subject, record('K1', cell('other text', searched=False, name='alpha', vector=None), cell(kind=1)))

    assert dict(store.exact(BUILD, 'alpha', ALL, EVERY)) == {rid('K1'): 0}
    assert dict(store.exact(BUILD, 'other', ALL, EVERY)) == {}


NULLS = ('null', 'Null', 'NULL')  # an array of PostgreSQL without quotes reads each as no value


@check
def the_text_null_is_a_text_like_any_other(subject: Subject) -> None:
    """As key, source, name, word and value. A store may compare the ASCII letters of words without case."""
    ids = [rid(one, one) for one in NULLS]
    rows = [
        record(one, cell(one, name=one), source=one, payload=str(at), attributes={'status': (one,)})
        for at, one in enumerate(NULLS)
    ]
    store = filled(subject, *rows, record('K1'))

    assert dict(store.read(BUILD, ids)) == {one: str(at) for at, one in enumerate(ids)}
    assert {row.id: dict(row.attributes) for row in store.scan(BUILD)} == {
        **{one: {'status': (one.key,)} for one in ids},
        rid('K1'): {},
    }
    for one in NULLS:
        condition = Filter(any_of={'status': (one,)})
        assert dict(store.exact(BUILD, one, ALL, EVERY)) == {rid(one, one): 0}, one
        assert {one} <= finds(store, one) <= set(NULLS), one
        assert [found.key for found in store.candidates(BUILD, [], pack(ALIGNED), condition).records] == [one]
        assert store.total(BUILD, None, None, Filter(none_of={'status': (one,)})) == len(NULLS), one


# The vectors of a build.


@check
def embedded_gives_the_fields_with_a_vector_in_their_order(subject: Subject) -> None:
    fields = (
        cell(' Text\r\n\twith "quotes" ', kind=2, searched=False),
        cell('no vector', kind=0, vector=None),
        cell(unicodedata.normalize('NFD', 'Café'), kind=0, searched=False, name='café', vector=ACROSS),
        cell('second of kind 2', kind=2, vector=(0.0, 0.0, 1.0)),
        cell('again', kind=1),
    )
    rows = (record('K2', cell('other')), record('K1', *fields))

    store = filled(subject, *rows, similarity='dot')

    expected = [(rid('K1'), one.kind, one.text, one.vector) for one in fields if one.vector is not None]
    assert list(store.embedded(BUILD)) == [*expected, (rid('K2'), 0, 'other', pack(ALIGNED))]


@check
def embedded_is_in_the_order_of_record_id_by_code_point(subject: Subject) -> None:
    ids = [rid(key) for key in ('B', 'a', 'A10', 'A9', '_', 'é', 'z', '\uffff', '\U00010000', 'a1')]
    ids += [rid('a', 'z'), rid('a!', 'a')]

    store = filled(subject, *(record(one.key, source=one.source) for one in ids))

    assert [(found.key, found.source) for found, *_ in store.embedded(BUILD)] == sorted(ids)


# Lengths other than 1, numbers that a shorter number format would round, and a vector of zeros.
WRITTEN = ((0.1, 0.2, 0.3), (-3.0, 4.0, -12.0), (1 / 3, 1e-7, 1234567.0), (0.0, 0.0, 0.0))


def embedded_vectors(subject: Subject, similarity: Similarity) -> list[bytes]:
    """The vectors of one record for each of ``WRITTEN``, as ``embedded`` gives them."""
    rows = [record(f'K{at}', cell(vector=vector)) for at, vector in enumerate(WRITTEN)]
    return [vector for *_, vector in filled(subject, *rows, similarity=similarity).embedded(BUILD)]


@check
def embedded_gives_the_vectors_of_a_dot_build_as_written(subject: Subject) -> None:
    assert embedded_vectors(subject, 'dot') == [pack(vector) for vector in WRITTEN]


def direction(vector: bytes) -> list[float]:
    numbers = np.frombuffer(vector, dtype='<f4').astype(np.float64)
    length = float(np.linalg.norm(numbers))
    return (numbers / length if length else numbers).tolist()


@check
def embedded_keeps_the_direction_of_the_vectors_of_a_cosine_build(subject: Subject) -> None:
    """The store may change the length of a vector. A vector of zeros stays one."""
    found = embedded_vectors(subject, 'cosine')

    assert [len(vector) for vector in found] == [12] * len(WRITTEN)
    for got, written in zip(found, WRITTEN, strict=True):
        assert direction(got) == pytest.approx(direction(pack(written)), abs=1e-6, rel=0), written


@check
def embedded_gives_more_fields_of_a_record_than_one_answer_holds(subject: Subject) -> None:
    fields = tuple(cell(f'w{at}', kind=at % 3, vector=(1.0, float(at), 0.0)) for at in range(1100))

    store = filled(subject, record('K1', *fields), similarity='dot')

    assert list(store.embedded(BUILD)) == [(rid('K1'), one.kind, one.text, one.vector) for one in fields]


# Candidates.


def many(count: int) -> list[RecordRow]:
    return [record(f'K{one:05}', cell('alpha')) for one in range(count)]


def window_of(store: Store) -> int:
    """The window, or the size that the checks of the window use for a store that returns all."""
    window = store.window
    assert window is None or window >= SMALL, f'a subject needs a window of at least {SMALL}'
    return window or SMALL


@check
def candidates_are_arrays_of_one_length_and_the_stated_types(subject: Subject) -> None:
    store = filled(subject, *SAMPLE)

    for words in ((), ('alpha',), ('omega',)):
        found = store.candidates(BUILD, words, pack(ALIGNED), ALL)

        arrays = (found.record, found.kind, found.lexical, found.similarity)
        assert [one.dtype for one in arrays] == [np.int32, np.int8, np.float64, np.float32], words
        assert [one.shape for one in arrays] == [(3,)] * 4, words


@check
def rows_can_be_taken_in_one_thread_after_another(subject: Subject) -> None:
    """As ``asyncio.to_thread(next, rows)`` does, which takes any thread that is free."""
    store = filled(subject, *SAMPLE)
    reads: list[Callable[[], Generator[object]]] = [lambda: store.scan(BUILD), lambda: store.embedded(BUILD)]
    # Both live until the end, because a new thread can get the number of one that has ended.
    with ThreadPoolExecutor(1) as one, ThreadPoolExecutor(1) as another:
        for read in reads:
            expected, rows = list(read()), read()
            found = [
                pool.submit(next, rows).result(timeout=30) for pool, _ in zip((one, another), expected, strict=True)
            ]
            one.submit(rows.close).result(timeout=30)

            assert found == expected


@check
def candidate_records_are_in_order_and_each_has_a_field(subject: Subject) -> None:
    store = subject.open()
    built(store, many(window_of(store) + 5))

    found = subject.open().candidates(BUILD, ['alpha'], pack(ALIGNED), ALL)

    assert list(found.records) == sorted(set(found.records))
    assert sorted(set(found.record.tolist())) == list(range(len(found.records)))


@check
def candidates_hold_every_field_of_their_records(subject: Subject) -> None:
    """Also a field without a vector and a word, which has neither score."""
    store = filled(
        subject,
        record('K1', cell('alpha', kind=0, vector=None), cell('beta', kind=1)),
        record('K2', cell('beta', kind=0, searched=False), cell('gamma', kind=2, vector=None)),
    )

    found = [(row[0].key, row[1]) for row in table(store, ['alpha'])]

    assert found == [('K1', 0), ('K1', 1), ('K2', 0), ('K2', 2)]


VECTORS = ((0.1, 0.2, 0.3), (-0.3, 0.4, -1.2), (0.05, 0.0, 0.0), (1.5, -2.0, 6.0))
QUERY = (0.3, -0.4, 1.2)


def expected_similarity(vector: Sequence[float], similarity: Similarity) -> float:
    a, b = (np.array(one, dtype='<f4').astype(np.float64) for one in (QUERY, vector))
    product = float(a @ b)
    return product if similarity == 'dot' else product / float(np.linalg.norm(a) * np.linalg.norm(b))


def similarities_are(subject: Subject, similarity: Similarity) -> None:
    rows = [record(f'K{at}', cell(vector=vector)) for at, vector in enumerate(VECTORS)]
    store = filled(subject, *rows, similarity=similarity)

    found = [row[3] for row in table(store, query=QUERY)]

    assert found == pytest.approx([expected_similarity(vector, similarity) for vector in VECTORS], abs=1e-5, rel=0)


@check
def cosine_similarity_is_the_plain_cosine(subject: Subject) -> None:
    similarities_are(subject, 'cosine')


@check
def dot_similarity_is_the_plain_dot_product(subject: Subject) -> None:
    similarities_are(subject, 'dot')


def of_length(length: float, vector: Sequence[float]) -> tuple[float, ...]:
    return tuple((np.array(vector) / np.linalg.norm(vector) * length).tolist())


@check
def dot_products_of_very_short_and_very_long_vectors_are_exact(subject: Subject) -> None:
    """Also those below 0. A store that brings a product into another form can lose the small ones."""
    lengths = {BUILD: 1e-15, OTHER_BUILD: 1e15}
    for build, length in lengths.items():
        rows = [record(f'K{at}', cell(vector=of_length(length, vector))) for at, vector in enumerate(VECTORS)]
        built(subject.open(), rows, build, 'dot')
    for build, length in lengths.items():
        for asked in (1e-15, 1e-6, 1.0, 1e15):
            found = [row[3] for row in table(subject.open(), query=of_length(asked, QUERY), build=build)]

            shares = [None if one is None else one / length / asked for one in found]
            expected = [expected_similarity(vector, 'cosine') for vector in VECTORS]
            assert shares == pytest.approx(expected, abs=1e-5, rel=0), (length, asked)


@check
def a_vector_of_zeros_has_the_similarity_zero(subject: Subject) -> None:
    builds: tuple[tuple[str, Similarity], ...] = ((BUILD, 'cosine'), (OTHER_BUILD, 'dot'))
    for build, similarity in builds:
        rows = [record('K1', cell(vector=(0.0, 0.0, 0.0))), record('K2', cell())]
        built(subject.open(), rows, build, similarity)

        assert [row[3] for row in table(subject.open(), build=build)] == [0.0, 1.0], similarity
        zero = table(subject.open(), query=(0.0, 0.0, 0.0), build=build)
        assert [row[3] for row in zero] == [0.0, 0.0], similarity


@check
def a_query_vector_of_zeros_takes_the_first_records(subject: Subject) -> None:
    """All similarities tie at 0, so a window takes by record. The records that come last have the longest vectors."""
    size = window_of(subject.open())
    rows = [record(f'K{one:05}', cell(vector=(1.0, float(one), 0.0))) for one in range(size + 5)]
    store = filled(subject, *rows)

    found = table(store, query=(0.0, 0.0, 0.0))

    assert records_of(found) == named('K', size + 5)[: store.window]
    assert {row[3] for row in found} == {0.0}


@check
def a_stored_vector_of_zeros_ranks_above_negative_similarities(subject: Subject) -> None:
    size = window_of(subject.open())
    rows = group('a', size, ('pear', (-1.0, 0.0, 0.0))) + group('z', size, ('pear', (0.0, 0.0, 0.0)))
    store = filled(subject, *rows)

    expected = named('z', size) if store.window else named('a', size) + named('z', size)

    assert records_of(table(store)) == expected


def unit(at: int, size: int) -> tuple[float, ...]:
    return tuple(float(one == at) for one in range(size))


@check
def vectors_of_4000_numbers_are_compared_whole(subject: Subject) -> None:
    size = 4000
    rows = [record(f'K{at}', cell(vector=unit(place, size))) for at, place in enumerate((size - 1, 0, 2000))]
    built(subject.open(), rows, dimensions=size)

    found = table(subject.open(), query=unit(size - 1, size))

    assert [row[3] for row in found] == [1.0, 0.0, 0.0]


@check
def a_missing_score_is_nan(subject: Subject) -> None:
    store = filled(subject, record('K1', cell('alpha', kind=0, vector=None), cell('beta', kind=1)))

    [first, second] = table(store, ['alpha'])

    assert first[2] is not None and first[3] is None, first
    assert second[2] is None and second[3] == 1.0, second


@check
def without_words_no_field_has_a_lexical_score(subject: Subject) -> None:
    store = filled(subject, *SAMPLE)

    found = table(store)

    assert [(row[2], row[3] is not None) for row in found if row[3] is not None] == [(None, True), (None, True)]
    assert all(row[2] is None for row in found), found


@check
def candidates_have_the_lexical_scores_of_words(subject: Subject) -> None:
    store = filled(
        subject,
        record('K1', cell('alpha alpha'), cell('beta rare', kind=1)),
        record('K2', cell('alpha beta gamma', vector=ACROSS)),
        record('K3', cell('delta')),
    )

    found = table(store, ['alpha', 'rare'])

    lexical = [(row[0], row[1], row[2]) for row in found if row[2] is not None]
    assert lexical == hits(store, 'alpha', 'rare')


@check
def a_filter_does_not_change_lexical_scores(subject: Subject) -> None:
    active, retired = {'status': ('active',)}, {'status': ('retired',)}
    store = filled(
        subject,
        record('K1', cell('alpha'), attributes=active),
        record('K2', cell('alpha rare'), attributes=retired),
        record('K3', cell('alpha beta'), attributes=active),
        record('K4', cell('alpha alpha'), attributes=retired),
        record('K5', cell('delta'), attributes=retired),
    )
    condition = Filter(any_of={'status': ('active',)})
    passing = [hit for hit in hits(store, 'alpha', 'rare') if hit[0].key in {'K1', 'K3'}]

    assert hits(store, 'alpha', 'rare', condition=condition) == passing
    found = table(store, ['alpha', 'rare'], condition=condition)
    assert [(row[0], row[1], row[2]) for row in found if row[2] is not None] == passing


# Filters.

FILTERED = (
    ('K1', {'status': ('active',), 'type': ('a', 'b')}),
    ('K2', {'status': ('retired',), 'type': ('a',)}),
    ('K3', {}),
    ('K4', {'status': ('active', 'retired'), 'type': ('c',)}),
)


def filtered(subject: Subject, rows: Sequence[tuple[str, Mapping[str, tuple[str, ...]]]] = FILTERED) -> Store:
    return filled(subject, *(record(key, cell(name='alpha'), attributes=values) for key, values in rows))


def selections(store: Store, condition: Filter) -> dict[str, list[str]]:
    """The records that each search selects with this filter."""
    return {
        'words': sorted(found.key for found, _, _ in hits(store, 'alpha', condition=condition)),
        'exact': sorted(found.key for found in store.exact(BUILD, 'alpha', condition, EVERY)),
        'candidates': sorted(found.key for found in store.candidates(BUILD, [], pack(ALIGNED), condition).records),
    }


def selects(store: Store, condition: Filter, *keys: str) -> None:
    """These records by every search and every count, for records that all hold the word and the name ``alpha``."""
    assert selections(store, condition) == {search: list(keys) for search in ('words', 'exact', 'candidates')}, (
        condition
    )
    for words, name in ((None, None), (['alpha'], None), (None, 'alpha')):
        assert store.total(BUILD, words, name, condition) == len(keys), (words, name, condition)


@check
def any_of_passes_a_record_with_one_of_the_values(subject: Subject) -> None:
    store = filtered(subject)

    selects(store, Filter(any_of={'type': ('b',)}), 'K1')
    selects(store, Filter(any_of={'type': ('b', 'c')}), 'K1', 'K4')


@check
def none_of_passes_a_record_with_none_of_the_values(subject: Subject) -> None:
    store = filtered(subject)

    selects(store, Filter(none_of={'type': ('b',)}), 'K2', 'K3', 'K4')
    selects(store, Filter(none_of={'type': ('b', 'c')}), 'K2', 'K3')


@check
def any_of_and_none_of_must_both_hold(subject: Subject) -> None:
    store = filtered(subject)

    selects(store, Filter(any_of={'status': ('active',)}, none_of={'status': ('retired',)}), 'K1')


@check
def conditions_on_several_attributes_must_all_hold(subject: Subject) -> None:
    store = filtered(subject)

    selects(store, Filter(any_of={'status': ('active',), 'type': ('a', 'c')}), 'K1', 'K4')
    selects(store, Filter(any_of={'status': ('retired',), 'type': ('a',)}), 'K2')
    selects(store, Filter(none_of={'status': ('retired',), 'type': ('b',)}), 'K3')


@check
def a_record_without_the_attribute_fails_any_of_and_passes_none_of(subject: Subject) -> None:
    store = filtered(subject)

    selects(store, Filter(any_of={'status': ('active', 'retired')}), 'K1', 'K2', 'K4')
    selects(store, Filter(none_of={'status': ('active', 'retired')}), 'K3')


# With the plain value no more than ``SMALL`` records, which every window holds.
ODD_VALUES = ('*', 'a%', 'a_c', 'x" OR "y', "x' --", 'a\\bc', '(a):b AND c')


@check
def a_filter_value_is_compared_as_text(subject: Subject) -> None:
    rows = [(f'K{at:02}', {'status': (value,)}) for at, value in enumerate((*ODD_VALUES, 'abc'))]
    store = filtered(subject, rows)

    for key, values in rows[:-1]:
        selects(store, Filter(any_of={'status': values['status']}), key)
        selects(store, Filter(none_of={'status': values['status']}), *(other for other, _ in rows if other != key))


EXACT_VALUES = ('a', 'A', ' a', 'a ', '\u00e9', 'e\u0301', 'v' * 1000, 'v' * 999 + 'w')


@check
def a_filter_value_is_compared_character_by_character(subject: Subject) -> None:
    rows = [(f'K{at}', {'status': (value,)}) for at, value in enumerate(EXACT_VALUES)]
    store = filtered(subject, rows)

    for key, values in rows:
        selects(store, Filter(any_of={'status': values['status']}), key)


@check
def an_empty_list_of_values_passes_nothing_in_any_of_and_everything_in_none_of(subject: Subject) -> None:
    store = filtered(subject)

    selects(store, Filter(any_of={'status': ()}))
    selects(store, Filter(none_of={'status': ()}), 'K1', 'K2', 'K3', 'K4')
    selects(store, Filter(any_of={'type': ('a',), 'status': ()}))


@check
def each_attribute_name_is_its_own(subject: Subject) -> None:
    rows = [(f'K{at}', {name: ('v',)}) for at, name in enumerate(NAMES)]
    store = filtered(subject, rows)

    for key, values in rows:
        [name] = values
        selects(store, Filter(any_of={name: ('v',)}), key)
        selects(store, Filter(none_of={name: ('v',)}), *(other for other, _ in rows if other != key))


@check
def an_attribute_without_values_is_like_a_missing_one(subject: Subject) -> None:
    store = filtered(subject, [('K1', {'status': ('active',)}), ('K2', {'status': ()}), ('K3', {})])

    selects(store, Filter(any_of={'status': ('active', '')}), 'K1')
    selects(store, Filter(none_of={'status': ('active', '')}), 'K2', 'K3')
    kept = [{name: values for name, values in row.attributes.items() if values} for row in store.scan(BUILD)]
    assert kept == [{'status': ('active',)}, {}, {}]


@check
def a_filter_that_no_record_passes_gives_nothing(subject: Subject) -> None:
    store = filtered(subject)
    condition = Filter(any_of={'status': ('unknown',)})

    selects(store, condition)

    assert table(store, ['alpha'], condition=condition) == []
    for words, name in (((['alpha'], None)), (None, 'alpha'), (None, None)):
        assert store.total(BUILD, words, name, condition) == 0, (words, name)


# The total.


def totalled(subject: Subject) -> Store:
    """K1 has word and name, K2 the word in two fields, K3 the name, K4 neither."""
    active, retired = {'status': ('active',)}, {'status': ('retired',)}
    return filled(
        subject,
        record('K1', cell('alpha', name='n'), attributes=active),
        record('K2', cell('alpha'), cell('alpha', kind=1), attributes=retired),
        record('K3', cell('beta', name='n'), cell('gamma', kind=1, name='n'), attributes=active),
        record('K4', cell('delta'), attributes=active),
    )


def totals(store: Store, words: Sequence[str] | None, name: str | None, every: int, active: int) -> None:
    assert store.total(BUILD, words, name, ALL) == every
    assert store.total(BUILD, words, name, Filter(any_of={'status': ('active',)})) == active


@check
def total_by_words_counts_records_not_fields(subject: Subject) -> None:
    totals(totalled(subject), ['alpha', 'omega'], None, every=2, active=1)


@check
def total_by_name_counts_the_records_with_the_name(subject: Subject) -> None:
    store = totalled(subject)

    totals(store, None, 'n', every=2, active=2)
    totals(store, [], 'n', every=2, active=2)


@check
def total_counts_a_record_with_word_and_name_once(subject: Subject) -> None:
    totals(totalled(subject), ['alpha'], 'n', every=3, active=2)


@check
def total_without_words_and_name_counts_every_record_that_passes(subject: Subject) -> None:
    totals(totalled(subject), None, None, every=4, active=3)


@check
def total_is_filtered_like_every_search(subject: Subject) -> None:
    store = filtered(subject)

    for condition in (Filter(any_of={'type': ('a',)}), Filter(none_of={'status': ('active',)})):
        expected = len(store.exact(BUILD, 'alpha', condition, EVERY))
        assert expected == 2
        assert store.total(BUILD, ['alpha'], None, condition) == expected
        assert store.total(BUILD, None, 'alpha', condition) == expected
        assert store.total(BUILD, None, None, condition) == expected


# The window. A store that returns all passes these with the size ``SMALL``.

WEAK = 'apple pear plum'
STRONG = 'apple apple apple'
HALF = (1.0, 1.0, 0.0)


def plain(key: str, *fields: tuple[str, Sequence[float] | None], status: str = 'active') -> RecordRow:
    cells = (cell(text, kind=kind, vector=vector) for kind, (text, vector) in enumerate(fields))
    return record(key, *cells, attributes={'status': (status,)})


def group(
    start: str, count: int, *fields: tuple[str, Sequence[float] | None], status: str = 'active'
) -> list[RecordRow]:
    return [plain(f'{start}{one:05}', *fields, status=status) for one in range(count)]


def named(start: str, count: int) -> list[str]:
    return [f'{start}{one:05}' for one in range(count)]


def records_of(rows: Sequence[tuple[Any, ...]]) -> list[str]:
    return sorted({row[0].key for row in rows})


@check
def words_takes_the_records_with_the_best_field(subject: Subject) -> None:
    """Five records whose several weak fields add up to more than the one strong field of as many as the window."""
    size = window_of(subject.open())
    rows = group('a', 5, *[(WEAK, ALIGNED)] * 3) + group('z', size, (STRONG, ALIGNED), ('pear', ALIGNED))
    store = filled(subject, *rows)

    expected = named('z', size) if store.window else named('a', 5) + named('z', size)

    assert records_of(hits(store, 'apple')) == expected


@check
def a_window_counts_records_not_fields(subject: Subject) -> None:
    """Each record has ten equally good fields, so the best fields alone belong to few records."""
    size = window_of(subject.open())
    store = filled(subject, *group('K', size + 5, *[('apple', ALIGNED)] * 10))
    expected = named('K', size + 5)[: store.window]

    for name, found in {'words': hits(store, 'apple'), 'similarity': table(store)}.items():
        assert records_of(found) == expected, name
        assert len(found) == 10 * len(expected), name


@check
def the_best_records_are_chosen_by_all_words(subject: Subject) -> None:
    size = window_of(subject.open())
    rows = group('a', size, ('apple plum', ACROSS)) + group('z', size, ('apple pear', ACROSS))
    store = filled(subject, *rows, record('b', cell('fig')))
    expected = named('z', size) if store.window else named('a', size) + named('z', size)

    assert records_of(hits(store, 'apple', 'pear')) == expected


@check
def candidates_take_the_best_records_by_the_similarity_of_the_build(subject: Subject) -> None:
    """The records ``a`` are the best by cosine, and the records ``z`` by dot product."""
    size = window_of(subject.open())
    rows = group('a', size, ('pear', ALIGNED)) + group('z', size, ('pear', (3.0, 3.0, 0.0)))
    store = filled(subject, *rows, similarity='dot')
    expected = named('z', size) if store.window else named('a', size) + named('z', size)

    assert records_of(table(store)) == expected


@check
def words_returns_every_matching_field_of_the_records_it_takes(subject: Subject) -> None:
    size = window_of(subject.open())
    rows = group('z', size, (STRONG, ALIGNED), ('pear', ALIGNED), (WEAK, ALIGNED))
    store = filled(subject, *rows, *group('a', 5, ('pear', ALIGNED)))

    found = [(one.key, kind) for one, kind, _ in hits(store, 'apple')]

    assert found == [(key, kind) for key in named('z', size) for kind in (0, 2)]


@check
def candidates_take_the_records_with_the_best_similarity(subject: Subject) -> None:
    size = window_of(subject.open())
    rows = group('a', 5, *[('pear', HALF)] * 3) + group('z', size, ('plum', ACROSS), ('plum', ALIGNED))
    store = filled(subject, *rows)

    expected = named('z', size) if store.window else named('a', 5) + named('z', size)

    assert records_of(table(store)) == expected


@check
def candidates_take_the_records_with_the_best_words(subject: Subject) -> None:
    """The records that hold the word are the worst by similarity; the five others are among the best by it."""
    size = window_of(subject.open())
    store = filled(subject, *group('a', 5, ('pear', ALIGNED)), *group('z', size, ('apple', ACROSS)))

    assert records_of(table(store, ['apple'])) == named('a', 5) + named('z', size)


@check
def every_candidate_has_every_score_that_it_can_have(subject: Subject) -> None:
    """The best by words are the worst by similarity and the other way round, both groups as large as the window."""
    size = window_of(subject.open())
    store = filled(subject, *group('a', size, (WEAK, ALIGNED)), *group('z', size, (STRONG, ACROSS)))

    found = table(store, ['apple'])

    assert records_of(found) == named('a', size) + named('z', size)
    for one in found:
        assert one[2] is not None and one[3] == (1.0 if one[0].key.startswith('a') else 0.0), one


@check
def candidates_hold_the_best_hybrid_field_of_a_record_in_play(subject: Subject) -> None:
    """The words of one field bring a record in. Its second field is good by both scores and the best by neither."""
    size = window_of(subject.open())
    rows = group('z', size, (STRONG, ACROSS), (WEAK, HALF), ('pear', None))
    store = filled(subject, *rows, *group('a', size, ('pear', ALIGNED)))  # ``a`` takes every place by similarity

    found = [row for row in table(store, ['apple']) if row[0].key.startswith('z')]

    assert [(row[0].key, row[1]) for row in found] == [(key, kind) for key in named('z', size) for kind in (0, 1, 2)]
    for row in found:
        assert (row[2] is None, row[3] is None) == (row[1] == 2, row[1] == 2), row


def tied(subject: Subject) -> tuple[Store, list[RecordId]]:
    size = window_of(subject.open())
    ids = [
        rid(f'{start}{one:05}', source)
        for start in ('é', 'a', 'Z')
        for one in range(size)
        for source in ('s', 'b', 'é')
    ]
    fields = (cell('apple'), cell('apple', kind=1))
    return filled(subject, *(record(one.key, *fields, source=one.source) for one in ids)), sorted(ids)


@check
def equal_vectors_have_one_similarity_however_many_are_compared(subject: Subject) -> None:
    """Else records with equal texts would not be tied, and their order would depend on the other records."""
    draw = np.random.default_rng(5)
    store, vector = collection(subject.open()), draw.standard_normal(768).tolist()
    rows = [
        record(f'K{one:03}', cell(vector=vector), attributes={'status': ('first' if one == 0 else 'other',)})
        for one in range(301)
    ]
    first = Filter(any_of={'status': ('first',)})
    builds: dict[str, Similarity] = {BUILD: 'cosine', OTHER_BUILD: 'dot'}
    for build, similarity in builds.items():
        _ = built(store, rows, build, similarity, dimensions=768)
        for query in draw.standard_normal((5, 768)).tolist():
            everything, alone = (store.candidates(build, (), pack(query), condition) for condition in (ALL, first))
            assert set(everything.similarity.tolist()) == set(alone.similarity.tolist())
            assert len(alone.similarity) == 1


@check
def records_tied_at_the_window_are_taken_in_record_order(subject: Subject) -> None:
    store, ids = tied(subject)

    searches = {
        'words': sorted({found for found, _, _ in hits(store, 'apple')}),
        'similarity': sorted({row[0] for row in table(store)}),
        'both': sorted({row[0] for row in table(store, ['apple'])}),
    }

    for name, found in searches.items():
        assert found == ids[: store.window], name


@check
def the_same_query_gives_the_same_fields_every_time(subject: Subject) -> None:
    store, _ = tied(subject)
    first = hits(store, 'apple'), table(store, ['apple'])

    for handle in (store, store, subject.open(), subject.open()):
        assert (hits(handle, 'apple'), table(handle, ['apple'])) == first


@check
def the_total_is_not_limited_by_the_window(subject: Subject) -> None:
    store = subject.open()
    count = window_of(store) + 5
    built(store, [record(f'K{one:05}', cell('apple', name='n')) for one in range(count)])

    for words, name in ((['apple'], None), (None, 'n'), (None, None), (['apple'], 'n')):
        assert subject.open().total(BUILD, words, name, ALL) == count, (words, name)


@check
def a_filter_removes_records_before_the_window_is_cut(subject: Subject) -> None:
    """The records that pass are worse by words and by similarity than as many that do not."""
    size = window_of(subject.open())
    rows = group('a', size, (STRONG, ALIGNED), status='retired') + group('z', size, (WEAK, ACROSS))
    store = filled(subject, *rows)
    condition = Filter(any_of={'status': ('active',)})

    assert records_of(hits(store, 'apple', condition=condition)) == named('z', size)
    assert records_of(table(store, ['apple'], condition=condition)) == named('z', size)


# The lease of a builder.


@check
def a_build_with_a_held_lease_is_not_abandoned(subject: Subject) -> None:
    builder = subject.open()

    with builder.lease(BUILD):
        assert subject.open().is_abandoned(BUILD) is not True
        built(builder, SAMPLE)
        assert builder.is_abandoned(BUILD) is not True
        assert subject.open().is_abandoned(BUILD) is not True


@check
def a_lease_that_ended_without_finish_leaves_an_abandoned_build(subject: Subject) -> None:
    builder = subject.open()

    with pytest.raises(KeyboardInterrupt), builder.lease(BUILD):
        collection(builder).create(BUILD, layout())
        raise KeyboardInterrupt

    expected = True if subject.tells_abandoned else None
    assert subject.open().is_abandoned(BUILD) is expected
    assert builder.is_abandoned(BUILD) is expected


@check
def a_held_lease_counts_for_its_own_build_only(subject: Subject) -> None:
    builder = collection(subject.open())
    with pytest.raises(KeyboardInterrupt), builder.lease(OTHER_BUILD):
        builder.create(OTHER_BUILD, layout())
        raise KeyboardInterrupt

    with builder.lease(BUILD):
        assert subject.open().is_abandoned(OTHER_BUILD) is (True if subject.tells_abandoned else None)


@check
def a_store_that_cannot_tell_always_answers_unknown(subject: Subject) -> None:
    if subject.tells_abandoned:
        pytest.skip('the subject can tell an abandoned build')
    store = subject.open()

    assert store.is_abandoned(NOT_BUILT) is None
    with store.lease(BUILD):
        assert subject.open().is_abandoned(BUILD) is None
    built(store, SAMPLE)
    assert store.is_abandoned(BUILD) is None


# Reading while another handle removes the build.


def interrupted(subject: Subject, name: str, build: str, hook: Callable[[Callable[[], None]], None]) -> None:
    read, _ = READS[name]
    built(subject.open(), SAMPLE, build)
    complete = read(subject.open(), build)
    removals: list[str] = []

    def remove() -> None:
        subject.open().remove(build)
        removals.append(name)

    hook(remove)
    try:
        answer = read(subject.open(), build)
    except BuildGoneError:
        answer = complete
    assert removals == [name], f'the hook did not run during {name}'
    assert answer == complete, name


@check
def a_read_that_a_removal_interrupts_is_complete_or_raises(subject: Subject) -> None:
    hook = require(subject.during_next_read, 'act during a read')

    for at, name in enumerate(READS):
        interrupted(subject, name, f'{at + 16:032x}', hook)


# The handle.


def leaked(secrets: Sequence[str], text: str) -> list[str]:
    """The secrets that the text holds, as they are or encoded for an address."""
    forms = {form.lower() for one in secrets for form in (one, quote(one), quote(one, safe=''), quote_plus(one))}
    return sorted(form for form in forms if form in text.lower())


def credentials(subject: Subject) -> Sequence[str]:
    if not subject.secrets:
        pytest.skip('the subject has no credentials')
    return subject.secrets


@check
def the_location_holds_no_credentials(subject: Subject) -> None:
    secrets = credentials(subject)

    location = subject.open().location

    assert location
    assert not leaked(secrets, location), location


def error_text(action: Callable[[], object]) -> str:
    """Everything that a log would show of the error: its message, its causes and its notes."""
    try:
        _ = action()
    except (IndexStateError, IndexStorageError) as error:
        return ''.join(traceback.format_exception(error)) + repr(error)
    pytest.fail('nothing was raised')


def failures(subject: Subject) -> list[Callable[[], object]]:
    """One call for each kind of error that the subject can be made to raise."""
    store = filled(subject, *SAMPLE)
    calls: list[Callable[[], object]] = [
        lambda: list(store.scan(NOT_BUILT)),
        lambda: store.write(NOT_BUILT, SAMPLE),
        lambda: store.write(BUILD, SAMPLE),
        lambda: store.create(BUILD, layout()),
        lambda: store.replace_catalog('second', 'abc'),
    ]
    fail = subject.fail_next_write
    if fail is not None:
        store.create(OTHER_BUILD, layout())

        def failing_write() -> None:
            fail()
            store.write(OTHER_BUILD, SAMPLE)

        calls += [failing_write, lambda: store.finish(OTHER_BUILD)]
    return calls


@check
def no_error_names_a_credential(subject: Subject) -> None:
    secrets = credentials(subject)

    for at, call in enumerate(failures(subject)):
        assert not leaked(secrets, error_text(call)), at


@check
def the_ranking_is_named_and_the_same_for_every_handle(subject: Subject) -> None:
    first = subject.open()
    ranking = first.ranking

    built(subject.open(), SAMPLE)
    later = [subject.open(), subject.open()]  # all alive at once

    assert ranking.strip()
    assert [store.ranking for store in (first, *later)] == [ranking] * 3


# The ability ``Narrowing``: a store that sends only the fields that can decide the first places.

type Sent = dict[RecordId, list[tuple[int, float | None, float | None]]]
EVERYTHING = 2**62


def narrowing(subject: Subject) -> None:
    if not subject.narrows:
        pytest.skip('the subject has not the ability to narrow')


def narrow(
    store: Store,
    words: Sequence[str] = (),
    condition: Filter = ALL,
    build: str = BUILD,
    query: Sequence[float] = ALIGNED,
) -> Any:
    """One search in one read of the build."""
    method = getattr(store, 'narrow', None)
    assert method is not None, "the store has no 'narrow'"
    return method(build, words, pack(query), condition)


def by_record(found: Any) -> list[tuple[int, list[tuple[int, float | None, float | None]]]]:
    """The fields of each record in the order in which they came, which has to be that of the record numbers."""
    types = (found.record.dtype, found.kind.dtype, found.lexical.dtype, found.similarity.dtype)
    assert types == (np.int32, np.int8, np.float64, np.float32)
    records = found.record.tolist()
    assert records == sorted(records), 'the fields are not ordered by record'
    rows = zip(records, found.kind.tolist(), found.lexical.tolist(), found.similarity.tolist(), strict=True)
    return [
        (of, [(kind, number(lexical), number(similar)) for _, kind, lexical, similar in some])
        for of, some in itertools.groupby(rows, key=lambda row: row[0])
    ]


def named_fields(asked: Any, found: Any) -> Sent:
    groups = by_record(found)
    ids = asked.identify([of for of, _ in groups])
    return {record: rows for record, (_, rows) in zip(ids, groups, strict=True)}


def every_field(store: Store, words: Sequence[str], condition: Filter) -> Sent:
    """The same from ``candidates``, which sends everything."""
    found = store.candidates(BUILD, words, pack(ALIGNED), condition)
    rows = zip(
        found.record.tolist(), found.kind.tolist(), found.lexical.tolist(), found.similarity.tolist(), strict=True
    )
    return {
        found.records[at]: [(kind, number(lexical), number(similar)) for _, kind, lexical, similar in some]
        for at, some in itertools.groupby(rows, key=lambda row: row[0])
    }


def is_part(some: Sequence[object], of: Sequence[object]) -> bool:
    """Whether all of ``some`` are in ``of``, in the same order."""
    rest = iter(of)
    return all(one in rest for one in some)


def keeps_the_promise(found: Any, sent: Sent, every: Sent, fields: int, case: object) -> None:
    assert sent.keys() <= every.keys(), case
    for record, rows in every.items():
        kept = sent.get(record, [])
        assert is_part(kept, rows), (case, record, kept, rows)
        for kind, lexical, similar in Counter(rows) - Counter(kept):
            assert lexical is None, (case, record, kind, 'holds a word and is missing')
            assert found.threshold > -math.inf, (case, record, kind, 'missing although none is said to be')
            assert similar is None or similar < found.threshold, (case, record, kind, similar, found.threshold)
    similarities = [similar for rows in every.values() for _, _, similar in rows if similar is not None]
    bounds = (min(similarities), max(similarities)) if similarities else (None, None)
    assert (number(found.lowest), number(found.highest)) == bounds, case
    assert found.total == len(every), case
    if fields >= sum(map(len, every.values())):
        assert found.threshold == -math.inf, case
        assert sent == every, case


def turned(angle: float, length: float = 1.0) -> tuple[float, float, float]:
    return (length * math.cos(angle), length * math.sin(angle), 0.0)


def mixed(count: int) -> list[RecordRow]:
    """Records with fields of every sort, in another order than that of their kinds.

    Every seventh has the same vector, so that many similarities are equal.
    """
    draw = random.Random(7)  # noqa: S311 - the same records each time
    rows: list[RecordRow] = []
    for one in range(count):
        angle = 0.3 if one % 7 == 0 else draw.uniform(0, math.pi)
        fields = (
            cell('apple' if one % 11 == 0 else 'fig', kind=2, vector=turned(angle, draw.uniform(0.5, 2))),
            cell('pear', kind=0, searched=False, vector=turned(draw.uniform(0, math.pi))),
            cell('apple plum' if one % 13 == 0 else 'plum', kind=1, vector=None),
            cell('kiwi', kind=3, vector=(0.0, 0.0, 0.0)),
        )
        attributes = {'status': ('rare' if one % 50 == 3 else 'active',), 'type': (str(one % 3),)}
        rows.append(record(f'K{one:05}', *fields[: 2 + one % 3], attributes=attributes))
    return rows


NARROWED = (
    ALL,
    Filter(any_of={'type': ('0',)}),
    Filter(none_of={'status': ('rare',)}),
    Filter(any_of={'type': ('0', '1')}, none_of={'status': ('rare',)}),
    Filter(any_of={'status': ('rare',)}),
    Filter(any_of={'status': ('unknown',)}),
)


@check_of_narrowing
def nearest_sends_fields_as_candidates_has_them_and_says_what_it_left_out(subject: Subject) -> None:
    narrowing(subject)
    store = subject.open()
    rows = mixed(400)
    builds: dict[str, Similarity] = {BUILD: 'cosine', OTHER_BUILD: 'dot'}
    for build, similarity in builds.items():
        built(store, rows, build, similarity)
        for condition, words in itertools.product(NARROWED, ((), ('apple',), ('apple', 'apple', 'plum', 'nobody'))):
            found = store.candidates(build, words, pack(ALIGNED), condition)
            fields_of = zip(
                found.record.tolist(),
                found.kind.tolist(),
                found.lexical.tolist(),
                found.similarity.tolist(),
                strict=True,
            )
            every = {
                found.records[at]: [(kind, number(lexical), number(similar)) for _, kind, lexical, similar in some]
                for at, some in itertools.groupby(fields_of, key=lambda row: row[0])
            }
            with narrow(store, words, condition, build) as asked:
                for fields in (1, 40, EVERYTHING):
                    answer = asked.nearest(fields)
                    case = (similarity, words, condition, fields)
                    keeps_the_promise(answer, named_fields(asked, answer), every, fields, case)


@check_of_narrowing
def nearest_sends_far_fewer_fields_than_a_large_build_has(subject: Subject) -> None:
    """6,000 fields, of which about 100 are asked. "About" is taken widely: from a quarter to ten times as many."""
    narrowing(subject)
    draw = random.Random(11)  # noqa: S311 - the same records each time
    rows = [
        record(
            f'K{one:05}',
            *(cell('fig', kind=kind, vector=turned(draw.uniform(0, math.pi))) for kind in range(3)),
            attributes={'status': ('rare' if one % 500 == 3 else 'active',)},
        )
        for one in range(2000)
    ]
    store = filled(subject, *rows)

    for condition, passing in ((ALL, 2000), (Filter(none_of={'status': ('rare',)}), 1996)):
        every = every_field(store, (), condition)
        with narrow(store, (), condition) as asked:
            found = asked.nearest(100)
            sent = named_fields(asked, found)
        with narrow(subject.open(), (), condition) as asked:
            again = asked.nearest(100)
            repeated = named_fields(asked, again)

        assert 25 <= len(found.record) <= 1000, (condition, len(found.record))
        assert found.total == passing
        keeps_the_promise(found, sent, every, 100, condition)
        assert (repeated, again.threshold, again.lowest, again.highest, again.total) == (
            sent,
            found.threshold,
            found.lowest,
            found.highest,
            found.total,
        ), 'the same question gave another answer'


def numbered(asked: Any) -> dict[RecordId, int]:
    """The number that the store gave each record."""
    numbers = [of for of, _ in by_record(asked.nearest(EVERYTHING))]
    return dict(zip(asked.identify(numbers), numbers, strict=True))


@check_of_narrowing
def identify_gives_the_records_in_the_order_asked(subject: Subject) -> None:
    narrowing(subject)
    ids = [rid(key, source) for key in ('b', 'a', 'é') for source in ('t', 's')]
    store = filled(subject, *(record(one.key, source=one.source) for one in ids))

    with narrow(store) as asked:
        numbers = numbered(asked)
        for wanted in (sorted(ids), sorted(ids, reverse=True), ids, ids[2:3]):
            assert asked.identify([numbers[one] for one in wanted]) == wanted
        assert asked.identify([]) == []
    for unknown in (max(numbers.values()) + 1000, -1):
        with pytest.raises(IndexStorageError), narrow(store) as asked:
            _ = asked.identify([numbers[rid('a')], unknown])
    if subject.lose_record is not None:
        subject.lose_record(BUILD, rid('a'))
        with pytest.raises(IndexStorageError), narrow(subject.open()) as asked:
            _ = asked.identify([numbers[rid('a')]])


@check_of_narrowing
def a_narrowed_read_of_a_build_that_is_not_there_raises(subject: Subject) -> None:
    narrowing(subject)
    gone = (removed(subject), NOT_BUILT)
    store = subject.open()

    for build in gone:
        with pytest.raises(BuildGoneError), narrow(store, ['alpha'], build=build) as asked:
            _ = asked.nearest(10)
            pytest.fail('nearest answered for a build that is not there')
        with pytest.raises(BuildGoneError), narrow(store, build=build) as asked:
            _ = asked.identify([0])
            pytest.fail('identify answered for a build that is not there')


def narrowed_answer(store: Store, build: str) -> object:
    """A whole narrowed search of ``SAMPLE``, in a comparable form."""
    with narrow(store, ['alpha'], build=build) as asked:
        found = asked.nearest(10)
        sent = named_fields(asked, found)
    return sent, found.threshold, found.lowest, found.highest, found.total


@check_of_narrowing
def a_narrowed_read_that_a_removal_interrupts_is_complete_or_raises(subject: Subject) -> None:
    narrowing(subject)
    hook = require(subject.during_next_read, 'act during a read')
    built(subject.open(), SAMPLE)
    complete = narrowed_answer(subject.open(), BUILD)
    removals: list[str] = []

    def remove() -> None:
        subject.open().remove(BUILD)
        removals.append(BUILD)

    hook(remove)
    try:
        answer = narrowed_answer(subject.open(), BUILD)
    except BuildGoneError:
        answer = complete
    assert removals == [BUILD], 'the hook did not run'
    assert answer == complete
