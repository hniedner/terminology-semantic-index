"""What ``SemanticIndex`` asks of a model of the caller, and what the caller gets when the model misbehaves."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Sequence
from contextlib import closing
import sqlite3
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from typing import overload
from typing import override

import numpy as np
import pytest

from index_subject import PROFILE
from index_subject import RELEASE
from index_subject import Model
from index_subject import built
from index_subject import opened
from index_subject import record
from index_subject import records
from index_subject import served
from memory_store import Database
from memory_store import MemoryStore
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.sqlite_store import SqliteStore

if TYPE_CHECKING:
    from pathlib import Path

    from terminology_semantic_index.engine import SemanticIndex
    from terminology_semantic_index.fusion import Mode


class Instructed(Model):
    """A model with a query instruction: whatever is asked, its vector for a query is that of the word ``gamma``."""

    def __init__(self) -> None:
        super().__init__()
        self.queries: list[str] = []
        self.embedded: list[str] = []

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        given = list(texts)
        self.embedded += given
        return super().embed(given)

    @override
    def embed_query(self, text: str) -> Sequence[float]:
        self.queries.append(text)
        (vector,) = Model().embed(['gamma'])
        return vector


@pytest.mark.parametrize('mode', ['vector', 'hybrid'])
def test_a_query_is_embedded_by_embed_query_and_ranks_by_its_vector(mode: Mode) -> None:
    model = Instructed()
    index = opened(MemoryStore(Database('m')), model)
    build = served(index).build_id
    model.embedded.clear()

    found = [index.search_page('zeta', mode=mode), index.search_build(build, 'zeta', mode=mode)]

    assert [page.hits[0].record.key for page in found] == ['C4', 'C4']
    assert (model.queries, model.embedded) == (['zeta', 'zeta'], [])


def test_record_texts_are_embedded_by_embed_and_a_word_search_embeds_nothing() -> None:
    model = Instructed()
    index = opened(MemoryStore(Database('m')), model)
    build = built(index, [record('C1', 'alpha')]).build_id
    _ = index.rebuild(build)
    _ = index.upsert_records([record('C2', 'beta')], [RELEASE], PROFILE)

    page = index.search_page('beta', mode='lexical')

    assert [hit.record.key for hit in page.hits] == ['C2']
    assert (model.embedded, model.queries) == (['alpha', 'alpha', 'beta'], [])


class Rows(Sequence[Sequence[float]]):
    """A sequence that is no list: it has a length and gives one vector for one position, and no slice."""

    def __init__(self, vectors: Sequence[Sequence[float]]) -> None:
        self.vectors: Sequence[Sequence[float]] = vectors

    @override
    def __len__(self) -> int:
        return len(self.vectors)

    @overload
    def __getitem__(self, index: int) -> Sequence[float]: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[Sequence[float]]: ...

    @override
    def __getitem__(self, index: int | slice) -> Sequence[float] | Sequence[Sequence[float]]:
        if isinstance(index, slice):
            raise TypeError('no slices')
        return self.vectors[index]


SHAPES: dict[str, Callable[[Sequence[Sequence[float]]], Any]] = {
    'numpy-float32': lambda vectors: np.array(vectors, dtype=np.float32),
    'numpy-float64': lambda vectors: np.array(vectors, dtype=np.float64),
    'list-of-numpy-rows': lambda vectors: [np.array(vector) for vector in vectors],
    'own-sequence': lambda vectors: Rows([tuple(vector) for vector in vectors]),
}


class Shaped(Model):
    def __init__(self, shape: Callable[[Sequence[Sequence[float]]], Any]) -> None:
        super().__init__()
        self.shape: Callable[[Sequence[Sequence[float]]], Any] = shape

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        return cast('Sequence[Sequence[float]]', self.shape(super().embed(texts)))


def answers(index: SemanticIndex) -> list[tuple[str, float, float]]:
    _ = served(index)
    return [(hit.record.key, hit.score, hit.vector) for hit in index.search_page('alpha delta', mode='vector').hits]


@pytest.mark.parametrize('shape', SHAPES.values(), ids=SHAPES)
def test_a_model_may_give_its_vectors_as_arrays_or_any_sequence(
    tmp_path: Path, shape: Callable[[Sequence[Sequence[float]]], Any]
) -> None:
    plain = answers(opened(SqliteStore(tmp_path / 'plain.sqlite3')))

    shaped = answers(opened(SqliteStore(tmp_path / 'shaped.sqlite3'), Shaped(shape)))

    assert shaped == plain
    assert len(plain) == 4


def locked() -> sqlite3.Error:
    """What a model meets that keeps its vectors in a database of its own, which another writer holds."""
    name = 'file:model-of-the-caller?mode=memory&cache=shared'
    with closing(sqlite3.connect(name, uri=True)) as holder:
        _ = holder.execute('CREATE TABLE vectors (value)')
        _ = holder.execute('BEGIN EXCLUSIVE')
        with closing(sqlite3.connect(name, uri=True, timeout=0)) as other:
            try:
                _ = other.execute('SELECT * FROM vectors')
            except sqlite3.Error as error:
                return error
    raise AssertionError('the database of the model was not locked')


class Failing(Model):
    error: Exception | None = None

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        if self.error is not None:
            raise self.error
        return super().embed(texts)


ASKED: dict[str, Callable[[SemanticIndex, str], object]] = {
    'search_page': lambda index, build: index.search_page('alpha'),
    'search_build': lambda index, build: index.search_build(build, 'alpha', mode='vector'),
    'build': lambda index, build: built(index),
    'rebuild': lambda index, build: index.rebuild(build),
    'upsert_records': lambda index, build: index.upsert_records(records(), [RELEASE], PROFILE),
}


@pytest.mark.parametrize(
    'failure',  # a new error for each test, because a traceback stays on it
    [
        lambda: RuntimeError('the model failed'),
        lambda: sqlite3.OperationalError('no such table: vectors'),
        locked,
    ],
    ids=['runtime', 'own-table', 'own-lock'],
)
@pytest.mark.parametrize('operation', ASKED)
def test_an_error_of_the_model_reaches_the_caller_unchanged(
    tmp_path: Path, operation: str, failure: Callable[[], Exception]
) -> None:
    model = Failing()
    index = opened(SqliteStore(tmp_path / 'index.sqlite3'), model)
    build = served(index).build_id
    error = failure()
    model.error = error

    with pytest.raises(type(error)) as raised:
        _ = ASKED[operation](index, build)

    assert raised.value is error
    assert getattr(error, '__notes__', []) == []
    assert [status.manifest.build_id for status in index.list_builds()] == [build]


class Answering(Model):
    """A model whose answer to a query can be replaced."""

    query_vector: Sequence[float] | None = None
    repeated: int = 1

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        return list(super().embed(texts)) * self.repeated

    @override
    def embed_query(self, text: str) -> Sequence[float]:
        return super().embed_query(text) if self.query_vector is None else self.query_vector


@pytest.mark.parametrize(
    ('value', 'message'),
    [
        (float('nan'), 'non-finite'),
        (float('inf'), 'non-finite'),
        (1e39, 'cannot be stored as float32'),
    ],
    ids=['nan', 'inf', 'too-large'],
)
def test_a_query_vector_with_a_value_that_cannot_be_compared_is_refused(value: float, message: str) -> None:
    model = Answering()
    index = opened(MemoryStore(Database('m')), model)
    _ = served(index)
    model.query_vector = [value] * 128

    with pytest.raises(IndexCompatibilityError, match=message):
        _ = index.search_page('alpha')


@pytest.mark.parametrize('repeated', [0, 2])
def test_a_model_that_answers_one_query_with_another_number_of_vectors_is_refused(repeated: int) -> None:
    model = Answering()
    index = opened(MemoryStore(Database('m')), model)
    _ = served(index)
    model.repeated = repeated

    with pytest.raises(IndexCompatibilityError, match='unexpected query vector count'):
        _ = index.search_page('alpha')


class Widening(Model):
    """The same identity, with vectors one wider from the second call on."""

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        vectors = super().embed(texts)
        return vectors if self.calls == 1 else [[*vector, 0.0] for vector in vectors]


def test_a_build_whose_vector_width_changes_between_batches_is_refused_and_leaves_nothing() -> None:
    database = Database('m')
    index = opened(MemoryStore(database), Widening())

    with pytest.raises(IndexCompatibilityError, match='changed during the build'):
        _ = built(index, [record(f'K{number}', 'alpha') for number in range(65)])

    assert (index.list_builds(), database.builds) == ((), {})
