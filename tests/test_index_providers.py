"""What ``SemanticIndex`` asks of a model of the caller, and what the caller gets when the model misbehaves."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from contextlib import closing
from dataclasses import replace
import itertools
import math
import sqlite3
import struct
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from typing import overload
from typing import override

import numpy as np
import pytest

from index_subject import KINDS
from index_subject import PROFILE
from index_subject import RELEASE
from index_subject import Events
from index_subject import Limited
from index_subject import Model
from index_subject import built
from index_subject import opened
from index_subject import record
from index_subject import records
from index_subject import served
from memory_store import Database
from memory_store import MemoryStore
from terminology_semantic_index import catalog
from terminology_semantic_index.embeddings import EmbeddingProvider
from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.sqlite_store import SqliteStore

if TYPE_CHECKING:
    from pathlib import Path

    from terminology_semantic_index.embeddings import Similarity
    from terminology_semantic_index.fusion import Mode
    from terminology_semantic_index.ingest import SourceRecord
    from terminology_semantic_index.store import Candidates
    from terminology_semantic_index.store import Filter
    from terminology_semantic_index.store import RecordRow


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
        lambda: TypeError('the model was called wrongly'),
    ],
    ids=['runtime', 'own-table', 'own-lock', 'own-type-error'],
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


class OnlyLong:
    def __len__(self) -> int:
        return 1


NO_LIST: dict[str, Callable[[int], Any]] = {
    'none': lambda _: None,
    'an-array-of-no-dimension': lambda _: np.array(1.0),
    'only-a-length': lambda _: OnlyLong(),
}


@pytest.mark.parametrize('answer', NO_LIST.values(), ids=NO_LIST)
def test_an_answer_to_one_query_that_is_no_list_is_refused(answer: Callable[[int], Any]) -> None:
    model = Misshapen()
    index = opened(MemoryStore(Database('m')), model)
    _ = served(index)
    model.answer = answer

    with pytest.raises(IndexCompatibilityError, match='unexpected query vector count'):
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


# Texts that the model shortens

CODED = replace(PROFILE, kinds=(*KINDS, TextKind(name='code', embedded=False)))
LONG = 'far longer than twelve characters'


def seventy() -> list[SourceRecord]:
    """More records than one batch; no record has a definition, and every one has a long text that is not embedded."""
    return [
        replace(
            record(f'K{number}', 'short'),
            fields=(
                ('name', LONG if number == 69 else 'short'),
                ('synonym', LONG if number in {0, 1, 65} else 'brief'),
                ('code', LONG),
            ),
        )
        for number in range(70)
    ]


ANSWER_SHAPES: dict[str, tuple[str | None, Callable[[Sequence[bool]], Any]]] = {
    'list': ('12 characters', list),
    'tuple-without-a-stated-limit': (None, tuple),
    'numpy': ('12 characters', np.array),
}


class Answered(Limited):
    """The same answers in another shape."""

    def __init__(self, limit: str | None, shape: Callable[[Sequence[bool]], Any]) -> None:
        super().__init__(12, limit)
        self.shape: Callable[[Sequence[bool]], Any] = shape

    @override
    def shortened(self, texts: Sequence[str]) -> Sequence[bool] | None:
        answers = super().shortened(texts)
        assert answers is not None
        return cast('Sequence[bool]', self.shape(answers))


@pytest.mark.parametrize(('limit', 'shape'), ANSWER_SHAPES.values(), ids=ANSWER_SHAPES)
def test_a_build_counts_by_kind_the_embedded_texts_that_the_model_shortened(
    limit: str | None, shape: Callable[[Sequence[bool]], Any]
) -> None:
    database = Database('m')
    model = Answered(limit, shape)
    events = Events()
    index = opened(MemoryStore(database), model, on_event=events)

    manifest = built(index, seventy(), profile=CODED)

    kinds = {'name': 1, 'synonym': 3, 'definition': 0}
    assert manifest.shortened == catalog.Shortened(limit=limit, kinds=kinds)
    assert (len(model.asked), model.asked) == (140, model.embedded)
    (stored,) = SemanticIndex(MemoryStore(database)).list_builds()
    assert stored.manifest.shortened == manifest.shortened
    assert events.named('index_texts_shortened') == [{'build_id': manifest.build_id, 'limit': limit, 'kinds': kinds}]


@pytest.mark.parametrize('answer', [7, True, itertools.repeat(True)], ids=['number', 'one-truth', 'without-end'])
def test_an_answer_about_shortened_texts_that_is_no_list_is_refused(answer: Any) -> None:
    index = opened(MemoryStore(Database('m')), Answered(None, lambda _: answer))

    with pytest.raises(IndexCompatibilityError, match='whether'):
        _ = built(index)

    assert index.list_builds() == ()


ANEW: dict[str, tuple[Callable[[SemanticIndex, str], catalog.Manifest], int]] = {
    'rebuild': (lambda index, build: index.rebuild(build), 3),
    # The new record has a long name; the four records that are kept are embedded again and counted too.
    'upsert_records': (lambda index, build: index.upsert_records([record('C5', 'omicron')], [RELEASE], PROFILE), 4),
}


@pytest.mark.parametrize(('make', 'names'), ANEW.values(), ids=ANEW)
def test_a_new_build_from_an_old_one_counts_every_text_that_it_embeds(
    make: Callable[[SemanticIndex, str], catalog.Manifest], names: int
) -> None:
    database = Database('m')
    old = served(opened(MemoryStore(database), Limited(100, '100 characters')))
    events = Events()
    index = opened(MemoryStore(database), Limited(4, '4 characters'), on_event=events)

    manifest = make(index, old.build_id)

    kinds = {'name': names, 'synonym': 4, 'definition': 4}
    assert manifest.shortened == catalog.Shortened(limit='4 characters', kinds=kinds)
    assert events.named('index_texts_shortened') == [
        {'build_id': manifest.build_id, 'limit': '4 characters', 'kinds': kinds}
    ]


def test_a_build_with_no_shortened_text_says_so_with_zeros_and_reports_no_event() -> None:
    events = Events()
    index = opened(MemoryStore(Database('m')), Limited(100, '100 characters'), on_event=events)

    manifest = built(index)

    zeros = {'name': 0, 'synonym': 0, 'definition': 0}
    assert manifest.shortened == catalog.Shortened(limit='100 characters', kinds=zeros)
    assert events.named('index_texts_shortened') == []


class Bare(EmbeddingProvider):
    """A provider that was written before there was a question about shortened texts."""

    name: str = 'bare'
    model: str = 'bare-1'

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        return HashingEmbeddingProvider().embed(texts)


class Unsure(Limited):
    """It cannot say for one of its batches, and shortens texts in the others."""

    def __init__(self, unsure_at: int) -> None:
        super().__init__(4, '4 characters')
        self.unsure_at: int = unsure_at
        self.questions: int = 0

    @override
    def shortened(self, texts: Sequence[str]) -> Sequence[bool] | None:
        self.questions += 1
        answers = super().shortened(texts)
        return None if self.questions == self.unsure_at else answers


@pytest.mark.parametrize(
    'provider', [Bare, lambda: Unsure(1), lambda: Unsure(2)], ids=['default', 'first-batch', 'last-batch']
)
def test_a_build_of_which_the_model_cannot_say_has_no_count_and_reports_no_event(
    provider: Callable[[], EmbeddingProvider],
) -> None:
    events = Events()
    index = SemanticIndex(MemoryStore(Database('m')), provider(), on_event=events)

    manifest = built(index, seventy(), profile=CODED)

    assert manifest.shortened is None
    assert events.named('index_texts_shortened') == []


class Miscounting(Limited):
    """From when ``extra`` is set, it gives that many answers more than it was asked about."""

    extra: int = 0

    @override
    def shortened(self, texts: Sequence[str]) -> Sequence[bool] | None:
        return [False] * (len(texts) + self.extra)


class Judging(Model):
    """It answers each text as the function says."""

    def __init__(self, answer: Callable[[str], Any]) -> None:
        super().__init__()
        self.answer: Callable[[str], Any] = answer

    @override
    def shortened(self, texts: Sequence[str]) -> Sequence[bool] | None:
        return [self.answer(text) for text in texts]


NO_ANSWERS: dict[str, Callable[[str], Any]] = {
    'none-for-each': lambda _: None,
    'none-for-one': lambda text: None if text == 'beta' else False,
    'lengths': len,
    'lengths-of-one': lambda _: 1,
    'zeros': lambda _: 0.0,
    'words': lambda _: 'False',
    'no-number': lambda _: math.nan,
}


@pytest.mark.parametrize('answer', NO_ANSWERS.values(), ids=NO_ANSWERS)
def test_an_answer_that_is_neither_true_nor_false_is_refused_and_not_counted(answer: Callable[[str], Any]) -> None:
    index = opened(MemoryStore(Database('m')), Judging(answer))

    with pytest.raises(IndexCompatibilityError, match='neither true nor false'):
        _ = built(index)

    assert index.list_builds() == ()


def test_the_answers_can_be_an_array_of_numpy() -> None:
    model = Judging(lambda text: np.bool_(len(text) > 5))

    assert built(opened(MemoryStore(Database('m')), model)).shortened == catalog.Shortened(
        limit=None, kinds={'name': 0, 'synonym': 3, 'definition': 4}
    )


class Refusing(Limited):
    error: BaseException | None = None

    @override
    def shortened(self, texts: Sequence[str]) -> Sequence[bool] | None:
        if self.error is not None:
            raise self.error
        return super().shortened(texts)


@pytest.mark.parametrize('operation', ['build', 'rebuild', 'upsert_records'])
@pytest.mark.parametrize('extra', [-1, 1], ids=['one-answer-less', 'one-answer-more'])
def test_another_number_of_answers_than_texts_is_refused_and_leaves_no_build(operation: str, extra: int) -> None:
    model = Miscounting(100)
    index = opened(MemoryStore(Database('m')), model)
    before = served(index).build_id
    model.extra = extra

    with pytest.raises(IndexCompatibilityError, match='number of texts'):
        _ = ASKED[operation](index, before)

    assert [(status.manifest.build_id, status.active) for status in index.list_builds()] == [(before, True)]


def test_a_limit_that_is_no_text_is_refused_by_name_before_anything_is_embedded() -> None:
    model = Model(longest_input=512)
    index = opened(MemoryStore(Database('m')), model)

    with pytest.raises(IndexCompatibilityError, match='longest_input'):
        _ = served(index)

    assert model.calls == 0


@pytest.mark.parametrize(('name', 'value'), [('name', None), ('model', 7), ('revision', 7), ('revision', b'1')])
def test_an_identity_that_is_no_text_is_refused_by_name_before_anything_is_embedded(name: str, value: object) -> None:
    model = Model()
    setattr(model, name, value)
    index = opened(MemoryStore(Database('m')), model)

    with pytest.raises(IndexCompatibilityError, match=f'^{name} of the provider must be a text'):
        _ = built(index)

    assert model.calls == 0


@pytest.mark.parametrize('can_say', [True, False])
def test_a_limit_that_is_no_text_is_refused_by_its_type_also_if_the_model_says_it_only_when_asked(
    can_say: bool,
) -> None:
    class Answers(list[bool]):
        """It asks the model when it is read."""

        def __init__(self, model: Model, answers: list[bool]) -> None:
            super().__init__(answers)
            self.model: Model = model

        @override
        def __iter__(self) -> Iterator[bool]:
            self.model.longest_input = cast('Any', b'secret')
            return super().__iter__()

    class Late(Model):
        @override
        def shortened(self, texts: Sequence[str]) -> Sequence[bool] | None:
            if can_say:
                return Answers(self, [False] * len(texts))
            self.longest_input = cast('Any', b'secret')
            return None

    index = opened(MemoryStore(Database('m')), Late())

    with pytest.raises(IndexCompatibilityError, match=r'^longest_input .* bytes$'):
        _ = built(index)

    assert index.list_builds() == ()


@pytest.mark.parametrize('error', [RuntimeError, KeyboardInterrupt])
@pytest.mark.parametrize('operation', ['build', 'rebuild', 'upsert_records'])
def test_what_stops_the_question_about_shortened_texts_reaches_the_caller_and_leaves_no_build(
    operation: str, error: type[BaseException]
) -> None:
    model = Refusing(100)
    index = opened(MemoryStore(Database('m')), model)
    before = served(index).build_id
    model.error = error('the tokenizer failed')

    with pytest.raises(error) as raised:
        _ = ASKED[operation](index, before)

    assert raised.value is model.error
    assert [status.manifest.build_id for status in index.list_builds()] == [before]


class Misshapen(Model):
    """A model whose answer is what ``answer`` makes of the number of texts, once that is set."""

    answer: Callable[[int], Any] | None = None

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        given = list(texts)
        return super().embed(given) if self.answer is None else self.answer(len(given))


class MisshapenQuery(Model):
    answer: Callable[[], Any] | None = None

    @override
    def embed_query(self, text: str) -> Sequence[float]:
        return super().embed_query(text) if self.answer is None else self.answer()


class RowOfALibrary:
    """What is no number, and says so with a ValueError, as a tensor with several does."""

    def __float__(self) -> float:
        raise ValueError('only one element can be converted')


class RowsOfALibrary(list[Sequence[float]]):
    """A list of vectors as a library gives it that is not NumPy."""

    ndim = 2


QUERY_ANSWERS: dict[str, Callable[[], Any]] = {
    'an-array-of-another-library': lambda: RowsOfALibrary(Model().embed(['alpha'])),
    'a-list-of-one-row-of-another-library': lambda: [RowOfALibrary()],
    'a-list-of-one-vector': lambda: Model().embed(['alpha']),
    'an-array-of-one-row': lambda: np.array(Model().embed(['alpha']), dtype=np.float32),
    'a-list-of-two-vectors': lambda: Model().embed(['alpha', 'beta']),
    'none': lambda: None,
    'a-number': lambda: 1.0,
    'a-text': lambda: 'alpha',
    'texts-for-numbers': lambda: ['1.0'] * 128,
    'an-array-of-texts': lambda: np.array(['alpha'] * 128),
    'an-array-of-dates': lambda: np.ones(128, dtype='datetime64[s]'),
    'an-array-of-complex-numbers': lambda: np.ones(128, dtype=np.complex64),
    'bytes': lambda: bytes(128),
    'a-view-of-bytes': lambda: memoryview(bytes(128)),
    'a-dictionary': lambda: dict.fromkeys(range(128), 1.0),
    'a-set': lambda: set(map(float, range(128))),
    'a-view-that-python-cannot-read': lambda: memoryview(np.ones(128, dtype='>f4')),
    'an-array-with-a-masked-number': lambda: np.ma.masked_equal(np.arange(128.0), 3),
    'numbers-without-end': lambda: itertools.repeat(1.0),
    'too-many-numbers': lambda: [1.0] * 65_537,
    'a-list-of-spans-of-time': lambda: [np.timedelta64(1, 'ns')] * 128,
}


@pytest.mark.parametrize('mode', ['vector', 'hybrid'])
@pytest.mark.parametrize('answer', QUERY_ANSWERS.values(), ids=QUERY_ANSWERS)
def test_a_query_answer_of_a_wrong_shape_is_incompatible(answer: Callable[[], Any], mode: Mode) -> None:
    model = MisshapenQuery()
    index = opened(MemoryStore(Database('m')), model)
    _ = served(index)
    model.answer = answer

    with pytest.raises(IndexCompatibilityError, match=r'(?i)embedding') as refused:
        _ = index.search_page('alpha', mode=mode)

    assert refused.value.code == 'incompatible'


BUILD_ANSWERS: dict[str, Callable[[int], Any]] = {
    'none': lambda _: None,
    'a-number-for-the-list': lambda _: 1.0,
    'a-number-for-each-vector': lambda count: [1.0] * count,
    'none-for-each-vector': lambda count: [None] * count,
    'a-text-for-each-vector': lambda count: ['alpha'] * count,
    'rows-of-texts': lambda count: [['alpha', 'beta']] * count,
    'a-list-of-vectors-for-each-text': lambda count: [[[1.0, 0.0]]] * count,
    'an-array-of-numbers': np.ones,
    'arrays-of-dates': lambda count: np.ones((count, 4), dtype='datetime64[s]'),
    'arrays-of-spans-of-time': lambda count: np.ones((count, 4), dtype='timedelta64[s]'),
    'arrays-of-complex-numbers': lambda count: np.ones((count, 4), dtype=np.complex64),
    'lists-of-complex-numbers': lambda count: [list(np.ones(4, dtype=np.complex64))] * count,
    'bytes-for-each-vector': lambda count: [b'alpha'] * count,
    'a-bytearray-for-each-vector': lambda count: [bytearray(b'alpha')] * count,
    'vectors-without-end': lambda _: itertools.repeat([1.0, 0.0]),
    'a-vector-without-end': lambda count: [itertools.repeat(1.0)] * count,
    'a-dictionary-for-each-vector': lambda count: [{0: 0.5, 1: 0.5}] * count,
    'a-set-for-each-vector': lambda count: [{0.5, 1.0}] * count,
}


@pytest.mark.parametrize('answer', BUILD_ANSWERS.values(), ids=BUILD_ANSWERS)
def test_an_answer_of_a_wrong_shape_stops_a_build_as_incompatible(answer: Callable[[int], Any]) -> None:
    model = Misshapen()
    model.answer = answer
    index = opened(MemoryStore(Database('m')), model)

    with pytest.raises(IndexCompatibilityError, match=r'(?i)embedding') as refused:
        _ = built(index)

    assert refused.value.code == 'incompatible'
    assert index.list_builds() == ()


NUMBERS = (0.1, -0.0, 3.5e13, 1 / 3)
ACCEPTED: dict[str, Callable[[], Any]] = {
    'list': lambda: list(NUMBERS),
    'tuple': lambda: NUMBERS,
    'array-of-float32': lambda: np.array(NUMBERS, dtype=np.float32),
    'array-of-float64': lambda: np.array(NUMBERS, dtype=np.float64),
    'list-of-numpy-numbers': lambda: list(np.array(NUMBERS)),
}


class Given(MemoryStore):
    """Notes the bytes of the vectors that it is given."""

    written: tuple[bytes | None, ...] = ()
    asked: bytes = b''

    @override
    def write(self, build_id: str, rows: Sequence[RecordRow]) -> None:
        self.written = tuple(field.vector for row in rows for field in row.fields)
        super().write(build_id, rows)

    @override
    def candidates(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Candidates:
        self.asked = vector
        return super().candidates(build_id, words, vector, condition)


@pytest.mark.parametrize('vector', ACCEPTED.values(), ids=ACCEPTED)
def test_an_accepted_vector_reaches_the_store_as_the_same_32_bit_numbers(vector: Callable[[], Any]) -> None:
    store, model = Given(Database('m')), Misshapen()
    model.answer = lambda count: [vector() for _ in range(count)]
    index = opened(store, model)
    _ = served(index, [record('C1', 'alpha')])

    _ = index.search_page('alpha', mode='vector')

    packed = struct.pack('<4f', *NUMBERS)
    assert (store.written, store.asked) == ((packed,), packed)


class OldSequence:
    """What Python can iterate over only because it takes positions."""

    def __init__(self, vectors: Sequence[Sequence[float]]) -> None:
        self._vectors = vectors

    def __len__(self) -> int:
        return len(self._vectors)

    def __getitem__(self, position: int) -> Sequence[float]:
        return self._vectors[position]


def refilled(count: int) -> Iterator[Any]:
    """As a library does that saves memory: one array, which holds the next vector each time."""
    row = np.zeros(4, dtype=np.float32)
    for number in range(count):
        row[:] = 0
        row[number % 4] = 1
        yield row


class Refilled(OldSequence):
    def __getitem__(self, position: int) -> Any:
        if position >= len(self):
            raise IndexError
        return next(itertools.islice(refilled(position + 1), position, None))


@pytest.mark.parametrize('answer', [refilled, lambda count: Refilled([()] * count)], ids=['generator', 'sequence'])
def test_an_array_that_is_filled_again_for_each_text_gives_each_text_its_own_vector(
    answer: Callable[[int], Any],
) -> None:
    store, model = Given(Database('m')), Misshapen()
    model.answer = answer
    _ = built(opened(store, model), [record(f'C{number}', f'text {number}') for number in range(4)])

    assert len(set(store.written)) == 4


class OneArray(Model):
    """Returns one array for all texts. The model fills it again for each text, or gives every text the same vector."""

    def __init__(self, fill: Callable[[str], Sequence[float]]) -> None:
        super().__init__(4)
        self.fill: Callable[[str], Sequence[float]] = fill
        self.asked: list[list[str]] = []

    @override
    def embed(self, texts: Iterable[str]) -> Any:
        self.asked.append(list(texts))
        row = np.zeros(4, dtype=np.float32)
        for text in self.asked[-1]:
            row[:] = self.fill(text)
        return [row] * len(self.asked[-1])


def by_letter(text: str) -> Sequence[float]:
    return [float(text[0] == letter) for letter in 'abcz']


@pytest.mark.parametrize(
    'texts',
    [('alpha', 'beta'), ('alpha', 'beta', 'beta'), ('zeta', 'alpha'), ('none', 'alpha'), ('alpha', 'beta', 'alpha')],
)
def test_one_array_that_stands_for_several_texts_ends_the_build(texts: tuple[str, ...]) -> None:
    index = opened(MemoryStore(Database('m')), OneArray(by_letter))

    with pytest.raises(IndexCompatibilityError, match='array of its own') as refused:
        _ = built(index, [record(f'C{number}', text) for number, text in enumerate(texts)])

    assert not any(text in str(refused.value) for text in texts)
    assert index.list_builds() == ()


@pytest.mark.parametrize(
    ('fill', 'texts', 'asked'),
    [
        (lambda _: [1.0, 0.0, 0.0, 0.0], ('alpha', 'beta', 'gamma'), [['alpha']]),
        (lambda _: [0.0, 0.0, 0.0, 0.0], ('alpha', 'beta', 'gamma'), [['alpha']]),
        (lambda text: by_letter(text.lower()), ('alpha', 'Alpha'), [['alpha']]),
        # A model gives a text of a batch other last digits than a text alone.
        (lambda text: [1.0, 0.0, 0.0, 0.05 * (text == 'beta')], ('alpha', 'beta'), [['alpha']]),
        (by_letter, ('alpha',), []),
        (by_letter, ('alpha', 'alpha'), []),
    ],
    ids=['stub', 'zeros', 'without-case', 'rounding', 'one-text', 'equal-texts'],
)
def test_texts_that_have_the_same_vector_also_alone_are_accepted(
    fill: Callable[[str], Sequence[float]], texts: tuple[str, ...], asked: list[list[str]]
) -> None:
    model = OneArray(fill)

    build = built(opened(MemoryStore(Database('m')), model), [record(f'C{n}', text) for n, text in enumerate(texts)])

    assert build.counts is not None and build.counts.vectors == len(texts)
    assert model.asked == [[*texts], *asked]


class InParts(Model):
    """Takes a batch in parts, with one array for each part, which it fills again for each text of the part."""

    def __init__(self, size: int) -> None:
        super().__init__()
        self.size: int = size
        self.asked: list[list[str]] = []

    @override
    def embed(self, texts: Iterable[str]) -> Any:
        self.asked.append(list(texts))
        vectors: list[Any] = []
        for part in itertools.batched(self.asked[-1], self.size):
            row = np.zeros(128, dtype=np.float32)
            for text in part:
                row[:] = by_name(text)
            vectors += [row] * len(part)
        return vectors


def by_name(text: str) -> Sequence[float]:
    """One vector for all spellings of a name, and another one for another name."""
    [vector] = HashingEmbeddingProvider(128).embed([text.casefold()])
    return vector


def names(count: int) -> list[str]:
    return [f'name {number}' for number in range(count)]


def numbered(texts: Sequence[str]) -> list[SourceRecord]:
    return [record(f'C{number}', text) for number, text in enumerate(texts)]


FOUR = ['alpha', 'beta', 'gamma', 'delta']
# Two spellings of one name, which the model rightly gives one vector, beside a larger part that has one array.
SPELLINGS = ['zeta', 'Zeta', 'zeta', 'Zeta']


@pytest.mark.parametrize(
    ('size', 'texts'),
    [
        (2, FOUR),
        (4, names(8)),
        (16, names(32)),
        (2, names(5)),
        (2, ['alpha', 'beta', 'beta', 'gamma', 'gamma', 'delta']),
        (4, [*SPELLINGS, *FOUR]),
        (4, [*FOUR, 'zeta', 'Zeta']),
        # Three spellings that rightly share a vector, more texts than the two that have one array, but one name.
        (3, ['IL-2', 'il-2', 'Il-2', 'alpha', 'beta']),
        (2, ['alpha', 'beta', 'IL-2', 'il-2', 'Il-2']),
    ],
    ids=[
        'of-2',
        'of-4',
        'of-16',
        'one-left-over',
        'texts-repeat',
        'small-group-first',
        'small-group-last',
        'three-spellings-first',
        'three-spellings-last',
    ],
)
def test_one_array_for_each_part_of_a_batch_ends_the_build(size: int, texts: list[str]) -> None:
    model = InParts(size)
    index = opened(MemoryStore(Database('m')), model)

    with pytest.raises(IndexCompatibilityError, match='array of its own') as refused:
        _ = built(index, numbered(texts))

    assert [len(asked) for asked in model.asked] == [len(texts), 1]
    assert not any(text in str(refused.value) for text in texts)
    assert index.list_builds() == ()


# The array holds the vector of the last name, which is right for another spelling of it: only the name between them
# shows the fault.
@pytest.mark.parametrize(
    'texts',
    [('IL-2', 'interleukin 2', 'il-2'), ('interleukin 2', 'IL-2', 'il-2')],
    ids=['spelling-first', 'other-name-first'],
)
@pytest.mark.parametrize(('size', 'others'), [(64, []), (3, ['alpha'])], ids=['one-array', 'one-for-each-part'])
def test_one_array_for_the_names_of_a_record_is_found_also_if_two_are_spellings(
    size: int, others: list[str], texts: tuple[str, str, str]
) -> None:
    model = InParts(size)
    index = opened(MemoryStore(Database('m')), model)

    with pytest.raises(IndexCompatibilityError, match='array of its own') as refused:
        _ = built(index, [record('C0', *texts), *(record(f'X{text}', text) for text in others)])

    assert model.asked == [[*texts, *others], ['interleukin 2']]
    assert not any(text in str(refused.value) for text in texts)
    assert index.list_builds() == ()


class InOneMatrix(Model):
    """Takes a batch in parts and fills one matrix again for each part. Its rows are the vectors that it gives.

    Each of the ``names`` has a vector of its own, so that no two of them rightly share one.
    """

    def __init__(self, rows: int) -> None:
        super().__init__()
        self.matrix = np.zeros((rows, 128), dtype=np.float32)
        self.asked: list[list[str]] = []

    @override
    def embed(self, texts: Iterable[str]) -> Any:
        self.asked.append(list(texts))
        vectors: list[Any] = []
        for part in itertools.batched(self.asked[-1], len(self.matrix)):
            for row, text in enumerate(part):
                self.matrix[row] = 0
                self.matrix[row, int(text.removeprefix('name '))] = 1
                vectors.append(self.matrix[row])
        return vectors


# The last part holds 16, 15 and 1 of the 64 texts: so many rows of the first part are filled again.
@pytest.mark.parametrize('rows', [48, 49, 63])
def test_one_matrix_that_is_filled_again_for_each_part_of_a_batch_ends_the_build(rows: int) -> None:
    texts, model = names(64), InOneMatrix(rows)
    index = opened(MemoryStore(Database('m')), model)

    with pytest.raises(IndexCompatibilityError, match='array of its own') as refused:
        _ = built(index, numbered(texts))

    assert [len(asked) for asked in model.asked] == [len(texts), 1]
    assert not any(text in str(refused.value) for text in texts)
    assert index.list_builds() == ()


class Spellings(Model):
    """Gives all spellings of a name one vector, and keeps it: the same text gets the same array again."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: list[list[str]] = []
        self.kept: dict[str, Any] = {}

    @override
    def embed(self, texts: Iterable[str]) -> Any:
        self.asked.append(list(texts))
        return [self.kept.setdefault(text, np.array(by_name(text), dtype=np.float32)) for text in self.asked[-1]]


@pytest.mark.parametrize(
    ('texts', 'alone'),
    [
        # Two different texts share a vector, however many others there are: one of them is embedded alone, of the
        # first group at a tie. It is not the last of that group, and the first one if all are spellings of one name.
        (['alpha', 'Alpha', 'beta', 'Beta'], ['alpha']),
        (['alpha', 'Alpha', 'beta', 'gamma'], ['alpha']),
        (['alpha', 'Alpha', 'beta'], ['alpha']),
        (['alpha', 'Alpha', 'beta', 'beta', 'beta', 'beta'], ['alpha']),
        (['alpha', 'Alpha', 'beta', 'gamma', 'delta'], ['alpha']),
        (['alpha', 'Alpha', 'beta', 'Beta', 'c', 'd', 'e', 'f', 'g'], ['alpha']),
        (['alpha', 'Alpha', 'alpha', 'Alpha', 'alpha', 'Alpha', 'beta', 'gamma', 'delta'], ['alpha']),
        ([*names(20), 'alpha', 'Alpha'], ['alpha']),
        (['IL-2', 'il-2', 'Il-2'], ['IL-2']),
        # The same text shares nothing with another one.
        (['alpha', 'alpha', 'beta', 'beta', 'gamma'], list[str]()),
    ],
    ids=[
        'all',
        'half',
        'two-of-three',
        'repeated-rest',
        'two-of-five',
        'two-pairs-of-nine',
        'repeated',
        'one-pair-of-many',
        'only-spellings',
        'cache',
    ],
)
def test_one_more_text_is_embedded_if_any_two_different_texts_share_a_vector(
    texts: list[str], alone: list[str]
) -> None:
    model = Spellings()

    build = built(opened(MemoryStore(Database('m')), model), numbered(texts))

    assert build.counts is not None and build.counts.vectors == len(texts)
    assert model.asked == [texts, *([alone] if alone else [])]


@pytest.mark.parametrize(
    'alone',
    [(4.0, 0.0, 0.0, 0.0), (2.1, 0.0, 0.0, 0.0), (0.0, 2.0, 0.0, 0.0)],
    ids=['different-magnitude', 'five-percent-longer', 'different-direction'],
)
def test_dot_refuses_a_shared_vector_that_changes_when_embedded_alone(alone: Sequence[float]) -> None:
    model = OneArray(lambda text: alone if text == 'alpha' else (2.0, 0.0, 0.0, 0.0))
    model.similarity = 'dot'
    index = opened(MemoryStore(Database('m')), model)

    with pytest.raises(IndexCompatibilityError, match='array of its own') as refused:
        _ = built(index, numbered(['alpha', 'beta']))

    assert refused.value.code == 'incompatible'
    assert model.asked == [['alpha', 'beta'], ['alpha']]
    assert index.list_builds() == ()


@pytest.mark.parametrize(
    ('similarity', 'magnitude'),
    [('dot', 2.0), ('dot', 2.0 + 2**-22), ('dot', 2.01), ('cosine', 4.0)],
    ids=['dot-matching', 'dot-rounding', 'dot-half-percent-longer', 'cosine-scaled'],
)
def test_a_shared_vector_that_agrees_under_the_providers_similarity_is_accepted(
    similarity: Similarity, magnitude: float
) -> None:
    model = OneArray(lambda text: (magnitude if text == 'alpha' else 2.0, 0.0, 0.0, 0.0))
    model.similarity = similarity

    build = built(opened(MemoryStore(Database('m')), model), numbered(['alpha', 'beta']))

    assert build.counts is not None and build.counts.vectors == 2
    assert model.asked == [['alpha', 'beta'], ['alpha']]


def test_vectors_without_an_end_are_refused_and_leave_no_build() -> None:
    class Endless(Model):
        @override
        def embed(self, texts: Iterable[str]) -> Any:
            return itertools.repeat([1.0, 0.0])

    index = opened(MemoryStore(Database('m')), Endless())

    with pytest.raises(IndexCompatibilityError, match='unexpected vector count'):
        _ = built(index)

    assert index.list_builds() == ()


@pytest.mark.parametrize('changed', [{'model': 'other'}, {'name': 'other'}, {'revision': 'other'}, {'revision': None}])
def test_a_model_that_changes_during_the_first_batch_leaves_no_build(changed: dict[str, object]) -> None:
    class Reloaded(Model):
        @override
        def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
            vectors = super().embed(texts)
            for name, value in changed.items():
                setattr(self, name, value)
            return vectors

    index = opened(MemoryStore(Database('m')), Reloaded(revision='v1'))

    with pytest.raises(IndexCompatibilityError, match='The model changed'):
        _ = built(index)

    assert index.list_builds() == ()


def test_a_model_that_learns_its_revision_and_changes_before_the_question_about_shortened_texts_is_refused() -> None:
    class Learning(Model):
        @override
        def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
            self.revision = 'v1'
            return super().embed(texts)

        @override
        def shortened(self, texts: Sequence[str]) -> Sequence[bool] | None:
            self.revision = 'v2'
            return None

    index = opened(MemoryStore(Database('m')), Learning(revision=None))

    with pytest.raises(IndexCompatibilityError, match='The model changed'):
        _ = built(index)

    assert index.list_builds() == ()


@pytest.mark.parametrize('place', [1, 2, 3], ids=['before the second vector', 'before the third', 'after the last'])
def test_a_model_that_learns_its_revision_and_changes_between_the_vectors_of_one_batch_is_refused(place: int) -> None:
    class Learning(Model):
        @override
        def embed(self, texts: Iterable[str]) -> Any:
            for number, vector in enumerate(super().embed(texts)):
                self.revision = 'v1' if number < place else 'v2'
                yield vector
            self.revision = 'v2'

    index = opened(MemoryStore(Database('m')), Learning(revision=None))

    with pytest.raises(IndexCompatibilityError, match='The model changed'):
        _ = built(index, [record(key, 'alpha') for key in ('C1', 'C2', 'C3')])

    assert index.list_builds() == ()


def test_a_provider_may_change_the_list_of_texts_that_it_gets() -> None:
    class Cutting(Limited):
        @override
        def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
            given = cast('list[str]', texts)
            vectors = super().embed(list(given))
            given.clear()
            return vectors

        @override
        def shortened(self, texts: Sequence[str]) -> Sequence[bool] | None:
            answers = super().shortened(list(texts))
            cast('list[str]', texts).clear()
            return answers

    supplied = [record('C1', 'alpha beta gamma delta epsilon', 'one two three four five')]
    counts = [
        built(opened(MemoryStore(Database('m')), model), supplied).shortened for model in (Limited(9), Cutting(9))
    ]

    assert counts[0] is not None and sum(counts[0].kinds.values())
    assert counts[0] == counts[1]


class Replaced(Model):
    """Another model is there from one reading of its revision on. A late one says it only once it has embedded."""

    def __init__(self, reading: int, *, late: bool) -> None:
        super().__init__()
        self.left: int = reading
        self.late: bool = late
        self.used: set[str] = set()
        self.shown: set[str | None] = set()

    @override
    def __getattribute__(self, name: str) -> Any:
        if name != 'revision':
            return super().__getattribute__(name)
        self.left -= 1
        revision = None if self.late and not self.used else self.now()
        self.shown.add(revision)
        return revision

    def now(self) -> str:
        return 'v1' if self.left > 0 else 'v2'

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        self.used.add(self.now())
        return super().embed(texts)


@pytest.mark.parametrize('late', [False, True])
def test_a_build_never_names_another_model_than_that_of_its_vectors(late: bool) -> None:
    refused = 0
    for reading in range(1, 30):
        model = Replaced(reading, late=late)
        try:
            build = built(opened(MemoryStore(Database('m')), model), [record('C1', 'alpha')])
        except IndexCompatibilityError:
            refused += 1
            continue
        assert build.embedding is not None
        # Nobody can notice a model that was gone before it told its revision.
        assert model.used == {build.embedding.revision} or not model.used & model.shown, reading

    assert refused


def test_a_similarity_that_is_changed_to_an_unknown_one_is_refused_before_anything_is_embedded() -> None:
    model = Model()
    index = opened(MemoryStore(Database('m')), model)
    model.similarity = cast('Any', 'euclid')

    with pytest.raises(IndexCompatibilityError) as refused:
        _ = built(index)

    assert (refused.value.code, model.calls) == ('unknown_similarity', 0)


def test_a_model_can_learn_its_revision_while_it_embeds_the_first_texts() -> None:
    class Late(Model):
        @override
        def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
            self.revision = 'v1'
            return super().embed(texts)

    manifest = built(opened(MemoryStore(Database('m')), Late(revision=None)))

    assert manifest.embedding is not None and manifest.embedding.revision == 'v1'


def test_the_default_embed_query_keeps_the_error_of_the_provider_as_its_cause() -> None:
    error = TypeError('the tokenizer got no text')

    class Failing(list[Any]):
        @override
        def __iter__(self) -> Iterator[Any]:
            raise error

    model = Misshapen()
    index = opened(MemoryStore(Database('m')), model)
    _ = served(index)
    model.answer = lambda _: Failing([[1.0]])

    with pytest.raises(IndexCompatibilityError) as refused:
        _ = index.search_page('alpha')

    assert refused.value.__cause__ is error


def test_vectors_that_give_another_number_than_they_say_are_refused() -> None:
    class Wrong(list[float]):
        @override
        def __len__(self) -> int:
            return 2

    model = Misshapen()
    model.answer = lambda count: [Wrong([1.0] * (2 + number % 2)) for number in range(count)]

    with pytest.raises(IndexCompatibilityError, match='inconsistent vector dimensions'):
        _ = built(opened(MemoryStore(Database('m')), model))


def test_vectors_that_only_have_positions_are_accepted() -> None:
    model = Misshapen()
    model.answer = lambda count: OldSequence([(1.0, 0.0)] * count)

    manifest = built(opened(MemoryStore(Database('m')), model))

    assert manifest.embedding is not None and manifest.embedding.dimensions == 2


def test_an_answer_that_fails_when_it_is_read_keeps_the_error_of_the_provider_as_its_cause() -> None:
    error = TypeError('the tokenizer got no text')

    class Failing(list[Any]):
        @override
        def __iter__(self) -> Iterator[Any]:
            raise error

    model = Misshapen()
    model.answer = lambda _: Failing()

    with pytest.raises(IndexCompatibilityError) as refused:
        _ = built(opened(MemoryStore(Database('m')), model))

    assert refused.value.__cause__ is error


def test_a_type_error_late_out_of_a_generator_of_embed_query_reaches_the_caller_unchanged() -> None:
    error = TypeError('the tokenizer got no text')

    def numbers() -> Iterator[float]:
        yield 1.0
        raise error

    model = MisshapenQuery()
    index = opened(MemoryStore(Database('m')), model)
    _ = served(index)
    model.answer = numbers

    with pytest.raises(TypeError) as raised:
        _ = index.search_page('alpha')

    assert raised.value is error


@pytest.mark.parametrize('method', ['embed', 'shortened'])
def test_a_type_error_while_the_answer_of_the_model_is_read_reaches_the_caller_unchanged(method: str) -> None:
    """An answer can be computed only while it is read, so this error too is one of the model."""
    error = TypeError('the tokenizer got no text')

    def later(*_: object) -> Iterator[Any]:
        yield from ()
        raise error

    model = Model()
    setattr(model, method, later)

    with pytest.raises(TypeError) as raised:
        _ = built(opened(MemoryStore(Database('m')), model))

    assert raised.value is error


class InAView(Model):
    """Gives its vectors in a container that has a length and no places."""

    @override
    def embed(self, texts: Iterable[str]) -> Any:
        return dict(enumerate(super().embed(texts))).values()


def test_vectors_in_a_container_without_places_serve_a_build_and_a_query() -> None:
    index = opened(MemoryStore(Database('m')), InAView())
    _ = served(index)

    assert index.search_page('alpha', mode='vector').hits != ()
