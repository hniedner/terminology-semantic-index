"""What a database has to do to hold an index. The rules of the index itself are in the engine, once for every store.

Rows of a build never change after ``finish``, so no operation needs a transaction that spans another one. Only the
catalog changes in place, and it is replaced as a whole and on a condition. Every operation may be called from several
threads, processes and hosts at once.

A store raises ``BuildGoneError`` for a build that it does not hold, ``CatalogConflictError`` for a lost race, and
``IndexStorageError`` if the database cannot be used or holds damaged rows. One operation gives a complete answer for
its build or raises. What a read gives before ``finish`` is not defined; the engine reads only builds that the catalog
calls complete. Across operations a build can be removed meanwhile; the engine notices that by reading the version of
the catalog again at the end.

Texts, words, names, keys, sources and the names and values of attributes are data. A store binds or quotes them, so
that no character in them has a meaning. No error names a credential.

The engine splits texts and queries into words, not the database. A word has 1 to 255 letters, digits and marks, such as
accents and vowel signs. The words of today hold no mark, but a later analyser may keep them. A store indexes exactly
the words it gets and compares them by code point: it splits and folds nothing, and knows no stems and no stop words. So
a query matches the same fields in every store. No operation asks for a phrase.

The engine keeps to these rules, and what a store does otherwise is not defined: the collection exists before a build is
created; one builder creates, writes and finishes a build, one call after another; a build id is never used again after
``remove``; a record is written once and has at least one field with a vector; vectors have the dimensions of the build;
no single word and no name is an empty text; the key and the source of a record have at most ``LONGEST_ID`` bytes
together; no text of any kind holds a NUL or a lone surrogate, which PostgreSQL cannot store; filters use attributes of
the build; and a thread reads an iterator to its end or closes it before it calls the store again.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from dataclasses import field
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import Protocol
from typing import runtime_checkable

from .decoding import read_build_id
from .decoding import read_list
from .decoding import read_number
from .decoding import read_object
from .decoding import read_optional
from .decoding import read_text
from .errors import IndexStateError
from .words import is_storable

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Generator
    from collections.abc import Iterable
    from collections.abc import Sequence
    from contextlib import AbstractContextManager

    import numpy as np

    from .arrays import Array
    from .catalog import Counts
    from .embeddings import Similarity


@runtime_checkable
class WordStartCompletion(Protocol):
    """An optional completion by word beginnings, independent of whole-name completion."""

    def complete_word_starts(
        self, build_id: str, prefix: str, words: tuple[str, ...], condition: Filter, limit: int
    ) -> tuple[tuple[RecordId, int, str], ...]:
        """Both query forms are normalized by the engine. Return up to ``limit + 1`` distinct records in order.

        Each typed word must begin an indexed word in one exact-enabled text. Apply the filter before choosing one
        name per record. Put whole-name prefixes first, then compare kind, text length, text, key and source. Each
        row holds the record, the kind number and the original text.
        """
        ...


# Of the key and the source of a record together, in bytes of UTF-8. A B-tree index of PostgreSQL holds at most 2,704
# bytes in one entry, and a keyword of OpenSearch 32,766.
LONGEST_ID = 2_048


class CatalogConflictError(IndexStateError):
    """Another writer replaced the catalog since it was read."""

    code: str = 'catalog_conflict'


class BuildGoneError(IndexStateError):
    """The store holds no such build: it was never created, or it was removed."""

    code: str = 'build_gone'


def require_build_id(value: str) -> None:
    """``ValueError`` for any other text. Only a hexadecimal id can become part of a statement or of a name."""
    _ = read_build_id(value)


def gone(build_id: str) -> BuildGoneError:
    return BuildGoneError(f'The store holds no build {build_id}')


class RecordId(NamedTuple):
    """A record of a build. The order of the fields is the order of records with equal scores."""

    key: str
    source: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Layout:
    """What a build needs prepared: the names of its attributes and the shape of its vectors."""

    attributes: tuple[str, ...]
    dimensions: int
    similarity: Similarity


@dataclass(frozen=True, slots=True, kw_only=True)
class FieldRow:
    """One text of a record.

    ``kind`` is the position of its kind in the order of priority. ``words`` are what the word index holds, or None if
    the kind is not searched by words. ``name`` is the normalised text that a query must equal, or None if the kind is
    not used for exact matches. ``vector`` holds little-endian float32 numbers, or None if the kind is not embedded.
    """

    kind: int
    text: str
    words: tuple[str, ...] | None
    name: str | None
    vector: bytes | None


@dataclass(frozen=True, slots=True, kw_only=True)
class RecordRow:
    """A record as a build stores it. ``payload`` is JSON that the store returns as it is.

    The name of an attribute has 1 to 64 characters out of ASCII letters, digits, ``-`` and ``_``. One without values is
    the same as a missing one, and ``scan`` may leave it out.
    """

    id: RecordId
    payload: str
    fields: tuple[FieldRow, ...]
    attributes: Mapping[str, tuple[str, ...]] = field(default_factory=dict[str, tuple[str, ...]])


@dataclass(frozen=True, slots=True, kw_only=True)
class Filter:
    """Conditions on attributes, which must all hold.

    A record passes ``any_of`` if it has one of the listed values, and ``none_of`` if it has none of them. So an
    attribute with an empty tuple in ``any_of`` lets nothing pass, and one in ``none_of`` everything. Values are
    compared exactly, letter case included.
    """

    any_of: Mapping[str, tuple[str, ...]] = field(default_factory=dict[str, tuple[str, ...]])
    none_of: Mapping[str, tuple[str, ...]] = field(default_factory=dict[str, tuple[str, ...]])


@dataclass(frozen=True, slots=True, kw_only=True)
class Candidates:
    """The records that compete for a page with all their fields, one entry of each array for a field.

    ``records`` are in the order of ``RecordId``: for an exact store all that pass the filter, for a store with a window
    only those in play. ``record`` holds positions in ``records``. A field has the lexical score NaN if it holds no word
    of the query, and the similarity NaN if it has no vector. The same query always gives the fields in the same order.
    """

    records: Sequence[RecordId]
    record: Array[np.int32]
    kind: Array[np.int8]
    lexical: Array[np.float64]
    similarity: Array[np.float32]


# As many fields as no build has: whoever asks for this many gets all.
EVERY_FIELD = 2**31 - 1


@dataclass(frozen=True, slots=True, kw_only=True)
class Nearest:
    """The fields that can decide the first places of a search, one entry of each array for a field.

    ``record`` holds the numbers that the store gave the records. The fields are in the order of these numbers, and
    those of one record as they were written. ``lexical`` and ``similarity`` are as in ``Candidates``.

    A field that passes the filter and is missing here holds no word of the query, and it has no vector or a similarity
    below ``threshold``, which is minus infinity if none is missing. ``lowest`` and ``highest`` are the smallest and the
    largest similarity of all fields that pass, sent or not, and NaN if none has a vector. ``total`` counts the records
    that pass.
    """

    record: Array[np.int32]
    kind: Array[np.int8]
    lexical: Array[np.float64]
    similarity: Array[np.float32]
    threshold: float
    lowest: float
    highest: float
    total: int


class StoredCatalog(NamedTuple):
    version: str
    document: str


class Store(Protocol):
    """One collection in a database."""

    @property
    def location(self) -> str:
        """Where the collection is, for messages; without credentials."""
        ...

    @property
    def ranking(self) -> str:
        """The identity of everything in this store that decides scores and their order.

        It may ask the server for its version, and then raise ``IndexStorageError``.
        """
        ...

    @property
    def window(self) -> int | None:
        """How many records ``words`` and ``candidates`` take by one kind of score, or None if they take all.

        A store with a window takes this many records with the best lexical score and as many with the best similarity,
        or all if fewer match. The score of a record is that of its best field. Records with equal scores at the edge
        are taken in their order, so the same query always gets the same candidates. ``words`` takes only the first
        group.
        """
        ...

    def catalog_version(self) -> str | None:
        """The version of the latest catalog, or None if the collection does not exist.

        A version never names two documents, also not after an old copy of the database was restored.
        """
        ...

    def read_catalog(self) -> StoredCatalog | None:
        """The latest catalog, or None if the collection does not exist."""
        ...

    def replace_catalog(self, document: str, expected: str | None) -> str:
        """Store the document if the version is still ``expected`` and return the new version.

        With None the collection must not exist yet, and is created. Any other text than the current version is a lost
        race.
        """
        ...

    def lease(self, build_id: str) -> AbstractContextManager[None]:
        """Held while a build runs, so that ``is_abandoned`` can tell whether its builder is alive.

        A store that cannot tell gives a context that does nothing. Leaving it raises no error, which would hide the
        result of the build.
        """
        ...

    def is_abandoned(self, build_id: str) -> bool | None:
        """Whether nobody holds the lease of this build, or None if the store cannot tell."""
        ...

    def create(self, build_id: str, layout: Layout) -> None:
        """Prepare an empty build. ``IndexStateError`` if it exists already, and nothing changes."""
        ...

    def write(self, build_id: str, rows: Sequence[RecordRow]) -> None:
        """Add records. ``IndexStateError`` after ``finish``.

        If the database fails, some records may be missing, and the build must be removed: ``finish`` refuses it with
        ``IndexStateError`` or ``IndexStorageError``, or the build is complete, because only the answer was lost.
        """
        ...

    def finish(self, build_id: str) -> None:
        """Make every row visible to every reader and build the search structures.

        On an intact, finished build, SQLite raises ``IndexStateError`` and PostgreSQL returns. OpenSearch reapplies the
        write block, validates the index and refreshes it without writing totals again.
        """
        ...

    def counts(self, build_id: str) -> Counts:
        """The rows of a finished build, counted as a search finds them, not as they were written.

        A field that was written with a vector counts as one, also if the database cannot hold a vector of zeros.
        """
        ...

    def remove(self, build_id: str) -> None:
        """Delete a build with all its rows. A build that is not there is no error.

        It may wait for reads of the build that have begun.
        """
        ...

    def read(self, build_id: str, records: Iterable[RecordId]) -> Mapping[RecordId, str]:
        """The payloads of these records, without the ones that the build does not hold.

        The engine treats a missing record of a hit as damage, so no store has to.
        """
        ...

    def scan(self, build_id: str) -> Generator[RecordRow]:
        """Every record in the order of ``RecordId``, with fields in their written order, without words and vectors.

        The engine makes both again from the text.
        """
        ...

    def embedded(self, build_id: str) -> Generator[tuple[RecordId, int, str, bytes]]:
        """Every field with a vector, in the order of ``RecordId`` and then as written: record, kind, text and vector.

        The vector holds little-endian float32 numbers. In a build for the cosine a store may have changed its length.
        """
        ...

    def exact(self, build_id: str, name: str, condition: Filter, limit: int) -> Mapping[RecordId, int]:
        """The records with a field of this name, and the first kind in the order of priority that has it.

        Only the first ``limit`` of them, because very many records can share a name: in the order of the key and then
        the source, by code point and not by the collation of a database. The last record that is given has its first
        kind too. ``limit`` is from 1 to ``sys.maxsize``. The window of a store does not count here.
        """
        ...

    def words(self, build_id: str, words: Sequence[str], condition: Filter) -> Generator[tuple[RecordId, int, float]]:
        """The fields that hold one of the words, in any order: the record, the kind and the lexical score.

        The engine passes at most 64 words; all are searched, and one that is asked twice counts twice. A larger score
        is better. With all else equal, a field scores higher if it holds the word more often, and in most databases if
        fewer fields hold it. A filter does not change the score of a field.

        It is separate from ``candidates`` so that word search needs no NumPy.
        """
        ...

    def candidates(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Candidates:
        """The records that compete in vector or hybrid search. Without words, no field has a lexical score.

        ``vector`` is a query as little-endian float32 numbers. Similarity is the plain cosine or dot product; with a
        vector of zeros it is 0.
        """
        ...

    def total(self, build_id: str, words: Sequence[str] | None, name: str | None, condition: Filter) -> int:
        """The number of records that pass the filter and, unless both are None, hold a word or the name.

        It is exact, also in a store with a window, and uses the words as ``words`` does.
        """
        ...


@runtime_checkable
class PageFields(Protocol):
    """The optional lookup of stored texts and unscaled scores for records already ranked on a page."""

    def page_fields(
        self, build_id: str, records: Sequence[RecordId], words: Sequence[str], vector: bytes | None
    ) -> tuple[PageField, ...]:
        """Give every field of these records, including fields without a word score or a vector.

        Give each field's raw scores as in the answer that made the page, equal to the last bit. Its ``position`` is
        its position in the stored record.
        """
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class PageField:
    """One stored field of a page record, with its position and any unscaled scores."""

    record: RecordId
    position: int
    kind: int
    text: str
    lexical: float | None
    similarity: float | None


@runtime_checkable
class AllWordSearch(Protocol):
    """The optional lexical condition that one text must satisfy every group of words."""

    def words_all(
        self, build_id: str, words: Sequence[str], groups: Sequence[Sequence[str]], condition: Filter
    ) -> Generator[tuple[RecordId, int, float]]:
        """As ``words``, with the same scores, but only texts that hold a word from every group."""
        ...

    def total_all(self, build_id: str, groups: Sequence[Sequence[str]], name: str | None, condition: Filter) -> int:
        """Distinct records that pass the filter and have an eligible text or the exact name."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class WordPage:
    """A page of a word search that the store ranked itself, and what the engine needs of all other texts."""

    # The record, the kind and the raw score of its best text.
    rows: tuple[tuple[RecordId, int, float], ...]
    # Of the raw scores of all texts that qualify, also those of records left out. NaN if there are none.
    lowest: float
    highest: float
    # The records with such a text, without those left out.
    total: int


@runtime_checkable
class WordPages(Protocol):
    """The optional search by words that gives one page, and not every text that holds a word."""

    def words_page(  # noqa: PLR0913 - what one page depends on
        self,
        build_id: str,
        words: Sequence[str],
        condition: Filter,
        *,
        groups: Sequence[Sequence[str]] | None,
        kinds: Collection[int] | None,
        without: Collection[RecordId],
        offset: int,
        limit: int,
    ) -> WordPage | None:
        """The page of what ``words`` gives, or None if this build cannot, so that the engine asks for all rows.

        ``groups``: only texts with a word from every group, as in ``words_all``. ``kinds``: only texts of these kinds.
        ``without``: records that are on no page, but whose texts still count for ``lowest`` and ``highest``.

        The score of a record is that of its best text, and its kind the lowest one with this score. The order is that
        of ``(score - lowest) / (highest - lowest)`` in 64-bit numbers, the largest first, then of key and source. If
        all scores are the same, that of key and source.
        """
        ...


@runtime_checkable
class PhraseSearch(Protocol):
    """The optional search for texts that hold the words next to each other, in this order."""

    def words_phrase(
        self, build_id: str, words: tuple[str, ...], condition: Filter, names_only: bool
    ) -> Generator[tuple[RecordId, int, float]]:
        """As ``words``, with the same scores, but only texts that hold the phrase, and all of them.

        ``names_only``: only texts that can be found by their exact name.
        """
        ...


@runtime_checkable
class VectorSearch(Protocol):
    """A store that can lose the search by vector while the search by words still works. Not every store can."""

    def require_vectors(self, build_id: str) -> None:
        """``IndexCapabilityError``, with the reason, if this handle cannot compare vectors. It compares none."""
        ...


@runtime_checkable
class Compacting(Protocol):
    """A store that can make a finished build smaller after the catalog has it as complete. Not every store does."""

    def compact(self, build_id: str) -> None:
        """Free the space that the build does not need. What it holds, and every score and order, stays the same.

        ``IndexStorageError`` if that fails: the build still serves. ``BuildGoneError`` if it is not there.
        """
        ...


@runtime_checkable
class Checking(Protocol):
    """A store whose tables or indexes others can change in a way that makes answers wrong without an error."""

    def require_as_made(self, build_id: str) -> None:
        """An error that names the difference, if a build is not kept in the way in which this store made it."""
        ...


class Narrowed(Protocol):
    """One vector or hybrid search in one read of a build."""

    def nearest(self, fields: int) -> Nearest:
        """All fields with a word of the query, and about ``fields`` of the others: those with the largest similarity.

        If at most ``fields`` pass the filter, it gives all, with the threshold minus infinity.
        """
        ...

    def identify(self, numbers: Sequence[int]) -> list[RecordId]:
        """The records with these numbers, in the order asked. ``IndexStorageError`` if the build does not hold one."""
        ...


@runtime_checkable
class Marking(Protocol):
    """A store that can tell without a count of every row whether a build is still as it was. Not every store can."""

    def mark(self, build_id: str) -> object:
        """What a cheap look at the build finds now. It equals an earlier one only if no row was lost or hidden since.

        A store that notices this only after a while says after how long. It raises the same errors as ``counts``.
        """
        ...


@runtime_checkable
class Waiting(Protocol):
    """A store that can wait for a server which has too much to do now. Not every store needs to."""

    def waiting(self) -> AbstractContextManager[None]:
        """Inside, in this thread, a refused request is sent again after a pause, so that it does not cost a build."""
        ...


_retry_pauses: ContextVar[tuple[int, ...]] = ContextVar('retry_pauses', default=())


@contextmanager
def _without_waiting() -> Generator[None]:
    """A new search starts without the retries of the operation that called it."""
    before = _retry_pauses.set(())
    try:
        yield
    finally:
        _retry_pauses.reset(before)


@runtime_checkable
class Endangered(Protocol):
    """A store that knows of a danger which it cannot prevent, such as a fault of the database."""

    def danger(self) -> str | None:
        """What can happen to a build here and what helps, in a sentence for the operator, or None."""
        ...


@runtime_checkable
class Narrowing(Protocol):
    """A store that can answer vector and hybrid search without giving every field. Only for one without a window.

    The engine still ranks. It asks for more fields if those that came do not decide the page.
    """

    def narrow(
        self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter
    ) -> AbstractContextManager[Narrowed]:
        """Begin a search with the arguments of ``candidates``. It sees one state of the build until it is left."""
        ...


def stored_fields(value: object) -> tuple[FieldRow, ...]:
    """The fields of a record from JSON: kind, text and name of each. A damaged one raises ``TypeError`` or the like."""
    return tuple(_stored_field(read_list(each)) for each in read_list(value))


def _stored_field(parts: list[object]) -> FieldRow:
    kind, text, name = parts
    return FieldRow(
        kind=read_number(kind), text=_stored_text(text), words=None, name=read_optional(_stored_text, name), vector=None
    )


def stored_attributes(value: object) -> dict[str, tuple[str, ...]]:
    return {name: tuple(map(_stored_text, read_list(each))) for name, each in read_object(value).items()}


def _stored_text(value: object) -> str:
    """A text that a build would refuse was never written by one."""
    text = read_text(value)
    if not is_storable(text):
        raise ValueError
    return text
