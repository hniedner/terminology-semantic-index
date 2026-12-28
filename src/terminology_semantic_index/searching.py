"""A page of one build: which questions the store is asked, and how its answers become hits."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from itertools import chain
from operator import index
import sys
from typing import TYPE_CHECKING
from typing import Literal
from typing import SupportsIndex
from typing import cast

from .arrays import load_numpy
from .building import embedding_of
from .building import require_kept_model
from .building import require_same_model
from .decoding import read_json
from .errors import IndexCapabilityError
from .errors import IndexCompatibilityError
from .errors import IndexQueryError
from .errors import IndexStorageError
from .errors import shown
from .fusion import MODES
from .fusion import Span
from .fusion import rank_candidates
from .fusion import rank_matches
from .profile import has_kind
from .results import Hit
from .results import Record
from .store import LONGEST_ID
from .store import Filter
from .store import RecordId
from .vectors import vector_bytes
from .words import find_words
from .words import is_blank
from .words import is_storable
from .words import name_key
from .words import own_texts
from .words import plain
from .words import split_words

if TYPE_CHECKING:
    from .catalog import Manifest
    from .embeddings import EmbeddingProvider
    from .fusion import Mode
    from .fusion import Ranked
    from .fusion import Ranking
    from .store import Candidates
    from .store import Store

__all__ = ['Query', 'Search', 'find_page', 'find_record', 'read_payload', 'words_not_searched']

MAX_QUERY_LENGTH = 10_000
# SQLite and OpenSearch refuse a condition of about 1,000 parts.
MOST_ATTRIBUTES = 500
# Of all attributes together. Several times as many can end a small OpenSearch for lack of memory, minutes later.
MOST_VALUES = 65_536
# The owner-approved 64-word prefix bounds the work of a word search, not the vector input.
_MOST_WORDS = 64


@dataclass(frozen=True, slots=True, kw_only=True)
class Query:
    """What a search asks for. ``IndexQueryError`` if no build could answer it."""

    text: str
    limit: int
    mode: Mode
    offset: int
    condition: Filter

    def __post_init__(self) -> None:
        limit, offset = _whole(self.limit), _whole(self.offset)
        if limit < 1 or offset < 0:
            raise IndexQueryError('A page needs a positive whole number as limit and one of at least 0 as offset')
        # A number of NumPy would go on into requests and ranks. JSON has no such type, and a small one overflows.
        object.__setattr__(self, 'limit', limit)
        object.__setattr__(self, 'offset', offset)
        if not isinstance(cast('object', self.mode), str) or self.mode not in MODES:
            raise IndexQueryError(f'The search mode must be one of: {", ".join(MODES)}')
        object.__setattr__(self, 'text', _own_text(self.text, self.mode))
        object.__setattr__(self, 'condition', _own_condition(self.condition))

    @property
    def span(self) -> Span:
        return Span(self.offset, self.limit)


def _whole(number: SupportsIndex) -> int:
    """The number, also one of NumPy, or -1 for what is no whole one. So is ``True``, although Python counts with it."""
    try:
        return -1 if isinstance(number, bool) else index(number)
    except TypeError:
        return -1


def _own_text(text: str, mode: Mode) -> str:
    """The content of the text, which its class could hide from a check."""
    if not isinstance(cast('object', text), str):
        raise IndexQueryError('A query must be a text')
    content = plain(text)
    if len(content) > MAX_QUERY_LENGTH:
        raise IndexQueryError(f'A query can have at most {MAX_QUERY_LENGTH} characters')
    _require_storable(content, 'A query')
    return _own_blank(mode) if is_blank(content) else content


def _own_blank(mode: Mode) -> str:
    """By words it finds nothing, not even one of the letters that do not show."""
    if mode != 'lexical':  # a model gives a vector for it too, and with that any records
        raise IndexQueryError('A query in vector or hybrid mode cannot be blank')
    return ''


def _require_storable(text: str, what: str) -> None:
    if not is_storable(text):
        raise IndexQueryError(f'{what} cannot contain a NUL character or a lone surrogate')


def _own_condition(condition: Filter) -> Filter:
    if not isinstance(cast('object', condition), Filter):
        raise IndexQueryError('A condition must be a Filter')
    own = Filter(any_of=_own(condition.any_of), none_of=_own(condition.none_of))
    if len(own.any_of) + len(own.none_of) > MOST_ATTRIBUTES:
        raise IndexQueryError(f'A filter can have at most {MOST_ATTRIBUTES} attributes')
    count = sum(map(len, chain(own.any_of.values(), own.none_of.values())))
    if count > MOST_VALUES:
        raise IndexQueryError(
            f'A filter can have at most {MOST_VALUES} values, all attributes together, and this one has {count}: '
            'give the records an attribute for it at the build, or use none_of',
            limit=MOST_VALUES,
            values=count,
        )
    return own


def _own(conditions: Mapping[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
    """A checked copy, because the caller can change theirs while a model embeds the query."""
    if not isinstance(cast('object', conditions), Mapping):
        raise IndexQueryError('A condition needs a mapping of attributes to their values')
    given = dict(conditions)
    own = {
        plain(name) if isinstance(cast('object', name), str) else name: _own_values(name, values)
        for name, values in given.items()
    }
    if len(own) != len(given):  # a class of texts can hold two apart that have the same content
        raise IndexQueryError('A condition names an attribute twice')
    return own


def _own_values(name: str, values: object) -> tuple[str, ...]:
    texts = own_texts(values)
    if texts is None:
        raise IndexQueryError(f'The values of the attribute {shown(name)} must be texts in a tuple, a list or a set')
    for text in texts:
        _require_storable(text, f'A value of the attribute {shown(name)}')
    return tuple(dict.fromkeys(texts))  # each value once, because a store compares it with every record


def find_page(
    store: Store, manifest: Manifest, query: Query, ranking: Ranking, provider: EmbeddingProvider | None
) -> tuple[tuple[Hit, ...], int]:
    """The hits of the page and the number of all records that match."""
    _require_answerable(store, manifest, query)
    search = Search(store, manifest, query)
    if query.mode == 'lexical':
        ranked, total = search.by_words()
    elif provider is None:
        raise IndexCapabilityError('This index has no embedding provider, so it can only search by words')
    else:
        ranked, total = search.by_vector(provider, ranking)
    hits = _hits(store, manifest, ranked, query.offset)
    _require_as_many(store, query, len(hits), total)
    return hits, total


def _require_as_many(store: Store, query: Query, hits: int, total: int) -> None:
    """Refuse a page that lacks records which its own total counts, such as those that a user may not see."""
    expected = min(query.limit, max(0, total - query.offset))
    if hits != expected:
        raise IndexStorageError(
            f'The store gives {hits} of {expected} records of this page. Something hides or cuts them, such as the '
            'rights of its user, or rows are lost',
            location=store.location,
        )


def _require_answerable(store: Store, manifest: Manifest, query: Query) -> None:
    for name in chain(query.condition.any_of, query.condition.none_of):
        if name not in manifest.profile.attributes:
            known = list(manifest.profile.attributes)
            raise IndexQueryError(f'The build has no attribute {shown(name)}', attributes=known)
    if store.window is not None and query.offset + query.limit > store.window:
        raise IndexQueryError(f'Only the first {store.window} records can be paged', window=store.window)


def words_not_searched(query: Query) -> int:
    if query.mode == 'vector':
        return 0
    words, too_long = find_words(query.text)
    return max(0, len(words) - _MOST_WORDS) + too_long


@dataclass(frozen=True, slots=True)
class Search:
    """What one query asks the store."""

    store: Store
    manifest: Manifest
    query: Query

    def exact(self) -> Mapping[RecordId, int]:
        """As many as can be on the page or before it."""
        name = name_key(self.query.text)
        return self.store.exact(self.manifest.build_id, name, self.query.condition, self._end) if name else {}

    @property
    def _end(self) -> int:
        return min(self.query.offset + self.query.limit, sys.maxsize)  # more than a database can count to

    def _words(self) -> tuple[str, ...]:
        return split_words(self.query.text)[:_MOST_WORDS]

    def by_words(self) -> tuple[list[Ranked], int]:
        words, build_id, condition = self._words(), self.manifest.build_id, self.query.condition
        exact = self.exact()  # before the fields, because a store is asked nothing while it is read
        # Very many records can share a name. If they fill the page, no field is read for it.
        is_full = len(exact) == self._end
        page, total = self._ranked_by_words(() if is_full else words, exact)
        if is_full or (words and self.store.window is not None):  # which do not give all that there are
            total = self.store.total(build_id, words, name_key(self.query.text), condition)
        return page, total

    def _ranked_by_words(self, words: tuple[str, ...], exact: Mapping[RecordId, int]) -> tuple[list[Ranked], int]:
        if not words:
            return rank_matches((), exact, self.query.span)
        with closing(self.store.words(self.manifest.build_id, words, self.query.condition)) as fields:
            return rank_matches(fields, exact, self.query.span)

    def by_vector(self, provider: EmbeddingProvider, ranking: Ranking) -> tuple[list[Ranked], int]:
        _ = load_numpy()  # before the model computes anything for a search that cannot be answered
        build_id, condition = self.manifest.build_id, self.query.condition
        mode = 'hybrid' if self.query.mode == 'hybrid' else 'vector'
        fields = self.candidates(mode, self.vector(provider))
        page = rank_candidates(fields, self.exact(), ranking, mode, self.query.span)
        if self.store.window is None:
            return page, len(fields.records)
        return page, self.store.total(build_id, None, None, condition)

    def candidates(self, mode: Literal['vector', 'hybrid'], vector: bytes) -> Candidates:
        words = self._words() if mode == 'hybrid' else ()
        build_id = self.manifest.build_id
        try:
            return self.store.candidates(build_id, words, vector, self.query.condition)
        except IndexCompatibilityError as error:
            if error.code != 'incompatible':  # such as the format of another version
                raise
            # The width of the vector is that of the catalog, so the model is not wrong.
            raise IndexStorageError(
                f'Build {build_id} is damaged: the store states another width of its vectors',
                location=self.store.location,
            ) from error

    def vector(self, provider: EmbeddingProvider) -> bytes:
        before = embedding_of(provider, 0)
        vector = vector_bytes(provider.embed_query(self.query.text))
        # Both, because a build of an unknown revision accepts every one.
        if self.manifest.embedding is not None:
            _ = require_same_model(provider, self.manifest.build_id, self.manifest.embedding)
        _ = require_kept_model(provider, before)
        width, wanted = len(vector) // 4, self.manifest.embedding and self.manifest.embedding.dimensions
        if width != wanted:
            raise IndexCompatibilityError(
                f'The vector of the query has {width} numbers and not {wanted}, as those of the build',
                build_id=self.manifest.build_id,
                differences={'dimensions': {'build': wanted, 'provider': width}},
            )
        return vector


def _hits(store: Store, manifest: Manifest, ranked: list[Ranked], offset: int) -> tuple[Hit, ...]:
    records = _records(store, manifest, [entry.record for entry in ranked])
    if len(records) != len(ranked):
        raise IndexStorageError(f'Build {manifest.build_id} has lost a record', location=store.location)
    return tuple(
        Hit(
            record=records[entry.record],
            rank=offset + number,
            score=entry.score,
            lexical=entry.lexical,
            vector=entry.vector,
            matched_on=_kind(store, manifest, entry.kind),
        )
        for number, entry in enumerate(ranked, 1)
    )


def _kind(store: Store, manifest: Manifest, number: int) -> str:
    if not has_kind(manifest.profile, number):
        raise IndexStorageError('Stored fields have an unknown kind', location=store.location)
    return manifest.profile.kinds[number].name


def find_record(store: Store, manifest: Manifest, key: str, source: str | None) -> Record | None:
    """The record with this key, or None. ``IndexQueryError`` if the build has several sources and none is named."""
    if not isinstance(cast('object', key), str):
        raise IndexQueryError('The key of a record must be a text')
    record = RecordId(plain(key), plain(_source(manifest, source)))
    # No record has a longer key, also not in bytes, and a store would have to look for all of it.
    is_possible = len(record.key) <= LONGEST_ID and is_storable(record.key)
    return _records(store, manifest, [record]).get(record) if is_possible else None


def _source(manifest: Manifest, named: str | None) -> str:
    sources = [release.source for release in manifest.releases]
    if named is None:
        if len(sources) > 1:
            raise IndexQueryError('The build has several sources; name the one of the record', sources=sources)
        return sources[0]
    if named not in sources:
        raise IndexQueryError(f'The build does not have the source {named!r}', sources=sources)
    return named


def _records(store: Store, manifest: Manifest, wanted: list[RecordId]) -> dict[RecordId, Record]:
    releases = {release.source: release.version for release in manifest.releases}
    if not releases.keys() >= {record.source for record in wanted}:
        raise IndexStorageError('Stored records have an unknown source', location=store.location)
    return {
        record: Record(
            key=record.key, source=record.source, release=releases[record.source], payload=read_payload(store, payload)
        )
        for record, payload in store.read(manifest.build_id, wanted).items()
    }


def read_payload(store: Store, document: str) -> dict[str, object]:
    try:
        payload = read_json(document)
    except (ValueError, RecursionError):
        payload = None
    if not isinstance(payload, dict):  # outside the handler, whose error quotes the text
        raise IndexStorageError('A stored payload is damaged', location=store.location)
    return cast('dict[str, object]', payload)
