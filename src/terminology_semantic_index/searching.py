"""A page of one build: which questions the store is asked, and how its answers become hits."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING
from typing import Literal
from typing import cast

from .arrays import load_numpy
from .decoding import read_json
from .errors import IndexCapabilityError
from .errors import IndexCompatibilityError
from .errors import IndexQueryError
from .errors import IndexStorageError
from .fusion import MODES
from .fusion import Asked
from .fusion import Span
from .fusion import rank_candidates
from .fusion import rank_matches
from .fusion import rank_nearest
from .results import Hit
from .results import Record
from .store import EVERY_FIELD
from .store import Narrowing
from .store import RecordId
from .vectors import vector_bytes
from .words import is_storable
from .words import name_key
from .words import split_words

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Mapping

    from .catalog import Manifest
    from .embeddings import EmbeddingProvider
    from .fusion import Mode
    from .fusion import Ranked
    from .fusion import Ranking
    from .store import Candidates
    from .store import Filter
    from .store import Store

__all__ = ['Query', 'Search', 'find_page', 'find_record', 'read_payload']

MAX_QUERY_LENGTH = 10_000
# The owner-approved 64-word prefix bounds the work of a word search, not the vector input.
_MOST_WORDS = 64
# How many fields a store that can narrow a search is asked for, for each record that the page needs: a record has
# several, and one with a word can rank before nearer ones without. The last question is for all, so that it ends.
_FIELDS = (16, 128)


@dataclass(frozen=True, slots=True, kw_only=True)
class Query:
    """What a search asks for. ``IndexQueryError`` if no build could answer it."""

    text: str
    limit: int
    mode: Mode
    offset: int
    condition: Filter

    def __post_init__(self) -> None:
        if self.limit < 1 or self.offset < 0:
            raise IndexQueryError('A page needs a positive limit and an offset of at least 0')
        if self.mode not in MODES:
            raise IndexQueryError(f'The search mode must be one of: {", ".join(MODES)}')
        _require_text(self.text)
        for value in _values(self.condition):
            _require_storable(value)

    @property
    def span(self) -> Span:
        return Span(self.offset, self.limit)


def _require_text(text: str) -> None:
    if len(text) > MAX_QUERY_LENGTH:
        raise IndexQueryError(f'A query can have at most {MAX_QUERY_LENGTH} characters')
    _require_storable(text)


def _require_storable(text: str) -> None:
    if not is_storable(text):
        raise IndexQueryError('A query cannot contain a NUL character or a lone surrogate')


def _conditions(condition: Filter) -> Iterable[tuple[str, tuple[str, ...]]]:
    return chain(condition.any_of.items(), condition.none_of.items())


def _values(condition: Filter) -> Iterable[str]:
    for name, values in _conditions(condition):
        if isinstance(values, str):  # which is a tuple of its characters, as far as the type goes
            raise IndexQueryError(f'The values of the attribute {name!r} must be a tuple of texts')
        yield from values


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
    return _hits(store, manifest, ranked, query.offset), total


def _require_answerable(store: Store, manifest: Manifest, query: Query) -> None:
    for name, _ in _conditions(query.condition):
        if name not in manifest.profile.attributes:
            raise IndexQueryError(f'The build has no attribute {name!r}', attributes=list(manifest.profile.attributes))
    if store.window is not None and query.offset + query.limit > store.window:
        raise IndexQueryError(f'Only the first {store.window} records can be paged', window=store.window)


@dataclass(frozen=True, slots=True)
class Search:
    """What one query asks the store."""

    store: Store
    manifest: Manifest
    query: Query

    def exact(self) -> Mapping[RecordId, int]:
        name = name_key(self.query.text)
        return self.store.exact(self.manifest.build_id, name, self.query.condition) if name else {}

    def _words(self) -> tuple[str, ...]:
        return split_words(self.query.text)[:_MOST_WORDS]

    def by_words(self) -> tuple[list[Ranked], int]:
        words, build_id, condition = self._words(), self.manifest.build_id, self.query.condition
        exact = self.exact()  # before the fields, because a store is asked nothing while it is read
        if not words:
            return rank_matches((), exact, self.query.span)
        with closing(self.store.words(build_id, words, condition)) as fields:
            page, total = rank_matches(fields, exact, self.query.span)
        if self.store.window is not None:
            total = self.store.total(build_id, words, name_key(self.query.text), condition)
        return page, total

    def by_vector(self, provider: EmbeddingProvider, ranking: Ranking) -> tuple[list[Ranked], int]:
        _ = load_numpy()  # before the model computes anything for a search that cannot be answered
        build_id, condition = self.manifest.build_id, self.query.condition
        mode = 'hybrid' if self.query.mode == 'hybrid' else 'vector'
        vector = self.vector(provider)
        if isinstance(self.store, Narrowing):
            return self._narrowed(self.store, mode, vector, ranking)
        fields = self.candidates(mode, vector)
        page = rank_candidates(fields, self.exact(), ranking, mode, self.query.span)
        if self.store.window is None:
            return page, len(fields.records)
        return page, self.store.total(build_id, None, None, condition)

    def candidates(self, mode: Literal['vector', 'hybrid'], vector: bytes) -> Candidates:
        return self.store.candidates(self.manifest.build_id, self._asked(mode), vector, self.query.condition)

    def _asked(self, mode: Literal['vector', 'hybrid']) -> tuple[str, ...]:
        return self._words() if mode == 'hybrid' else ()

    def _narrowed(
        self, store: Narrowing, mode: Literal['vector', 'hybrid'], vector: bytes, ranking: Ranking
    ) -> tuple[list[Ranked], int]:
        # Before the read, because a store is asked nothing else during one.
        asked = Asked(self.exact(), ranking, mode, self.query.span)
        needed = self.query.offset + self.query.limit
        with store.narrow(self.manifest.build_id, self._asked(mode), vector, self.query.condition) as search:
            for fields in (*(min(each * needed, EVERY_FIELD) for each in _FIELDS), EVERY_FIELD):
                found = search.nearest(fields)
                page = rank_nearest(found, search.identify, asked)
                if page is not None:
                    return page, found.total
        raise IndexStorageError('The store left out fields although all were asked', location=self.store.location)

    def vector(self, provider: EmbeddingProvider) -> bytes:
        vector = vector_bytes(provider.embed_query(self.query.text))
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
    if not 0 <= number < len(manifest.profile.kinds):
        raise IndexStorageError('Stored fields have an unknown kind', location=store.location)
    return manifest.profile.kinds[number].name


def find_record(store: Store, manifest: Manifest, key: str, source: str | None) -> Record | None:
    """The record with this key, or None. ``IndexQueryError`` if the build has several sources and none is named."""
    record = RecordId(key, _source(manifest, source))
    return _records(store, manifest, [record]).get(record) if is_storable(key) else None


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
