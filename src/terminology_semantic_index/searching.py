"""A page of one build: which questions the store is asked, and how its answers become hits."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import closing
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from itertools import chain
from operator import index
import sys
from typing import TYPE_CHECKING
from typing import Literal
from typing import Protocol
from typing import SupportsIndex
from typing import cast
from typing import runtime_checkable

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
from .fusion import Asked
from .fusion import Span
from .fusion import rank_candidates
from .fusion import rank_matches
from .fusion import rank_nearest
from .fusion import rank_page
from .fusion import rest_of
from .matched_text import matched_texts
from .matched_text import trace_text
from .plurals import append_singulars
from .profile import has_kind
from .results import WORD_MATCHES
from .results import Hit
from .results import Record
from .store import EVERY_FIELD
from .store import LONGEST_ID
from .store import AllWordSearch
from .store import Filter
from .store import Narrowing
from .store import PhraseSearch
from .store import RecordId
from .store import WordPages
from .vectors import vector_bytes
from .words import find_words
from .words import is_blank
from .words import is_storable
from .words import name_key
from .words import own_texts
from .words import plain
from .words import split_words

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Generator

    from .catalog import Manifest
    from .embeddings import EmbeddingProvider
    from .fusion import Mode
    from .fusion import PageScales
    from .fusion import Ranked
    from .fusion import Ranking
    from .matched_text import TextTrace
    from .results import WordMatch
    from .store import Candidates
    from .store import Narrowed
    from .store import Store
    from .store import WordPage

__all__ = [
    'MAX_QUERY_WORDS',
    'Query',
    'Search',
    'find_page',
    'find_record',
    'read_payload',
    'require_filter',
    'words_not_searched',
]

MAX_QUERY_LENGTH = 10_000
# SQLite and OpenSearch refuse a condition of about 1,000 parts.
MOST_ATTRIBUTES = 500
# Of all attributes together. Several times as many can end a small OpenSearch for lack of memory, minutes later.
MOST_VALUES = 65_536
# The owner-approved 64-word prefix bounds the work of a word search, not the vector input.
MAX_QUERY_WORDS = 64
# How many fields a store that can narrow a search is asked for, for each record that the page needs: a record has
# several, and one with a word can rank before nearer ones without. The last question is for all, so that it ends.
_FIELDS = (16, 128)

type WordRows = Generator[tuple[RecordId, int, float]]


@dataclass(frozen=True, slots=True, kw_only=True)
class Query:
    """What a search asks for. ``IndexQueryError`` if no build could answer it."""

    text: str
    limit: int
    mode: Mode
    offset: int
    condition: Filter
    word_match: WordMatch = 'any'
    names_only: bool = False
    include_matched_text: bool = False

    def __post_init__(self) -> None:
        limit, offset = _own_page(self.limit, self.offset)
        # A number of NumPy would go on into requests and ranks. JSON has no such type, and a small one overflows.
        object.__setattr__(self, 'limit', limit)
        object.__setattr__(self, 'offset', offset)
        if not isinstance(cast('object', self.mode), str) or self.mode not in MODES:
            raise IndexQueryError(f'The search mode must be one of: {", ".join(MODES)}')
        object.__setattr__(self, 'text', _own_text(self.text, self.mode))
        object.__setattr__(self, 'condition', _own_condition(self.condition))
        _require_word_match(self)
        _require_names_only(self)
        if not isinstance(cast('object', self.include_matched_text), bool):
            raise IndexQueryError('include_matched_text must be a boolean')

    @property
    def span(self) -> Span:
        return Span(self.offset, self.limit)


def _whole(number: SupportsIndex) -> int:
    """The number, also one of NumPy, or -1 for what is no whole one. So is ``True``, although Python counts with it."""
    try:
        return -1 if isinstance(number, bool) else index(number)
    except TypeError:
        return -1


def _own_page(limit: SupportsIndex, offset: SupportsIndex) -> tuple[int, int]:
    limit, offset = _whole(limit), _whole(offset)
    if limit < 1 or offset < 0:
        raise IndexQueryError('A page needs a positive whole number as limit and one of at least 0 as offset')
    return limit, offset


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
) -> tuple[tuple[Hit, ...], int, tuple[str, ...] | None]:
    """The hits, the total, and the words searched if the lexical plural rule was used."""
    _require_answerable(store, manifest, query)
    trace = trace_text(store, query.include_matched_text)
    search = Search(store, manifest, query, ranking, trace)
    searched = None
    if query.mode == 'lexical':
        words = search.lexical_words()
        ranked, total = search.by_words(words)
        if ranking.plurals != 'off' and query.word_match != 'exact':
            searched = words
    elif provider is None:
        raise IndexCapabilityError('This index has no embedding provider, so it can only search by words')
    else:
        ranked, total = search.by_vector(provider)
    matched = _matched(trace, manifest.build_id, query, ranked)
    hits = _hits(store, manifest, ranked, query.offset, matched=matched)
    _require_as_many(store, query, len(hits), total)
    return hits, total, searched


def _matched(
    trace: TextTrace | None, build_id: str, query: Query, ranked: list[Ranked]
) -> Mapping[RecordId, str] | None:
    """The matched texts of the hits, if the caller asks for them."""
    return matched_texts(trace, build_id, query.mode, name_key(query.text), ranked) if trace else None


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
    require_filter(manifest, query.condition)
    if store.window is not None and query.offset + query.limit > store.window:
        raise IndexQueryError(f'Only the first {store.window} records can be paged', window=store.window)


def require_filter(manifest: Manifest, condition: Filter) -> None:
    for name in chain(condition.any_of, condition.none_of):
        if name not in manifest.profile.attributes:
            known = list(manifest.profile.attributes)
            raise IndexQueryError(f'The build has no attribute {shown(name)}', attributes=known)


def words_not_searched(query: Query) -> int:
    if query.mode == 'vector' or query.word_match == 'exact':
        return 0
    words, too_long = find_words(query.text)
    return max(0, len(words) - MAX_QUERY_WORDS) + too_long


def _require_word_match(query: Query) -> None:
    owned = _own_word_match(query.word_match)
    object.__setattr__(query, 'word_match', owned)
    if owned != 'any' and query.mode != 'lexical':
        raise IndexQueryError(f'word_match={owned} needs lexical mode')
    if owned in ('all', 'phrase') and words_not_searched(query):
        raise IndexQueryError(f'word_match={owned} cannot leave out typed words')


def _own_word_match(word_match: object) -> str:
    if not isinstance(word_match, str) or (owned := plain(word_match)) not in WORD_MATCHES:
        raise IndexQueryError(f'word_match must be one of: {", ".join(WORD_MATCHES)}')
    return owned


def _require_names_only(query: Query) -> None:
    if not isinstance(cast('object', query.names_only), bool):
        raise IndexQueryError('names_only must be a boolean')
    if query.names_only and query.mode != 'lexical':
        raise IndexQueryError('names_only needs lexical mode')


@runtime_checkable
class _RetryingNarrowing(Protocol):
    """The PostgreSQL narrow path can replay the engine's read of the build."""

    def _run_narrowed[Answer](  # noqa: PLR0913 - the narrow arguments and the replayable page
        self,
        build_id: str,
        words: tuple[str, ...],
        vector: bytes,
        condition: Filter,
        *,
        hybrid: bool,
        prepare: Callable[[], Callable[[Narrowed], Answer]],
    ) -> Answer | None: ...


@dataclass(frozen=True, slots=True)
class Search:
    """What one query asks the store."""

    store: Store
    manifest: Manifest
    query: Query
    ranking: Ranking
    text_trace: TextTrace | None = None

    def exact(self) -> Mapping[RecordId, int]:
        """As many as can be on the page or before it, or all if their order or the total needs them."""
        name = name_key(self.query.text)
        limit = sys.maxsize if self.ranking.preferred_name_first or self._counts_rows else self._end
        found: Mapping[RecordId, int] = (
            self.store.exact(self.manifest.build_id, name, self.query.condition, limit) if name else {}
        )
        if self.text_trace is not None:
            self.text_trace.exact = frozenset(found)
        return found

    @property
    def _end(self) -> int:
        return min(self.query.offset + self.query.limit, sys.maxsize)  # more than a database can count to

    @property
    def _counts_rows(self) -> bool:
        """No store counts these records, so all rows are read for the total."""
        return self.query.word_match == 'phrase' or (self.query.names_only and self.query.word_match != 'exact')

    def _words(self) -> tuple[str, ...]:
        return split_words(self.query.text)[:MAX_QUERY_WORDS]

    def lexical_words(self) -> tuple[str, ...]:
        if self.query.word_match == 'exact':
            return ()
        words = self._words()
        plurals = self.ranking.plurals == 'english_v1' and self.query.word_match != 'phrase'
        return append_singulars(words, MAX_QUERY_WORDS) if plurals else words

    def _traced(self, words: tuple[str, ...]) -> PageScales | None:
        """Keep the words for the matched text of the hits, if the caller asks for it."""
        if self.text_trace is None:
            return None
        self.text_trace.words = words
        return self.text_trace.scales

    def by_words(self, words: tuple[str, ...]) -> tuple[list[Ranked], int]:
        rows, counted = self._word_reads(words)
        exact = self.exact()  # before the fields, because a store is asked nothing while it is read
        total_before_window = self._total_before_page(words, counted)
        scales = self._traced(words)
        is_full = self._names_fill_page(exact)
        page, total = self._ranked(words, rows, exact, scales, is_full=is_full)
        if total_before_window is not None:
            total = total_before_window
        elif is_full or self._has_window(words):  # which do not give all that there are
            total = counted(name_key(self.query.text))
        return page, total

    def _names_fill_page(self, exact: Mapping[RecordId, int]) -> bool:
        # Very many records can share a name. If they fill the page, no field is read for it.
        return len(exact) >= self._end and not self._counts_rows

    def _has_window(self, words: tuple[str, ...]) -> bool:
        """Read only where it is needed, because a store may ask its server."""
        return bool(words) and self.store.window is not None

    def _total_before_page(self, words: tuple[str, ...], counted: Callable[[str], int]) -> int | None:
        """The total of an all-word search in a store with a window is asked before the page."""
        if self.query.word_match != 'all' or not self._has_window(words):
            return None
        return counted(name_key(self.query.text))

    def _ranked(
        self,
        words: tuple[str, ...],
        rows: Callable[[], WordRows],
        exact: Mapping[RecordId, int],
        scales: PageScales | None,
        *,
        is_full: bool,
    ) -> tuple[list[Ranked], int]:
        """From the exact matches alone if they fill the page or there are no words.

        Otherwise by the store if it can, and if not from every text that qualifies.
        """
        first, span = self.ranking.preferred_name_first, self.query.span
        if is_full or not words:
            return rank_matches((), exact, span, scales=scales, preferred_name_first=first)
        by_store = self._word_page(words, exact)
        if by_store is not None:
            return rank_page(by_store, exact, span, scales=scales, preferred_name_first=first)
        with closing(rows()) as fields:
            return rank_matches(fields, exact, span, scales=scales, preferred_name_first=first)

    def _word_page(self, words: tuple[str, ...], exact: Mapping[RecordId, int]) -> WordPage | None:
        """The page without the exact matches, if the store ranks texts itself and can do so for this query."""
        store, query = self.store, self.query
        if not isinstance(store, WordPages) or query.word_match not in {'any', 'all'}:
            return None
        offset, limit = rest_of(exact, query.span)
        return store.words_page(
            self.manifest.build_id,
            words,
            query.condition,
            groups=self._groups(words) if query.word_match == 'all' else None,
            kinds=self._names() if query.names_only else None,
            without=exact.keys(),
            offset=offset,
            limit=limit,
        )

    def _names(self) -> set[int]:
        return {number for number, kind in enumerate(self.manifest.profile.kinds) if kind.exact}

    def _word_reads(self, words: tuple[str, ...]) -> tuple[Callable[[], WordRows], Callable[[str], int]]:
        store, build_id, condition = self.store, self.manifest.build_id, self.query.condition
        if self._counts_rows and store.window is not None:
            raise IndexCapabilityError(f'This store shows only {store.window} records, so it cannot count these')
        if self.query.word_match == 'all':
            return self._all_word_reads(words)
        if self.query.word_match == 'phrase':
            rows = self._phrase_reads(words)
        else:
            rows = self._of_names(partial(store.words, build_id, words, condition))
        return rows, lambda name: store.total(build_id, words, name, condition)

    def _phrase_reads(self, words: tuple[str, ...]) -> Callable[[], WordRows]:
        store = self.store
        if not isinstance(store, PhraseSearch):
            raise IndexCapabilityError('This store cannot search for a phrase')
        if self.text_trace is not None:
            self.text_trace.phrase = words
        return partial(store.words_phrase, self.manifest.build_id, words, self.query.condition, self.query.names_only)

    def _of_names(self, rows: Callable[[], WordRows]) -> Callable[[], WordRows]:
        if not self.query.names_only:
            return rows
        names = self._names()

        def of_names() -> WordRows:
            with closing(rows()) as fields:
                yield from (row for row in fields if row[1] in names)

        return of_names

    def _all_word_reads(self, words: tuple[str, ...]) -> tuple[Callable[[], WordRows], Callable[[str], int]]:
        store, build_id, condition = self.store, self.manifest.build_id, self.query.condition
        if not isinstance(store, AllWordSearch):
            raise IndexCapabilityError('This store cannot require all words in one text')
        groups = self._groups(words)
        if self.text_trace is not None:
            self.text_trace.groups = groups
        rows = self._of_names(partial(store.words_all, build_id, words, groups, condition))
        return rows, lambda name: store.total_all(build_id, groups, name, condition)

    def _groups(self, searched: tuple[str, ...]) -> tuple[tuple[str, ...], ...]:
        typed = self._words()
        if self.ranking.plurals == 'off':
            return tuple((word,) for word in typed)
        available = set(searched)
        return tuple(_searched_forms(word, available) for word in typed)

    def by_vector(self, provider: EmbeddingProvider) -> tuple[list[Ranked], int]:
        _ = load_numpy()  # before the model computes anything for a search that cannot be answered
        build_id, condition = self.manifest.build_id, self.query.condition
        mode = 'hybrid' if self.query.mode == 'hybrid' else 'vector'
        vector = self.vector(provider)
        scales = self._trace_vector(mode, vector)
        narrowed = self._by_narrowing(mode, vector, scales)
        if narrowed is not None:
            return narrowed
        fields = self.candidates(mode, vector)
        page = rank_candidates(
            fields,
            self.exact(),
            self.ranking,
            mode,
            self.query.span,
            scales=scales,
        )
        if self.store.window is None:
            return page, len(fields.records)
        return page, self.store.total(build_id, None, None, condition)

    def _by_narrowing(
        self, mode: Literal['vector', 'hybrid'], vector: bytes, scales: PageScales | None
    ) -> tuple[list[Ranked], int] | None:
        """The page by a store that can narrow the search, or None if it cannot do so."""
        store, build_id, condition = self.store, self.manifest.build_id, self.query.condition
        if isinstance(store, _RetryingNarrowing):
            with self._of_the_build():
                return store._run_narrowed(  # pyright: ignore[reportPrivateUsage] - private store integration
                    build_id,
                    self._asked(mode),
                    vector,
                    condition,
                    hybrid=mode == 'hybrid',
                    prepare=lambda: self._narrowed_page(mode, scales),
                )
        elif isinstance(store, Narrowing):
            page_from = self._narrowed_page(mode, scales)
            with self._of_the_build(), store.narrow(build_id, self._asked(mode), vector, condition) as read:
                return page_from(read)
        return None

    def candidates(self, mode: Literal['vector', 'hybrid'], vector: bytes) -> Candidates:
        with self._of_the_build():
            return self.store.candidates(self.manifest.build_id, self._asked(mode), vector, self.query.condition)

    def _asked(self, mode: Literal['vector', 'hybrid']) -> tuple[str, ...]:
        return self._words() if mode == 'hybrid' else ()

    def _trace_vector(self, mode: Literal['vector', 'hybrid'], vector: bytes) -> PageScales | None:
        trace = self.text_trace
        if trace is None:
            return None
        trace.vector = vector
        trace.words = self._asked(mode)
        return trace.scales

    @contextmanager
    def _of_the_build(self) -> Generator[None]:
        """The width of the vector is that of the catalog. If the store finds another one, the model is not wrong."""
        try:
            yield
        except IndexCompatibilityError as error:
            if error.code != 'incompatible':  # such as the format of another version
                raise
            raise IndexStorageError(
                f'Build {self.manifest.build_id} is damaged: the store states another width of its vectors',
                location=self.store.location,
            ) from error

    def _narrowed_page(
        self, mode: Literal['vector', 'hybrid'], scales: PageScales | None
    ) -> Callable[[Narrowed], tuple[list[Ranked], int]]:
        # Before the read, because a store is asked nothing else during one.
        asked = Asked(self.exact(), self.ranking, mode, self.query.span)
        needed = self.query.offset + self.query.limit

        def page_from(search: Narrowed) -> tuple[list[Ranked], int]:
            for fields in (*(min(each * needed, EVERY_FIELD) for each in _FIELDS), EVERY_FIELD):
                found = search.nearest(fields)
                page = rank_nearest(found, search.identify, asked, scales=scales)
                if page is not None:
                    return page, found.total
            raise IndexStorageError('The store left out fields although all were asked', location=self.store.location)

        return page_from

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


def _searched_forms(word: str, available: set[str]) -> tuple[str, ...]:
    """The typed word and its singulars, as far as they are searched."""
    return tuple(form for form in append_singulars((word,), MAX_QUERY_WORDS) if form in available)


def _hits(
    store: Store,
    manifest: Manifest,
    ranked: list[Ranked],
    offset: int,
    *,
    matched: Mapping[RecordId, str] | None = None,
) -> tuple[Hit, ...]:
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
            matched_text=matched[entry.record] if matched is not None else None,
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
