"""A ``Store`` in memory, the first subject of ``store_contract``.

It behaves like a search engine, not like a relational database: no transaction and no lock spans more than one
document. The only condition is on the catalog, which is one document. A removal takes the build out of the list and then
deletes its rows one by one, so a read checks again after it has read that the build is still there.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
import itertools
import math
import threading
from types import SimpleNamespace
from typing import Any
from typing import NamedTuple

import numpy as np

from store_contract import Subject
from terminology_semantic_index import store as store_module
from terminology_semantic_index.catalog import Counts
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.store import BuildGoneError
from terminology_semantic_index.store import Candidates
from terminology_semantic_index.store import CatalogConflictError
from terminology_semantic_index.store import FieldRow
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import Layout
from terminology_semantic_index.store import RecordId
from terminology_semantic_index.store import RecordRow
from terminology_semantic_index.store import StoredCatalog


@dataclass(eq=False)
class Index:
    """The documents of one build."""

    layout: Layout
    rows: dict[Any, RecordRow] = field(default_factory=dict[Any, RecordRow])
    open_writes: set[int] = field(default_factory=set[int])
    finished: bool = False


class Database:
    """What the handles of one collection share."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.catalog: StoredCatalog | None = None
        self.catalog_lock = threading.Lock()  # of the one catalog document
        self.versions = itertools.count(1)
        self.writes = itertools.count()
        self.builds: dict[str, Index] = {}
        self.leases: list[str] = []
        self.write_fails = False
        self.read_hook: Callable[[], None] | None = None

    def fail_next_write(self) -> None:
        self.write_fails = True

    def lose_record(self, build_id: str, record: RecordId) -> None:
        del self.builds[build_id].rows[record]

    def during_next_read(self, action: Callable[[], None]) -> None:
        self.read_hook = action

    def interrupt(self) -> None:
        action, self.read_hook = self.read_hook, None
        if action is not None:
            action()


class Hit(NamedTuple):
    """One field of one record with its raw scores."""

    record: RecordId
    kind: int
    position: int
    lexical: float | None
    similarity: float | None


class MemoryStore:
    def __init__(
        self,
        database: Database,
        *,
        window: int | None = None,
        tells: bool = True,
        password: str = '',
    ) -> None:
        self._db = database
        self._window = window
        self._tells = tells
        self._password = password

    @property
    def location(self) -> str:
        return f'memory://{self._db.name}'

    @property
    def ranking(self) -> str:
        return f'memory-1/window={self._window}'

    @property
    def window(self) -> int | None:
        return self._window

    def catalog_version(self) -> str | None:
        stored = self.read_catalog()
        return None if stored is None else stored.version

    def read_catalog(self) -> StoredCatalog | None:
        return self._db.catalog

    def replace_catalog(self, document: str, expected: str | None) -> str:
        with self._db.catalog_lock:
            current = None if self._db.catalog is None else self._db.catalog.version
            if current != expected:
                raise CatalogConflictError('The catalog was replaced since it was read')
            return self._put_catalog(document)

    def _put_catalog(self, document: str) -> str:
        version = str(next(self._db.versions))
        self._db.catalog = StoredCatalog(version, document)
        return version

    @contextmanager
    def lease(self, build_id: str) -> Iterator[None]:
        if not self._tells:
            yield
            return
        self._db.leases.append(build_id)
        try:
            yield
        finally:
            self._db.leases.remove(build_id)

    def is_abandoned(self, build_id: str) -> bool | None:
        return build_id not in self._db.leases if self._tells else None

    def create(self, build_id: str, layout: Layout) -> None:
        index = Index(layout)
        if self._db.builds.setdefault(build_id, index) is not index:  # one step, so only one of several succeeds
            raise IndexStateError(f'Build {build_id} exists already')

    def _index(self, build_id: str) -> Index:
        index = self._db.builds.get(build_id)
        if index is None:
            raise BuildGoneError(f'No build {build_id}')
        return index

    def write(self, build_id: str, rows: Sequence[RecordRow]) -> None:
        index = self._index(build_id)
        if index.finished:
            raise IndexStateError(f'Build {build_id} is finished')
        token = next(self._db.writes)
        index.open_writes.add(token)  # before the rows: a writer that dies leaves it behind
        fails, self._db.write_fails = self._db.write_fails, False
        for number, row in enumerate(rows):
            if fails and number == len(rows) // 2:
                raise IndexStorageError('The bulk write failed half way')
            self._put(index, row)
        index.open_writes.discard(token)

    def _put(self, index: Index, row: RecordRow) -> None:
        index.rows[row.id] = row

    def finish(self, build_id: str) -> None:
        index = self._index(build_id)
        if index.open_writes:
            raise IndexStateError('A write of this build failed')
        index.finished = True

    def remove(self, build_id: str) -> None:
        index = self._db.builds.pop(build_id, None)
        if index is not None:
            for key in list(index.rows):
                del index.rows[key]

    def _visible(self, index: Index) -> dict[Any, RecordRow]:
        return index.rows

    def _rows(self, build_id: str) -> list[RecordRow]:
        """Every visible row in the order of ``RecordId``, or ``BuildGoneError`` if the build went away meanwhile."""
        index = self._index(build_id)
        source = self._visible(index)
        rows: list[RecordRow] = []
        for key in sorted(source):
            row = source.get(key)
            self._db.interrupt()
            if row is not None:
                rows.append(row)
        self._require_still(build_id, index)
        return rows

    def _require_still(self, build_id: str, index: Index) -> None:
        if self._db.builds.get(build_id) is not index:
            raise BuildGoneError(f'Build {build_id} was removed')

    def _passes(self, row: RecordRow, condition: Filter) -> bool:
        def has(name: str, values: tuple[str, ...]) -> bool:
            return bool(set(row.attributes.get(name, ())) & set(values))

        return all(has(*wanted) for wanted in condition.any_of.items()) and not any(
            has(*unwanted) for unwanted in condition.none_of.items()
        )

    def _passing(self, build_id: str, condition: Filter) -> list[RecordRow]:
        return [row for row in self._rows(build_id) if self._passes(row, condition)]

    def counts(self, build_id: str) -> Counts:
        rows = self._rows(build_id)
        fields = [one for row in rows for one in row.fields]
        return Counts(records=len(rows), fields=len(fields), vectors=sum(one.vector is not None for one in fields))

    def read(self, build_id: str, records: Iterable[RecordId]) -> Mapping[RecordId, str]:
        payloads = {row.id: row.payload for row in self._rows(build_id)}
        return {record: payloads[record] for record in records if record in payloads}

    def scan(self, build_id: str) -> Generator[RecordRow]:
        rows = self._rows(build_id)
        return (replace(row, fields=tuple(replace(one, words=None, vector=None) for one in row.fields)) for row in rows)

    def embedded(self, build_id: str) -> Generator[tuple[RecordId, int, str, bytes]]:
        rows = self._rows(build_id)
        return (
            (row.id, one.kind, one.text, one.vector) for row in rows for one in row.fields if one.vector is not None
        )

    def exact(self, build_id: str, name: str, condition: Filter, limit: int) -> Mapping[RecordId, int]:
        found: dict[RecordId, int] = {}
        for row in self._passing(build_id, condition):
            kinds = [one.kind for one in row.fields if self._is_named(one, name)]
            if kinds:
                found[row.id] = min(kinds)
        return dict(sorted(found.items())[:limit])

    def _is_named(self, one: FieldRow, name: str) -> bool:
        return one.name == name

    def _tokens(self, text: str) -> list[str]:
        """How this database splits what it indexes and what it searches for."""
        return text.split()

    def _query(self, words: Sequence[str]) -> set[str]:
        return {token for word in words for token in self._tokens(word)}

    def _occurrences(self, query: set[str], text: str) -> Counter[str]:
        return Counter(token for token in self._tokens(text) if token in query)

    def _weight(self, fields: int, holders: int, occurrences: int) -> float:
        return math.log(1 + fields / holders) * occurrences / (occurrences + 1)

    def _indexed(self, one: FieldRow) -> str | None:
        """What the word index holds of a field, or None if it does not hold the field."""
        return None if one.words is None else ' '.join(one.words)

    def _lexical(self, rows: list[RecordRow], words: Sequence[str]) -> dict[tuple[RecordId, int], float]:
        """The score of every field that holds a word, by record and position."""
        query = self._query(words)
        asked = Counter(token for word in words for token in self._tokens(word))
        texts = {
            (row.id, at): text
            for row in rows
            for at, one in enumerate(row.fields)
            if (text := self._indexed(one)) is not None
        }
        matched = {key: found for key, text in texts.items() if (found := self._occurrences(query, text))}
        holders = Counter(token for found in matched.values() for token in found)
        return {
            key: sum(
                max(asked[token], 1) * self._weight(len(texts), holders[token], count) for token, count in found.items()
            )
            for key, found in matched.items()
        }

    def _order(self, record: RecordId) -> tuple[str, ...]:
        """How records with equal scores are ordered."""
        return record

    def _best(self, hits: list[tuple[RecordId, float]]) -> set[RecordId]:
        """As many records as the window with the best score of a field, ties by record; all without a window."""
        best: dict[RecordId, float] = {}
        for record, score in hits:
            best[record] = max(score, best.get(record, score))
        return set(sorted(best, key=lambda record: (-best[record], self._order(record)))[: self._window])

    def words(self, build_id: str, words: Sequence[str], condition: Filter) -> Generator[tuple[RecordId, int, float]]:
        scores = self._lexical(self._rows(build_id), words)
        matched = [
            (row.id, one.kind, scores[row.id, at])
            for row in self._passing(build_id, condition)
            for at, one in enumerate(row.fields)
            if (row.id, at) in scores
        ]
        records = self._best([(record, score) for record, _, score in matched])
        return (found for found in matched if found[0] in records)

    def _similarity(self, query: bytes, vector: bytes, similarity: str) -> float:
        a, b = (np.frombuffer(one, dtype='<f4').astype(np.float64) for one in (query, vector))
        product = float(a @ b)
        if similarity == 'dot':
            return product
        length = float(np.linalg.norm(a) * np.linalg.norm(b))
        return product / length if length else 0.0

    def _hits(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> list[Hit]:
        similarity = self._index(build_id).layout.similarity
        scores = self._lexical(self._rows(build_id), words)
        return [
            Hit(
                row.id,
                one.kind,
                at,
                scores.get((row.id, at)),
                None if one.vector is None else self._similarity(vector, one.vector, similarity),
            )
            for row in self._passing(build_id, condition)
            for at, one in enumerate(row.fields)
        ]

    def _chosen(self, hits: list[Hit]) -> list[Hit]:
        """Every field of the records in play."""
        if self._window is None:
            return hits
        by_words = self._best([(hit.record, hit.lexical) for hit in hits if hit.lexical is not None])
        by_vector = self._best([(hit.record, hit.similarity) for hit in hits if hit.similarity is not None])
        return [hit for hit in hits if hit.record in by_words | by_vector]

    def candidates(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Candidates:
        chosen = sorted(
            self._chosen(self._hits(build_id, words, vector, condition)), key=lambda h: (h.record, h.position)
        )
        records = sorted({hit.record for hit in chosen})
        positions = {record: number for number, record in enumerate(records)}
        return Candidates(
            records=records,
            record=np.array([positions[hit.record] for hit in chosen], dtype=np.int32),
            kind=np.array([hit.kind for hit in chosen], dtype=np.int8),
            lexical=np.array([np.nan if hit.lexical is None else hit.lexical for hit in chosen], dtype=np.float64),
            similarity=np.array(
                [np.nan if hit.similarity is None else hit.similarity for hit in chosen], dtype=np.float32
            ),
        )

    def total(self, build_id: str, words: Sequence[str] | None, name: str | None, condition: Filter) -> int:
        rows = self._passing(build_id, condition)
        if words is None and name is None:
            return len(rows)
        matched = {record for record, _ in self._lexical(self._rows(build_id), words or ())}
        return sum(row.id in matched or self._has_name(row, name) for row in rows)

    def _has_name(self, row: RecordRow, name: str | None) -> bool:
        return name is not None and any(self._is_named(one, name) for one in row.fields)


class NarrowingStore(MemoryStore):
    """A memory store that also has the ability ``Narrowing``: it sends every field with a word and the nearest others.

    Its numbers run against the order of ``RecordId``, so that nobody can take one for the other.
    """

    @contextmanager
    def narrow(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Iterator[Any]:
        yield SimpleNamespace(
            nearest=lambda fields: self.nearest_of(build_id, words, vector, condition, fields),
            identify=lambda numbers: self.identify_in(build_id, numbers),
        )

    def nearest_of(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter, fields: int) -> Any:
        numbers = {record: number for number, record in self._numbers(build_id).items()}
        hits = self._hits(build_id, words, vector, condition)
        hits.sort(key=lambda hit: (numbers[hit.record], hit.position))
        similar = np.array([np.nan if hit.similarity is None else hit.similarity for hit in hits], dtype=np.float32)
        worded = np.array([hit.lexical is not None for hit in hits], dtype=bool)
        others = np.sort(similar[~worded & ~np.isnan(similar)])[::-1]
        threshold = -math.inf if fields >= len(hits) or len(others) <= fields else float(others[fields - 1])
        kept = np.flatnonzero(worded | (similar >= threshold) | (threshold == -math.inf)).tolist()
        sent = [hits[at] for at in kept]
        there = similar[~np.isnan(similar)]
        return _nearest(
            record=np.array([numbers[hit.record] for hit in sent], dtype=np.int32),
            kind=np.array([hit.kind for hit in sent], dtype=np.int8),
            lexical=np.array([np.nan if hit.lexical is None else hit.lexical for hit in sent], dtype=np.float64),
            similarity=similar[kept],
            threshold=threshold if len(sent) < len(hits) else -math.inf,
            lowest=float(there.min()) if len(there) else math.nan,
            highest=float(there.max()) if len(there) else math.nan,
            total=len({hit.record for hit in hits}),
        )

    def identify_in(self, build_id: str, numbers: Sequence[int]) -> list[RecordId]:
        held = self._numbers(build_id)
        if not held.keys() >= set(numbers):
            raise IndexStorageError(f'Build {build_id} has no record with one of these numbers')
        return [held[number] for number in numbers]

    def _numbers(self, build_id: str) -> dict[int, RecordId]:
        rows = self._rows(build_id)
        return {7 + 3 * at: row.id for at, row in enumerate(reversed(rows))}


def _nearest(**values: Any) -> Any:
    """The ``Nearest`` of the package, so that a wrong field is noticed, and a plain object while it has none."""
    return getattr(store_module, 'Nearest', SimpleNamespace)(**values)


def memory_subject(store: type[MemoryStore] = MemoryStore, *, window: int | None = None, tells: bool = True) -> Subject:
    """Two new collections of one kind of memory store."""
    first, second = Database('first'), Database('second')
    credential = 'p@ss w:rd/%?#&=+\u00e9'  # characters that an address needs encoded

    def opened(database: Database) -> MemoryStore:
        return store(database, window=window, tells=tells, password=credential)

    return Subject(
        open=lambda: opened(first),
        other=lambda: opened(second),
        tells_abandoned=tells,
        secrets=(credential,),
        fail_next_write=first.fail_next_write,
        lose_record=first.lose_record,
        during_next_read=first.during_next_read,
    )
