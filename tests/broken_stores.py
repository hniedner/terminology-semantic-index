"""Memory stores that each break one promise, by the check of ``store_contract`` that has to catch it."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from contextlib import contextmanager
from contextlib import suppress
from dataclasses import dataclass
from dataclasses import replace
from fnmatch import fnmatchcase
import itertools
import json
import re
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import override
import unicodedata
from urllib.parse import quote

import numpy as np
import pytest

from memory_store import Database
from memory_store import Hit
from memory_store import Index
from memory_store import MemoryStore
from memory_store import NarrowingStore
from memory_store import memory_subject
from store_contract import SMALL
from store_contract import THREADS
from store_contract import Subject
from terminology_semantic_index.errors import IndexStorageError
from terminology_semantic_index.store import BuildGoneError
from terminology_semantic_index.store import Candidates
from terminology_semantic_index.store import CatalogConflictError
from terminology_semantic_index.store import FieldRow
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import RecordId
from terminology_semantic_index.store import RecordRow
from terminology_semantic_index.store import StoredCatalog

if TYPE_CHECKING:
    from terminology_semantic_index.catalog import Counts
    from terminology_semantic_index.store import Layout


def composed(text: str) -> str:
    return unicodedata.normalize('NFC', text)


@dataclass(frozen=True)
class Broken:
    """A broken subject, the check that catches it and what that check raises."""

    check: str
    subject: Callable[[], Subject]
    raises: type[BaseException] = AssertionError


BROKEN: dict[str, Broken] = {}


def add(name: str, broken: Broken) -> None:
    assert name not in BROKEN, name
    BROKEN[name] = broken


def breaks[S: type[MemoryStore]](
    check: str, *, window: int | None = None, tells: bool = True, raises: type[BaseException] = AssertionError
) -> Callable[[S], S]:
    def register(store: S) -> S:
        add(store.__name__, Broken(check, lambda: memory_subject(store, window=window, tells=tells), raises))
        return store

    return register


# Catalog.


@breaks('a_missing_collection_has_no_version_and_no_catalog')
class EmptyCatalog(MemoryStore):
    @override
    def read_catalog(self) -> StoredCatalog | None:
        return super().read_catalog() or StoredCatalog('0', '')


@breaks('the_first_replacement_creates_the_catalog')
class WrongVersionReturned(MemoryStore):
    @override
    def _put_catalog(self, document: str) -> str:
        return 'x' + super()._put_catalog(document)


@breaks('a_second_creation_is_refused', raises=pytest.fail.Exception)
class CreatesAgain(MemoryStore):
    @override
    def replace_catalog(self, document: str, expected: str | None) -> str:
        if expected is None:
            return self._put_catalog(document)
        return super().replace_catalog(document, expected)


@breaks('a_version_for_a_missing_collection_is_refused', raises=pytest.fail.Exception)
class CreatesWithAnyVersion(MemoryStore):
    @override
    def replace_catalog(self, document: str, expected: str | None) -> str:
        if self.read_catalog() is None:
            return self._put_catalog(document)
        return super().replace_catalog(document, expected)


@breaks('a_stale_version_is_refused_and_changes_nothing')
class WritesThenRefuses(MemoryStore):
    @override
    def replace_catalog(self, document: str, expected: str | None) -> str:
        try:
            return super().replace_catalog(document, expected)
        except CatalogConflictError:
            _ = self._put_catalog(document)
            raise


@breaks('every_replacement_changes_the_version')
class VersionOfTheText(MemoryStore):
    @override
    def _put_catalog(self, document: str) -> str:
        version = str(hash(document))
        self._db.catalog = StoredCatalog(version, document)
        return version


@breaks('every_handle_reads_the_new_catalog_at_once')
class CachesTheCatalog(MemoryStore):
    _cached: StoredCatalog | None = None

    @override
    def read_catalog(self) -> StoredCatalog | None:
        self._cached = self._cached or super().read_catalog()
        return self._cached


@breaks('the_catalog_text_comes_back_unchanged')
class ComposesTheCatalog(MemoryStore):
    @override
    def _put_catalog(self, document: str) -> str:
        return super()._put_catalog(composed(document))


def one_collection() -> Subject:
    subject = memory_subject()
    return replace(subject, other=subject.open)


add('one_collection', Broken('two_collections_do_not_share_a_catalog', one_collection))


def shared_builds() -> Subject:
    builds: dict[str, Index] = {}

    class SharedBuilds(MemoryStore):
        def __init__(self, database: Database, **options: Any) -> None:
            database.builds = builds
            super().__init__(database, **options)

    return memory_subject(SharedBuilds)


add('shared_builds', Broken('two_collections_do_not_share_builds', shared_builds, pytest.fail.Exception))


def checks_then_writes() -> Subject:
    """Every thread has compared the version before the first one writes."""
    barrier = threading.Barrier(THREADS)

    class ChecksThenWrites(MemoryStore):
        @override
        def replace_catalog(self, document: str, expected: str | None) -> str:
            if self.catalog_version() != expected:
                raise CatalogConflictError('stale')
            if threading.current_thread() is not threading.main_thread():
                _ = barrier.wait(timeout=30)
            return self._put_catalog(document)

    return memory_subject(ChecksThenWrites)


add('checks_then_writes', Broken('of_concurrent_replacements_of_one_version_exactly_one_wins', checks_then_writes))


# The life of a build.


@breaks('every_handle_reads_a_finished_build')
class VisibleToTheBuilderOnly(MemoryStore):
    _mine: tuple[Index, ...] = ()

    @override
    def finish(self, build_id: str) -> None:
        super().finish(build_id)
        self._mine += (self._index(build_id),)

    @override
    def _visible(self, index: Index) -> dict[Any, RecordRow]:
        return index.rows if index in self._mine else {}


@breaks('several_writes_make_one_build')
class KeepsTheLastWrite(MemoryStore):
    @override
    def write(self, build_id: str, rows: Sequence[RecordRow]) -> None:
        self._index(build_id).rows.clear()
        super().write(build_id, rows)


@breaks('counts_counts_records_fields_and_vectors')
class CountsAVectorForEachField(MemoryStore):
    @override
    def counts(self, build_id: str) -> Counts:
        counted = super().counts(build_id)
        return replace(counted, vectors=counted.fields)


@breaks('counts_counts_a_vector_of_zeros')
class LeavesOutZeroVectors(MemoryStore):
    @override
    def counts(self, build_id: str) -> Counts:
        vectors = [one.vector for row in self._rows(build_id) for one in row.fields]
        return replace(super().counts(build_id), vectors=sum(any(vector or b'') for vector in vectors))


def counts_as_written() -> Subject:
    tallies: dict[str, Counts] = {}

    class CountsAsWritten(MemoryStore):
        @override
        def finish(self, build_id: str) -> None:
            super().finish(build_id)
            tallies[build_id] = super().counts(build_id)

        @override
        def counts(self, build_id: str) -> Counts:
            return tallies[build_id]

    return memory_subject(CountsAsWritten)


add('counts_as_written', Broken('counts_notices_a_lost_record', counts_as_written))


@breaks('a_failed_write_never_leads_to_a_finished_build', raises=pytest.fail.Exception)
class FinishesAfterAFailedWrite(MemoryStore):
    @override
    def finish(self, build_id: str) -> None:
        self._index(build_id).open_writes.clear()
        super().finish(build_id)


@breaks('write_and_finish_of_a_build_that_is_not_there_raise', raises=pytest.fail.Exception)
class IgnoresWritesToAGoneBuild(MemoryStore):
    @override
    def write(self, build_id: str, rows: Sequence[RecordRow]) -> None:
        if build_id in self._db.builds:
            super().write(build_id, rows)

    @override
    def finish(self, build_id: str) -> None:
        if build_id in self._db.builds:
            super().finish(build_id)


def keeps_refused_rows() -> Subject:
    orphans: dict[str, Sequence[RecordRow]] = {}

    class KeepsRefusedRows(MemoryStore):
        @override
        def write(self, build_id: str, rows: Sequence[RecordRow]) -> None:
            if build_id not in self._db.builds:
                orphans[build_id] = rows
            super().write(build_id, rows)

        @override
        def create(self, build_id: str, layout: Any) -> None:
            super().create(build_id, layout)
            super().write(build_id, orphans.pop(build_id, ()))

    return memory_subject(KeepsRefusedRows)


add('keeps_refused_rows', Broken('a_refused_write_leaves_nothing_for_a_later_build', keeps_refused_rows))


@breaks('every_read_of_a_build_that_is_not_there_raises', raises=pytest.fail.Exception)
class ReadsAGoneBuildAsEmpty(MemoryStore):
    @override
    def _rows(self, build_id: str) -> list[RecordRow]:
        return super()._rows(build_id) if build_id in self._db.builds else []


@breaks('every_read_of_a_build_that_is_not_there_raises', raises=pytest.fail.Exception)
class RemembersTheCandidatesOfAGoneBuild(MemoryStore):
    @override
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._remembered: dict[str, Candidates] = {}

    @override
    def candidates(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Candidates:
        if build_id not in self._remembered:
            self._remembered[build_id] = super().candidates(build_id, words, vector, condition)
        return self._remembered[build_id]


@breaks('remove_may_be_repeated_and_leaves_other_builds', raises=BuildGoneError)
class RefusesASecondRemoval(MemoryStore):
    @override
    def remove(self, build_id: str) -> None:
        _ = self._index(build_id)
        super().remove(build_id)


@breaks('builds_do_not_see_each_others_rows')
class ReadsAllBuilds(MemoryStore):
    @override
    def _visible(self, index: Index) -> dict[Any, RecordRow]:
        others = {key: row for other in self._db.builds.values() for key, row in other.rows.items()}
        return {**others, **index.rows}


# What is written comes back.


class Altering(MemoryStore):
    """Stores another row than the one that was written."""

    def _altered(self, row: RecordRow) -> RecordRow:
        return row

    @override
    def _put(self, index: Index, row: RecordRow) -> None:
        super()._put(index, self._altered(row))


@breaks('a_payload_comes_back_to_the_byte')
class ParsesThePayload(Altering):
    @override
    def _altered(self, row: RecordRow) -> RecordRow:
        return replace(row, payload=json.dumps(json.loads(row.payload)))


@breaks('a_stored_value_is_never_run')
class RunsThePayload(Altering):
    @override
    def _altered(self, row: RecordRow) -> RecordRow:
        with suppress(Exception):
            _ = eval(json.loads(row.payload))  # noqa: S307 - what the check has to notice
        return row


@breaks('scan_gives_the_fields_as_written_and_in_their_order')
class SortsFieldsByKind(Altering):
    @override
    def _altered(self, row: RecordRow) -> RecordRow:
        return replace(row, fields=tuple(sorted(row.fields, key=lambda one: one.kind)))


@breaks('scan_gives_the_fields_without_vectors')
class ScansWithVectors(MemoryStore):
    @override
    def scan(self, build_id: str) -> Generator[RecordRow]:
        return (one for one in self._rows(build_id))


@breaks('attributes_with_several_values_come_back')
class SortsAttributeValues(Altering):
    @override
    def _altered(self, row: RecordRow) -> RecordRow:
        return replace(row, attributes={name: tuple(sorted(values)) for name, values in row.attributes.items()})


@breaks('keys_with_any_characters_stay_apart')
class ComposesKeys(Altering):
    @override
    def _altered(self, row: RecordRow) -> RecordRow:
        return replace(row, id=RecordId(composed(row.id.key), row.id.source))


@breaks('the_same_key_in_two_sources_is_two_records')
class KeyedByKeyAlone(MemoryStore):
    @override
    def _put(self, index: Index, row: RecordRow) -> None:
        index.rows[row.id.key] = row


@breaks('the_longest_key_and_source_are_kept_whole')
class CutsLongKeys(Altering):
    @override
    def _altered(self, row: RecordRow) -> RecordRow:
        return replace(row, id=row.id._replace(key=row.id.key[:2_000]))


@breaks('scan_is_in_the_order_of_record_id_by_code_point')
class Utf16Order(MemoryStore):
    @override
    def scan(self, build_id: str) -> Generator[RecordRow]:
        return (
            one
            for one in sorted(super().scan(build_id), key=lambda row: (row.id.key.encode('utf-16-be'), row.id.source))
        )


@breaks('read_leaves_out_unknown_ids')
class ReadsByKeyAlone(MemoryStore):
    @override
    def read(self, build_id: str, records: Iterable[RecordId]) -> Mapping[RecordId, str]:
        payloads = {row.id.key: row.payload for row in self._rows(build_id)}
        return {record: payloads[record.key] for record in records if record.key in payloads}


@breaks('read_answers_thousands_of_ids_at_once')
class ReadsOnePageOfIds(MemoryStore):
    @override
    def read(self, build_id: str, records: Iterable[RecordId]) -> Mapping[RecordId, str]:
        return super().read(build_id, itertools.islice(records, 1000))


# Word search.


@breaks('a_word_finds_the_fields_that_hold_it')
class MatchesParts(MemoryStore):
    @override
    def _occurrences(self, query: set[str], text: str) -> Counter[str]:
        return Counter(word for word in query if word in text)


@breaks('several_words_are_joined_by_or')
class JoinsByAnd(MemoryStore):
    @override
    def _occurrences(self, query: set[str], text: str) -> Counter[str]:
        found = super()._occurrences(query, text)
        return found if set(found) == query else Counter()


@breaks('every_field_of_a_record_that_holds_the_word_is_returned')
class OneFieldOfARecord(MemoryStore):
    @override
    def words(self, build_id: str, words: Sequence[str], condition: Filter) -> Generator[tuple[RecordId, int, float]]:
        return (one for one in {found[0]: found for found in super().words(build_id, words, condition)}.values())


@breaks('words_are_not_stemmed_or_completed')
class Stems(MemoryStore):
    @override
    def _tokens(self, text: str) -> list[str]:
        return [word.removesuffix('ning').removesuffix('s') for word in super()._tokens(text)]


@breaks('query_syntax_in_a_word_has_no_effect_on_words')
class TakesWildcards(MemoryStore):
    @override
    def _query(self, words: Sequence[str]) -> set[str]:
        wildcards = {word for word in words if '*' in word}
        return wildcards | super()._query([word for word in words if word not in wildcards])

    @override
    def _occurrences(self, query: set[str], text: str) -> Counter[str]:
        return Counter(word for word in self._tokens(text) for wanted in query if fnmatchcase(word, wanted))


@breaks('operators_stop_words_and_single_letters_are_ordinary_words')
class DropsOperatorNames(MemoryStore):
    @override
    def _query(self, words: Sequence[str]) -> set[str]:
        return super()._query(words) - {'AND', 'OR', 'NOT', 'NEAR'}


@breaks('a_word_that_nothing_holds_finds_nothing')
class FallsBackToEverything(MemoryStore):
    @override
    def _lexical(self, rows: list[RecordRow], words: Sequence[str]) -> dict[tuple[RecordId, int], float]:
        everything = {(row.id, at): 0.0 for row in rows for at, _ in enumerate(row.fields)}
        return super()._lexical(rows, words) or everything


@breaks('lexical_scores_are_finite_numbers')
class InfiniteScores(MemoryStore):
    @override
    def _weight(self, fields: int, holders: int, occurrences: int) -> float:
        return float('-inf') if fields == holders else super()._weight(fields, holders, occurrences)


@breaks('a_rarer_word_scores_higher')
class IgnoresRarity(MemoryStore):
    @override
    def _weight(self, fields: int, holders: int, occurrences: int) -> float:
        return float(occurrences)


@breaks('a_more_frequent_word_scores_higher')
class IgnoresFrequency(MemoryStore):
    @override
    def _weight(self, fields: int, holders: int, occurrences: int) -> float:
        return fields / holders


# Exact names.


@breaks('exact_finds_only_a_field_with_that_whole_name')
class MatchesTheStartOfAName(MemoryStore):
    @override
    def _is_named(self, one: FieldRow, name: str) -> bool:
        return one.name is not None and one.name.startswith(name)


@breaks('exact_gives_the_first_kind_in_the_order_of_priority')
class GivesTheLastKind(MemoryStore):
    @override
    def exact(self, build_id: str, name: str, condition: Filter, limit: int) -> Mapping[RecordId, int]:
        rows = self._passing(build_id, condition)
        kinds = {row.id: [one.kind for one in row.fields if self._is_named(one, name)] for row in rows}
        return {record: max(found) for record, found in kinds.items() if found}


@breaks('exact_does_not_depend_on_the_word_index')
class NamesFromTheWordIndex(MemoryStore):
    @override
    def _is_named(self, one: FieldRow, name: str) -> bool:
        return one.words is not None and super()._is_named(one, name)


# The vectors of a build.


type Embedded = tuple[RecordId, int, str, bytes]
type Numbers = np.ndarray[Any, np.dtype[Any]]


@breaks('embedded_gives_the_fields_with_a_vector_in_their_order')
class EmbedsInTheOrderOfKinds(MemoryStore):
    @override
    def embedded(self, build_id: str) -> Generator[Embedded]:
        return (one for one in sorted(super().embedded(build_id), key=lambda one: (one[0], one[1])))


@breaks('embedded_gives_the_fields_with_a_vector_in_their_order')
class EmbedsZerosForAMissingVector(MemoryStore):
    @override
    def embedded(self, build_id: str) -> Generator[Embedded]:
        zeros = bytes(4 * self._index(build_id).layout.dimensions)
        return ((row.id, one.kind, one.text, one.vector or zeros) for row in self._rows(build_id) for one in row.fields)


@breaks('embedded_is_in_the_order_of_record_id_by_code_point')
class EmbedsInUtf16Order(MemoryStore):
    @override
    def embedded(self, build_id: str) -> Generator[Embedded]:
        found = super().embedded(build_id)
        return (one for one in sorted(found, key=lambda one: (one[0].key.encode('utf-16-be'), one[0].source)))


class Revectoring(MemoryStore):
    """Gives other vectors than the ones it holds."""

    def _revectored(self, vector: Numbers) -> Numbers:
        return vector

    @override
    def embedded(self, build_id: str) -> Generator[Embedded]:
        return (
            (record, kind, text, self._revectored(np.frombuffer(vector, dtype='<f4')).astype('<f4').tobytes())
            for record, kind, text, vector in super().embedded(build_id)
        )


@breaks('embedded_gives_the_vectors_of_a_dot_build_as_written')
class EmbedsUnitVectorsOfEveryBuild(Revectoring):
    @override
    def _revectored(self, vector: Numbers) -> Numbers:
        length = float(np.linalg.norm(vector))
        return vector / length if length else vector


@breaks('embedded_keeps_the_direction_of_the_vectors_of_a_cosine_build')
class EmbedsNanForAVectorOfZeros(Revectoring):
    @override
    def _revectored(self, vector: Numbers) -> Numbers:
        with np.errstate(invalid='ignore'):
            return vector / np.linalg.norm(vector)


@breaks('embedded_keeps_the_direction_of_the_vectors_of_a_cosine_build')
class EmbedsInHalfPrecision(Revectoring):
    @override
    def _revectored(self, vector: Numbers) -> Numbers:
        with np.errstate(over='ignore'):
            return vector.astype(np.float16)


@breaks('embedded_gives_more_fields_of_a_record_than_one_answer_holds')
class EmbedsAPageOfTheFieldsOfARecord(MemoryStore):
    @override
    def embedded(self, build_id: str) -> Generator[Embedded]:
        grouped = itertools.groupby(super().embedded(build_id), key=lambda one: one[0])
        return (one for _, fields in grouped for one in itertools.islice(fields, 1000))


@breaks('rows_can_be_taken_in_one_thread_after_another', raises=RuntimeError)
class EmbedsForOneThreadOnly(MemoryStore):
    @override
    def embedded(self, build_id: str) -> Generator[Embedded]:
        first = None
        for one in super().embedded(build_id):
            first = first or threading.get_ident()
            if threading.get_ident() != first:
                raise RuntimeError('made in another thread')
            yield one


# Candidates.


class Reshaping(MemoryStore):
    """Returns other candidates than it found."""

    def _reshaped(self, found: Candidates, words: Sequence[str]) -> Candidates:
        return found

    @override
    def candidates(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Candidates:
        return self._reshaped(super().candidates(build_id, words, vector, condition), words)


@breaks('candidates_are_arrays_of_one_length_and_the_stated_types')
class WideKinds(Reshaping):
    @override
    def _reshaped(self, found: Candidates, words: Sequence[str]) -> Candidates:
        return replace(found, kind=found.kind.astype(np.int16))


@breaks('candidate_records_are_in_order_and_each_has_a_field')
class RecordsBackwards(Reshaping):
    @override
    def _reshaped(self, found: Candidates, words: Sequence[str]) -> Candidates:
        last = len(found.records) - 1
        return replace(found, records=list(reversed(found.records)), record=(last - found.record).astype(np.int32))


@breaks('candidates_hold_every_field_of_their_records')
class DropsFieldsWithoutAScore(MemoryStore):
    @override
    def _hits(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> list[Hit]:
        return [
            hit
            for hit in super()._hits(build_id, words, vector, condition)
            if (hit.lexical, hit.similarity) != (None, None)
        ]


@breaks('cosine_similarity_is_the_plain_cosine')
class AlwaysDot(MemoryStore):
    @override
    def _similarity(self, query: bytes, vector: bytes, similarity: str) -> float:
        return super()._similarity(query, vector, 'dot')


@breaks('dot_similarity_is_the_plain_dot_product')
class AlwaysCosine(MemoryStore):
    @override
    def _similarity(self, query: bytes, vector: bytes, similarity: str) -> float:
        return super()._similarity(query, vector, 'cosine')


@breaks('dot_products_of_very_short_and_very_long_vectors_are_exact')
class LosesSmallProducts(MemoryStore):
    """Like a score of 32 bits to which 1 was added, so that it is never negative."""

    @override
    def _similarity(self, query: bytes, vector: bytes, similarity: str) -> float:
        return float(np.float32(1 + super()._similarity(query, vector, similarity))) - 1


@breaks('equal_vectors_have_one_similarity_however_many_are_compared')
class RoundsByPlace(MemoryStore):
    """Like the product of a matrix, in which the last bits of a row depend on its place."""

    @override
    def candidates(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Candidates:
        found = super().candidates(build_id, words, vector, condition)
        similarity = found.similarity.copy()
        similarity[8::8] = np.nextafter(similarity[8::8], np.float32(np.inf))
        return replace(found, similarity=similarity)


@breaks('a_vector_of_zeros_has_the_similarity_zero')
class NanForZeros(MemoryStore):
    @override
    def _similarity(self, query: bytes, vector: bytes, similarity: str) -> float:
        zero = not any(np.frombuffer(query, dtype='<f4')) or not any(np.frombuffer(vector, dtype='<f4'))
        return float('nan') if zero else super()._similarity(query, vector, similarity)


@breaks('a_missing_score_is_nan')
class ZeroForAMissingScore(Reshaping):
    @override
    def _reshaped(self, found: Candidates, words: Sequence[str]) -> Candidates:
        similarity = np.nan_to_num(found.similarity).astype(np.float32)
        return replace(found, lexical=np.nan_to_num(found.lexical), similarity=similarity)


@breaks('without_words_no_field_has_a_lexical_score')
class ScoresWithoutWords(Reshaping):
    @override
    def _reshaped(self, found: Candidates, words: Sequence[str]) -> Candidates:
        return found if words else replace(found, lexical=np.zeros_like(found.lexical))


@breaks('candidates_have_the_lexical_scores_of_words')
class OtherLexicalScores(Reshaping):
    @override
    def _reshaped(self, found: Candidates, words: Sequence[str]) -> Candidates:
        return replace(found, lexical=found.lexical * 2)


# Filters.


def shares(row: RecordRow, name: str, values: tuple[str, ...]) -> bool:
    return bool(set(row.attributes.get(name, ())) & set(values))


def all_of(row: RecordRow, wanted: Mapping[str, tuple[str, ...]]) -> bool:
    return all(shares(row, *one) for one in wanted.items())


def none_of(row: RecordRow, unwanted: Mapping[str, tuple[str, ...]]) -> bool:
    return not any(shares(row, *one) for one in unwanted.items())


@breaks('any_of_passes_a_record_with_one_of_the_values')
class TakesTheFirstValue(MemoryStore):
    @override
    def _passes(self, row: RecordRow, condition: Filter) -> bool:
        first = {name: values[:1] for name, values in condition.any_of.items()}
        return super()._passes(row, replace(condition, any_of=first))


@breaks('none_of_passes_a_record_with_none_of_the_values')
class IgnoresNoneOf(MemoryStore):
    @override
    def _passes(self, row: RecordRow, condition: Filter) -> bool:
        return all_of(row, condition.any_of)


@breaks('any_of_and_none_of_must_both_hold')
class NoneOfOnlyAlone(MemoryStore):
    @override
    def _passes(self, row: RecordRow, condition: Filter) -> bool:
        return all_of(row, condition.any_of) if condition.any_of else none_of(row, condition.none_of)


@breaks('conditions_on_several_attributes_must_all_hold')
class OneConditionIsEnough(MemoryStore):
    @override
    def _passes(self, row: RecordRow, condition: Filter) -> bool:
        wanted = not condition.any_of or any(shares(row, *one) for one in condition.any_of.items())
        return wanted and none_of(row, condition.none_of)


@breaks('a_record_without_the_attribute_fails_any_of_and_passes_none_of')
class MissingAttributePasses(MemoryStore):
    @override
    def _passes(self, row: RecordRow, condition: Filter) -> bool:
        present = {name: values for name, values in condition.any_of.items() if name in row.attributes}
        return super()._passes(row, replace(condition, any_of=present))


@breaks('a_filter_value_is_compared_as_text')
class ValuesArePatterns(MemoryStore):
    @override
    def _passes(self, row: RecordRow, condition: Filter) -> bool:
        def has(name: str, patterns: tuple[str, ...]) -> bool:
            return any(fnmatchcase(value, one) for value in row.attributes.get(name, ()) for one in patterns)

        wanted = all(has(*one) for one in condition.any_of.items())
        return wanted and not any(has(*one) for one in condition.none_of.items())


def folded_name(name: str) -> str:
    return name.lower().replace('-', '_')


@breaks('each_attribute_name_is_its_own')
class FoldsAttributeNames(Altering):
    @override
    def _altered(self, row: RecordRow) -> RecordRow:
        return replace(row, attributes={folded_name(name): values for name, values in row.attributes.items()})

    @override
    def _passes(self, row: RecordRow, condition: Filter) -> bool:
        wanted = {folded_name(name): values for name, values in condition.any_of.items()}
        return super()._passes(row, replace(condition, any_of=wanted))


@breaks('an_attribute_without_values_is_like_a_missing_one')
class NoValuesPassEveryCondition(MemoryStore):
    @override
    def _passes(self, row: RecordRow, condition: Filter) -> bool:
        wanted = {name: values for name, values in condition.any_of.items() if row.attributes.get(name) != ()}
        return super()._passes(row, replace(condition, any_of=wanted))


@breaks('a_filter_that_no_record_passes_gives_nothing')
class DropsAFilterThatFindsNothing(MemoryStore):
    @override
    def _passing(self, build_id: str, condition: Filter) -> list[RecordRow]:
        return super()._passing(build_id, condition) or self._rows(build_id)


# The total.


@breaks('total_is_filtered_like_every_search')
class CountsUnfiltered(MemoryStore):
    @override
    def total(self, build_id: str, words: Sequence[str] | None, name: str | None, condition: Filter) -> int:
        return super().total(build_id, words, name, Filter())


@breaks('total_by_words_counts_records_not_fields')
class CountsFields(MemoryStore):
    @override
    def total(self, build_id: str, words: Sequence[str] | None, name: str | None, condition: Filter) -> int:
        if words is None:
            return super().total(build_id, words, name, condition)
        return len(self._lexical(self._passing(build_id, condition), words))


@breaks('total_by_name_counts_the_records_with_the_name')
class CountsWithoutTheName(MemoryStore):
    @override
    def total(self, build_id: str, words: Sequence[str] | None, name: str | None, condition: Filter) -> int:
        return super().total(build_id, words, None, condition)


@breaks('total_counts_a_record_with_word_and_name_once')
class AddsBothCounts(MemoryStore):
    @override
    def total(self, build_id: str, words: Sequence[str] | None, name: str | None, condition: Filter) -> int:
        if words is None or name is None:
            return super().total(build_id, words, name, condition)
        by_name = super().total(build_id, None, name, condition)
        return super().total(build_id, words, None, condition) + by_name


@breaks('total_without_words_and_name_counts_every_record_that_passes')
class CountsNothingWithoutAQuery(MemoryStore):
    @override
    def total(self, build_id: str, words: Sequence[str] | None, name: str | None, condition: Filter) -> int:
        return super().total(build_id, words or (), name, condition)


# The window.


@breaks('words_takes_the_records_with_the_best_field', window=SMALL)
class AddsTheScoresOfFields(MemoryStore):
    @override
    def _best(self, hits: list[tuple[RecordId, float]]) -> set[RecordId]:
        sums: dict[RecordId, float] = {}
        for record, score in hits:
            sums[record] = sums.get(record, 0.0) + score
        return super()._best(list(sums.items()))


@breaks('words_returns_every_matching_field_of_the_records_it_takes', window=SMALL)
class WordsOfTheBestFieldOnly(MemoryStore):
    @override
    def words(self, build_id: str, words: Sequence[str], condition: Filter) -> Generator[tuple[RecordId, int, float]]:
        found = list(super().words(build_id, words, condition))
        best = {record: max(score for other, _, score in found if other == record) for record, _, _ in found}
        return (one for one in found if one[2] == best[one[0]])


@breaks('candidates_take_the_records_with_the_best_similarity', window=SMALL)
class FirstRecordsByVector(MemoryStore):
    @override
    def _chosen(self, hits: list[Hit]) -> list[Hit]:
        records = self._best([(hit.record, 0.0) for hit in hits])
        return [hit for hit in hits if hit.record in records]


@breaks('candidates_take_the_records_with_the_best_words', window=SMALL)
class CandidatesByVectorAlone(MemoryStore):
    @override
    def _chosen(self, hits: list[Hit]) -> list[Hit]:
        records = self._best([(hit.record, hit.similarity) for hit in hits if hit.similarity is not None])
        return [hit for hit in hits if hit.record in records]


@breaks('every_candidate_has_every_score_that_it_can_have', window=SMALL)
class OnlyTheScoreThatChose(MemoryStore):
    @override
    def _chosen(self, hits: list[Hit]) -> list[Hit]:
        by_words = self._best([(hit.record, hit.lexical) for hit in hits if hit.lexical is not None])
        chosen = super()._chosen(hits)
        return [
            hit._replace(similarity=None) if hit.record in by_words else hit._replace(lexical=None) for hit in chosen
        ]


@breaks('candidates_hold_the_best_hybrid_field_of_a_record_in_play', window=SMALL)
class ReturnsTheFieldsThatBroughtARecordIn(MemoryStore):
    @override
    def _chosen(self, hits: list[Hit]) -> list[Hit]:
        by_words = [(hit, hit.lexical) for hit in hits if hit.lexical is not None]
        by_vector = [(hit, hit.similarity) for hit in hits if hit.similarity is not None]
        chosen = self._brought(by_words) + self._brought(by_vector)
        return list({(hit.record, hit.position): hit for hit in chosen}.values())

    def _brought(self, scored: list[tuple[Hit, float]]) -> list[Hit]:
        records = self._best([(hit.record, score) for hit, score in scored])
        best = {record: max(score for hit, score in scored if hit.record == record) for record in records}
        return [hit for hit, score in scored if hit.record in records and score == best[hit.record]]


@breaks('records_tied_at_the_window_are_taken_in_record_order', window=SMALL)
class TiesBackwards(MemoryStore):
    @override
    def _best(self, hits: list[tuple[RecordId, float]]) -> set[RecordId]:
        best = dict(sorted(hits, key=lambda one: one[1]))
        backwards = sorted(best, reverse=True)
        return set(sorted(backwards, key=lambda record: -best[record])[: self.window])


def ties_alternate() -> Subject:
    calls = itertools.count()

    class TiesAlternate(MemoryStore):
        @override
        def _best(self, hits: list[tuple[RecordId, float]]) -> set[RecordId]:
            best = dict(sorted(hits, key=lambda one: one[1]))
            ordered = sorted(best, reverse=next(calls) % 2 == 1)
            return set(sorted(ordered, key=lambda record: -best[record])[: self.window])

    return memory_subject(TiesAlternate, window=SMALL)


add('ties_alternate', Broken('the_same_query_gives_the_same_fields_every_time', ties_alternate))


@breaks('the_total_is_not_limited_by_the_window', window=SMALL)
class TotalOfTheWindow(MemoryStore):
    @override
    def total(self, build_id: str, words: Sequence[str] | None, name: str | None, condition: Filter) -> int:
        return min(super().total(build_id, words, name, condition), SMALL)


@breaks('a_filter_removes_records_before_the_window_is_cut', window=SMALL)
class FiltersAfterTheWindow(MemoryStore):
    @override
    def words(self, build_id: str, words: Sequence[str], condition: Filter) -> Generator[tuple[RecordId, int, float]]:
        passing = {row.id for row in self._passing(build_id, condition)}
        return (found for found in super().words(build_id, words, Filter()) if found[0] in passing)


# The lease of a builder.


@breaks('a_build_with_a_held_lease_is_not_abandoned')
class LeaseOfOneHandle(MemoryStore):
    _held: tuple[str, ...] = ()

    @override
    @contextmanager
    def lease(self, build_id: str) -> Iterator[None]:
        self._held += (build_id,)
        yield

    @override
    def is_abandoned(self, build_id: str) -> bool | None:
        return build_id not in self._held


@breaks('a_lease_that_ended_without_finish_leaves_an_abandoned_build')
class NeverReleasesALease(MemoryStore):
    @override
    @contextmanager
    def lease(self, build_id: str) -> Iterator[None]:
        self._db.leases.append(build_id)
        yield


@breaks('a_store_that_cannot_tell_always_answers_unknown', tells=False)
class GuessesThatABuilderLives(MemoryStore):
    @override
    def is_abandoned(self, build_id: str) -> bool | None:
        return False


# Reading while another handle removes the build.


@breaks('a_read_that_a_removal_interrupts_is_complete_or_raises')
class DoesNotLookAgain(MemoryStore):
    @override
    def _require_still(self, build_id: str, index: Index) -> None:
        pass


# The handle.


@breaks('the_location_holds_no_credentials')
class ShowsThePassword(MemoryStore):
    @property
    @override
    def location(self) -> str:
        return f'memory://user:{self._password}@{self._db.name}'


@breaks('the_ranking_is_named_and_the_same_for_every_handle')
class RankingOfTheHandle(MemoryStore):
    _numbers = itertools.count()
    _number: int | None = None

    @property
    @override
    def ranking(self) -> str:
        self._number = next(self._numbers) if self._number is None else self._number
        return f'{super().ranking}/{self._number}'


# A variant for one read of several. ``_read`` names the read that runs.


class Aimed(MemoryStore):
    """Knows which read is running, so that a subclass can break one and leave the others."""

    _read = ''

    @override
    def exact(self, build_id: str, name: str, condition: Filter, limit: int) -> Mapping[RecordId, int]:
        self._read = 'exact'
        return super().exact(build_id, name, condition, limit)

    @override
    def words(self, build_id: str, words: Sequence[str], condition: Filter) -> Generator[tuple[RecordId, int, float]]:
        self._read = 'words'
        return super().words(build_id, words, condition)

    @override
    def candidates(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Candidates:
        self._read = 'candidates'
        return super().candidates(build_id, words, vector, condition)

    @override
    def total(self, build_id: str, words: Sequence[str] | None, name: str | None, condition: Filter) -> int:
        self._read = 'total'
        return super().total(build_id, words, name, condition)


class Cuts(MemoryStore):
    """One read returns at most ``_limit`` items and says nothing about the rest."""

    _cut_read = ''
    _limit = 0

    def _end(self, name: str) -> int | None:
        return self._limit if name == self._cut_read else None

    @override
    def exact(self, build_id: str, name: str, condition: Filter, limit: int) -> Mapping[RecordId, int]:
        found = super().exact(build_id, name, condition, limit)
        return dict(itertools.islice(found.items(), self._end('exact')))

    @override
    def scan(self, build_id: str) -> Generator[RecordRow]:
        return (one for one in itertools.islice(super().scan(build_id), self._end('scan')))

    @override
    def words(self, build_id: str, words: Sequence[str], condition: Filter) -> Generator[tuple[RecordId, int, float]]:
        return (one for one in itertools.islice(super().words(build_id, words, condition), self._end('words')))

    @override
    def embedded(self, build_id: str) -> Generator[tuple[RecordId, int, str, bytes]]:
        return (one for one in itertools.islice(super().embedded(build_id), self._end('embedded')))

    @override
    def counts(self, build_id: str) -> Counts:
        found = super().counts(build_id)
        return replace(found, records=min(found.records, self._end('counts') or found.records))

    @override
    def total(self, build_id: str, words: Sequence[str] | None, name: str | None, condition: Filter) -> int:
        found = super().total(build_id, words, name, condition)
        return min(found, self._end('total') or found)

    @override
    def candidates(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Candidates:
        found = super().candidates(build_id, words, vector, condition)
        end = self._end('candidates') or len(found.records)
        kept = found.record < end
        return Candidates(
            records=found.records[:end],
            record=found.record[kept],
            kind=found.kind[kept],
            lexical=found.lexical[kept],
            similarity=found.similarity[kept],
        )


def cutting(read: str, limit: int) -> Subject:
    class CutsOneRead(Cuts):
        _cut_read = read
        _limit = limit

    return memory_subject(CutsOneRead)


for _limit in (10, 100, 1000):
    for _read in ('exact', 'scan', 'words', 'counts', 'total', 'candidates', 'embedded'):
        add(
            f'{_read}_cut_at_{_limit}',
            Broken('no_result_is_cut_without_a_word', lambda read=_read, limit=_limit: cutting(read, limit)),
        )


def reading_32_words(read: str) -> Subject:
    class Reads32Words(Aimed):
        @override
        def _query(self, words: Sequence[str]) -> set[str]:
            return super()._query(words[:32] if self._read == read else words)

    return memory_subject(Reads32Words)


for _read in ('words', 'candidates', 'total'):
    add(f'32_words_in_{_read}', Broken('all_of_64_words_are_searched', lambda read=_read: reading_32_words(read)))


def with_wildcards(read: str) -> Subject:
    class Wildcards(Aimed):
        """In one read ``*`` and ``%`` stand for any characters."""

        @override
        def _query(self, words: Sequence[str]) -> set[str]:
            wild = {word.replace('%', '*') for word in words if self._read == read and set(word) & set('*%')}
            return wild | super()._query([word for word in words if word.replace('%', '*') not in wild])

        @override
        def _occurrences(self, query: set[str], text: str) -> Counter[str]:
            return Counter(word for word in self._tokens(text) for wanted in query if fnmatchcase(word, wanted))

    return memory_subject(Wildcards)


add(
    'wildcards_in_candidates',
    Broken('query_syntax_in_a_word_has_no_effect_on_candidates', lambda: with_wildcards('candidates')),
)
add('wildcards_in_total', Broken('query_syntax_in_a_word_has_no_effect_on_total', lambda: with_wildcards('total')))


@breaks('query_syntax_in_a_word_has_no_effect_on_words')
class ReadsColonStarAsAPrefix(MemoryStore):
    @override
    def _query(self, words: Sequence[str]) -> set[str]:
        prefixes = {word.replace(':', '') for word in words if word.endswith(':*')}
        return prefixes | super()._query([word for word in words if not word.endswith(':*')])

    @override
    def _occurrences(self, query: set[str], text: str) -> Counter[str]:
        return Counter(word for word in self._tokens(text) for wanted in query if fnmatchcase(word, wanted))


@breaks('query_syntax_in_a_word_has_no_effect_on_words')
class ReadsAnExclamationMarkAsNot(MemoryStore):
    @override
    def words(self, build_id: str, words: Sequence[str], condition: Filter) -> Generator[tuple[RecordId, int, float]]:
        if not words[0].startswith('!'):
            return super().words(build_id, words, condition)
        excluded = {record for record, _, _ in super().words(build_id, [words[0][1:]], condition)}
        return ((row.id, 0, 1.0) for row in self._rows(build_id) if row.id not in excluded)


# Words.


@breaks('the_words_of_a_field_are_indexed_not_its_text')
class IndexesTheText(MemoryStore):
    @override
    def _indexed(self, one: FieldRow) -> str | None:
        return None if one.words is None else one.text


@breaks('fields_that_are_not_searched_are_not_found_by_words')
class SearchesEveryField(MemoryStore):
    @override
    def _indexed(self, one: FieldRow) -> str | None:
        return super()._indexed(one) or one.text


@breaks('a_word_is_never_split')
class SplitsAtUnknownCharacters(MemoryStore):
    """As FTS5 with ``unicode61`` does, which knows the characters of Unicode 6.1."""

    @override
    def _tokens(self, text: str) -> list[str]:
        return re.sub('[\u19b0-\u19c0\u19c8\u19c9]', ' ', text).split()


@breaks('every_word_finds_its_field')
class IndexesTheBasicPlaneOnly(MemoryStore):
    @override
    def _tokens(self, text: str) -> list[str]:
        return [word for word in super()._tokens(text) if max(word) <= '\uffff']


@breaks('a_word_with_a_mark_is_kept_whole')
class SplitsAtMarks(MemoryStore):
    @override
    def _tokens(self, text: str) -> list[str]:
        return ''.join(' ' if unicodedata.category(one)[0] == 'M' else one for one in text).split()


def folding(fold: Callable[[str], str]) -> Subject:
    class Folds(MemoryStore):
        """Compares words in another form, both of a field and of a query."""

        @override
        def _tokens(self, text: str) -> list[str]:
            return [fold(word) for word in super()._tokens(text)]

    return memory_subject(Folds)


def without_accents(word: str) -> str:
    return ''.join(one for one in unicodedata.normalize('NFD', word) if not unicodedata.combining(one))


for _name, _fold in {
    'accents': without_accents,
    'case': str.casefold,
    'compatibility': lambda word: unicodedata.normalize('NFKC', word),
    'nordic': lambda word: word.replace('ø', 'o'),
}.items():
    add(f'folds_{_name}', Broken('words_are_compared_by_code_point', lambda fold=_fold: folding(fold)))


@breaks('exact_gives_only_the_first_records_in_their_order')
class GivesEveryRecordOfAName(MemoryStore):
    @override
    def exact(self, build_id: str, name: str, condition: Filter, limit: int) -> Mapping[RecordId, int]:
        return super().exact(build_id, name, condition, 1_000_000)


@breaks('exact_gives_only_the_first_records_in_their_order')
class GivesTheLastRecordsOfAName(MemoryStore):
    @override
    def exact(self, build_id: str, name: str, condition: Filter, limit: int) -> Mapping[RecordId, int]:
        return dict(sorted(super().exact(build_id, name, condition, 1_000_000).items())[-limit:])


@breaks('the_longest_word_is_compared_whole')
class CutsWordsAt254(MemoryStore):
    @override
    def _tokens(self, text: str) -> list[str]:
        return [word[:254] for word in super()._tokens(text)]


@breaks('the_longest_word_is_compared_whole')
class IgnoresWordsAbove1000Bytes(MemoryStore):
    @override
    def _tokens(self, text: str) -> list[str]:
        return [word for word in super()._tokens(text) if len(word.encode()) <= 1000]


@breaks('a_filter_does_not_change_lexical_scores')
class ScoresOverThePassingRecords(MemoryStore):
    _only = Filter()

    @override
    def words(self, build_id: str, words: Sequence[str], condition: Filter) -> Generator[tuple[RecordId, int, float]]:
        self._only = condition
        return super().words(build_id, words, condition)

    @override
    def _lexical(self, rows: list[RecordRow], words: Sequence[str]) -> dict[tuple[RecordId, int], float]:
        return super()._lexical([row for row in rows if self._passes(row, self._only)], words)


def keeping_the_query_on_the_handle() -> Subject:
    """Every thread has put its words there before the first one reads them."""
    barrier = threading.Barrier(THREADS)

    class KeepsTheQueryOnTheHandle(MemoryStore):
        _asked: Sequence[str] = ()

        @override
        def words(
            self, build_id: str, words: Sequence[str], condition: Filter
        ) -> Generator[tuple[RecordId, int, float]]:
            self._asked = words
            if threading.current_thread() is not threading.main_thread():
                _ = barrier.wait(timeout=30)
            return super().words(build_id, self._asked, condition)

    return memory_subject(KeepsTheQueryOnTheHandle)


add('query_on_the_handle', Broken('one_handle_serves_several_threads', keeping_the_query_on_the_handle))


@breaks('total_by_name_counts_the_records_with_the_name')
class IgnoresTheNameWithoutWords(MemoryStore):
    @override
    def total(self, build_id: str, words: Sequence[str] | None, name: str | None, condition: Filter) -> int:
        return super().total(build_id, words, None if words is not None and not words else name, condition)


# Names.


@breaks('a_name_is_compared_as_text_character_by_character')
class PutsTheNameIntoTheStatement(MemoryStore):
    @override
    def _is_named(self, one: FieldRow, name: str) -> bool:
        return "' or '" in name or super()._is_named(one, name)


@breaks('a_name_is_compared_as_text_character_by_character', raises=IndexStorageError)
class BreaksOnAQuoteInAName(MemoryStore):
    @override
    def _is_named(self, one: FieldRow, name: str) -> bool:
        if "'" in name:
            raise IndexStorageError('syntax error')
        return super()._is_named(one, name)


@breaks('a_name_is_compared_as_text_character_by_character')
class NameIsAPatternInTotal(Aimed):
    @override
    def _is_named(self, one: FieldRow, name: str) -> bool:
        if self._read != 'total' or one.name is None:
            return super()._is_named(one, name)
        return fnmatchcase(one.name, name.replace('%', '*').replace('_', '?'))


@breaks('a_name_is_compared_as_text_character_by_character')
class ComposesNames(MemoryStore):
    @override
    def _is_named(self, one: FieldRow, name: str) -> bool:
        return one.name is not None and composed(one.name) == composed(name)


@breaks('a_name_is_compared_as_text_character_by_character')
class CutsNamesAt255(MemoryStore):
    @override
    def _is_named(self, one: FieldRow, name: str) -> bool:
        return one.name is not None and one.name[:255] == name[:255]


def without_null(text: str | None) -> str | None:
    return None if text is None or text.lower() == 'null' else text


_NULL = 'the_text_null_is_a_text_like_any_other'


@breaks(_NULL)
class NullIsNoName(MemoryStore):
    @override
    def _put(self, index: Index, row: RecordRow) -> None:
        super()._put(index, replace(row, fields=tuple(replace(one, name=without_null(one.name)) for one in row.fields)))


@breaks(_NULL)
class NullIsNoWord(MemoryStore):
    @override
    def _tokens(self, text: str) -> list[str]:
        return [word for word in super()._tokens(text) if without_null(word)]


@breaks(_NULL)
class NullIsNoKey(MemoryStore):
    @override
    def read(self, build_id: str, records: Iterable[RecordId]) -> Mapping[RecordId, str]:
        return super().read(build_id, [one for one in records if without_null(one.key)])


@breaks(_NULL)
class NullIsNoValue(MemoryStore):
    @override
    def _passes(self, row: RecordRow, condition: Filter) -> bool:
        def known(mapping: Mapping[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
            return {name: tuple(filter(without_null, values)) for name, values in mapping.items()}

        return super()._passes(row, Filter(any_of=known(condition.any_of), none_of=known(condition.none_of)))


@breaks('a_word_that_is_asked_twice_counts_twice')
class CountsARepeatedWordOnce(MemoryStore):
    @override
    def _lexical(self, rows: list[RecordRow], words: Sequence[str]) -> dict[tuple[RecordId, int], float]:
        return super()._lexical(rows, list(dict.fromkeys(words)))


# Filters.


def comparing_values_as(normal: Callable[[str], str]) -> Subject:
    class ComparesAlteredValues(MemoryStore):
        @override
        def _passes(self, row: RecordRow, condition: Filter) -> bool:
            def altered(mapping: Mapping[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
                return {name: tuple(map(normal, values)) for name, values in mapping.items()}

            wanted = Filter(any_of=altered(condition.any_of), none_of=altered(condition.none_of))
            return super()._passes(replace(row, attributes=altered(row.attributes)), wanted)

    return memory_subject(ComparesAlteredValues)


_EXACT_VALUES = 'a_filter_value_is_compared_character_by_character'
add('values_without_case', Broken(_EXACT_VALUES, lambda: comparing_values_as(str.lower)))
add('values_without_outer_spaces', Broken(_EXACT_VALUES, lambda: comparing_values_as(str.strip)))
add('values_composed', Broken(_EXACT_VALUES, lambda: comparing_values_as(composed)))
add('values_cut_at_255', Broken(_EXACT_VALUES, lambda: comparing_values_as(lambda value: value[:255])))
add(
    'backslash_is_an_escape',
    Broken('a_filter_value_is_compared_as_text', lambda: comparing_values_as(lambda value: value.replace('\\', ''))),
)


@breaks('a_filter_value_is_compared_as_text')
class ValuesArePatternsInTotal(Aimed):
    @override
    def _passes(self, row: RecordRow, condition: Filter) -> bool:
        if self._read != 'total':
            return super()._passes(row, condition)

        def has(name: str, patterns: tuple[str, ...]) -> bool:
            return any(fnmatchcase(value, one) for value in row.attributes.get(name, ()) for one in patterns)

        wanted = all(has(*one) for one in condition.any_of.items())
        return wanted and not any(has(*one) for one in condition.none_of.items())


@breaks('each_attribute_name_is_its_own')
class AttributeNamesWithoutCaseInTotal(Aimed):
    @override
    def _passes(self, row: RecordRow, condition: Filter) -> bool:
        if self._read != 'total':
            return super()._passes(row, condition)
        lowered = {name.lower(): values for name, values in row.attributes.items()}
        wanted = {name.lower(): values for name, values in condition.any_of.items()}
        return super()._passes(replace(row, attributes=lowered), replace(condition, any_of=wanted))


@breaks('an_empty_list_of_values_passes_nothing_in_any_of_and_everything_in_none_of')
class SkipsAnEmptyAnyOf(MemoryStore):
    @override
    def _passes(self, row: RecordRow, condition: Filter) -> bool:
        listed = {name: values for name, values in condition.any_of.items() if values}
        return super()._passes(row, replace(condition, any_of=listed))


@breaks('an_empty_list_of_values_passes_nothing_in_any_of_and_everything_in_none_of')
class AnEmptyNoneOfPassesNothing(MemoryStore):
    @override
    def _passes(self, row: RecordRow, condition: Filter) -> bool:
        return all(condition.none_of.values()) and super()._passes(row, condition)


# Records, builds and the catalog.


@breaks('a_key_and_a_source_do_not_run_together')
class OneIdOfKeySlashSource(MemoryStore):
    @override
    def _put(self, index: Index, row: RecordRow) -> None:
        index.rows[f'{row.id.key}/{row.id.source}'] = row


@breaks('read_leaves_out_unknown_ids', raises=KeyError)
class RaisesForAnUnknownId(MemoryStore):
    @override
    def read(self, build_id: str, records: Iterable[RecordId]) -> Mapping[RecordId, str]:
        payloads = {row.id: row.payload for row in self._rows(build_id)}
        return {record: payloads[record] for record in records}


@breaks('any_other_version_text_is_a_lost_race', raises=ValueError)
class ReadsTheVersionAsANumber(MemoryStore):
    @override
    def replace_catalog(self, document: str, expected: str | None) -> str:
        if expected is not None:
            _ = int(expected)
        return super().replace_catalog(document, expected)


@breaks('any_other_version_text_is_a_lost_race', raises=pytest.fail.Exception)
class TrimsTheVersion(MemoryStore):
    @override
    def replace_catalog(self, document: str, expected: str | None) -> str:
        return super().replace_catalog(document, None if expected is None else expected.strip())


@breaks('a_finished_build_takes_no_further_write', raises=pytest.fail.Exception)
class WritesAfterFinish(MemoryStore):
    @override
    def write(self, build_id: str, rows: Sequence[RecordRow]) -> None:
        self._index(build_id).finished = False
        super().write(build_id, rows)


@breaks('a_finished_build_takes_no_further_write')
class EmptiesOnASecondFinish(MemoryStore):
    @override
    def finish(self, build_id: str) -> None:
        index = self._index(build_id)
        if index.finished:
            index.rows.clear()
        super().finish(build_id)


@breaks('creating_a_build_again_is_refused_and_changes_nothing', raises=pytest.fail.Exception)
class CreatesABuildAnew(MemoryStore):
    @override
    def create(self, build_id: str, layout: Layout) -> None:
        _ = self._db.builds.pop(build_id, None)
        super().create(build_id, layout)


@breaks('creating_a_build_again_is_refused_and_changes_nothing')
class EmptiesThenRefuses(MemoryStore):
    @override
    def create(self, build_id: str, layout: Layout) -> None:
        if build_id in self._db.builds:
            self._db.builds[build_id].rows.clear()
        super().create(build_id, layout)


# Vectors.


@breaks('a_query_vector_of_zeros_takes_the_first_records', window=SMALL)
class TakesOtherRecordsForAZeroQuery(MemoryStore):
    @override
    def _chosen(self, hits: list[Hit]) -> list[Hit]:
        if any(hit.similarity for hit in hits):
            return super()._chosen(hits)
        records = sorted({hit.record for hit in hits}, reverse=True)[: self.window]
        return [hit for hit in hits if hit.record in records]


@breaks('a_stored_vector_of_zeros_ranks_above_negative_similarities', window=SMALL)
class ZeroVectorsDoNotCompete(MemoryStore):
    @override
    def _chosen(self, hits: list[Hit]) -> list[Hit]:
        competing = self._best([(hit.record, hit.similarity) for hit in hits if hit.similarity])
        return [hit for hit in hits if hit.record in competing]


@breaks('vectors_of_4000_numbers_are_compared_whole')
class ComparesTwoThousandNumbers(MemoryStore):
    @override
    def _similarity(self, query: bytes, vector: bytes, similarity: str) -> float:
        return super()._similarity(query[:8000], vector[:8000], similarity)


# Leases and errors.


@breaks('a_held_lease_counts_for_its_own_build_only')
class AnyLeaseCountsForEveryBuild(MemoryStore):
    @override
    def is_abandoned(self, build_id: str) -> bool | None:
        return not self._db.leases


class Telling(MemoryStore):
    """Its errors say more than they should."""

    def _told(self) -> str:
        return self._password

    @override
    def _index(self, build_id: str) -> Index:
        try:
            return super()._index(build_id)
        except BuildGoneError:
            raise BuildGoneError(f'No build {build_id} at memory://user:{self._told()}@host') from None


@breaks('no_error_names_a_credential')
class PasswordInAnError(Telling):
    pass


@breaks('no_error_names_a_credential')
class EncodedPasswordInAnError(Telling):
    @override
    def _told(self) -> str:
        return quote(self._password, safe='')


@breaks('no_error_names_a_credential')
class PasswordInTheCauseOfAnError(MemoryStore):
    @override
    def _index(self, build_id: str) -> Index:
        try:
            return super()._index(build_id)
        except BuildGoneError as error:
            raise error from ConnectionError(f'password={self._password}')


# Mistakes in one read only, or only with a window.


def splitting(split: Callable[[list[str]], list[str]], *reads: str) -> Subject:
    class SplitsInItsOwnWay(Aimed):
        """Treats words in its own way in some reads, both those of a field and those of a query."""

        @override
        def _tokens(self, text: str) -> list[str]:
            return split(text.split()) if self._read in reads else text.split()

    return memory_subject(SplitsInItsOwnWay)


STOP_WORDS = {'the', 'of', 'a', 'in', 'and', 'or', 'not', 'to', 'with', 'no'}
_CODE_POINTS = 'words_are_compared_by_code_point'
_ORDINARY = 'operators_stop_words_and_single_letters_are_ordinary_words'
for _name, _check, _split in (
    ('folds_accents', _CODE_POINTS, lambda words: [without_accents(word) for word in words]),
    ('drops_other_scripts', 'every_word_finds_its_field', lambda words: [word for word in words if word.isascii()]),
    ('splits_other_scripts', 'a_word_is_never_split', lambda words: re.findall(r'[!-~]+|[^ -~]', ' '.join(words))),
    ('cuts_at_100', 'the_longest_word_is_compared_whole', lambda words: [word[:100] for word in words]),
    ('stems', 'words_are_not_stemmed_or_completed', lambda words: [re.sub('(?<=....)s$', '', word) for word in words]),
    ('drops_letters', _ORDINARY, lambda words: [word for word in words if len(word) > 1]),
    ('drops_stop_words', _ORDINARY, lambda words: [word for word in words if word not in STOP_WORDS]),
    ('first_1000_words', 'a_long_field_is_indexed_to_its_end', lambda words: words[:1000]),
):
    for _reads in (('words',), ('candidates',), ('words', 'candidates', 'total')):
        add(
            f'{_name}_in_{"_".join(_reads)}',
            Broken(_check, lambda split=_split, reads=_reads: splitting(split, *reads)),
        )


@breaks('no_field_of_a_record_is_cut')
class HundredFieldsInWords(MemoryStore):
    @override
    def words(self, build_id: str, words: Sequence[str], condition: Filter) -> Generator[tuple[RecordId, int, float]]:
        found = itertools.groupby(super().words(build_id, words, condition), key=lambda one: one[0])
        return (one for _, fields in found for one in itertools.islice(fields, 100))


@breaks('no_field_of_a_record_is_cut')
class HundredFieldsInScan(MemoryStore):
    @override
    def scan(self, build_id: str) -> Generator[RecordRow]:
        return (replace(row, fields=row.fields[:100]) for row in super().scan(build_id))


@breaks('no_field_of_a_record_is_cut')
class HundredFieldsInCandidates(MemoryStore):
    @override
    def _hits(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> list[Hit]:
        return [hit for hit in super()._hits(build_id, words, vector, condition) if hit.position < 100]


@breaks('a_window_counts_records_not_fields', window=SMALL)
class WindowFromFourTimesTheFields(MemoryStore):
    @override
    def _best(self, hits: list[tuple[RecordId, float]]) -> set[RecordId]:
        return super()._best(sorted(hits, key=lambda hit: (-hit[1], hit[0]))[: 4 * SMALL])


@breaks('records_tied_at_the_window_are_taken_in_record_order', window=SMALL)
class TiesWithoutTheSource(MemoryStore):
    @override
    def _best(self, hits: list[tuple[RecordId, float]]) -> set[RecordId]:
        return super()._best(sorted(hits, key=lambda hit: hit[0].source, reverse=True))

    @override
    def _order(self, record: RecordId) -> tuple[str, ...]:
        return (record.key,)


@breaks('candidates_take_the_best_records_by_the_similarity_of_the_build', window=SMALL)
class WindowByCosine(MemoryStore):
    @override
    def _similarity(self, query: bytes, vector: bytes, similarity: str) -> float:
        return super()._similarity(query, vector, 'cosine')


@breaks('the_best_records_are_chosen_by_all_words', window=SMALL)
class WindowByTheFirstWord(MemoryStore):
    @override
    def words(self, build_id: str, words: Sequence[str], condition: Filter) -> Generator[tuple[RecordId, int, float]]:
        taken = {record for record, _, _ in super().words(build_id, words[:1], condition)}
        every = MemoryStore(self._db).words(build_id, words, condition)
        return (one for one in every if one[0] in taken)


@breaks('each_attribute_name_is_its_own')
class ExcludesWithoutTheCaseOfNames(MemoryStore):
    @override
    def _passes(self, row: RecordRow, condition: Filter) -> bool:
        names = {name.lower(): values for name, values in condition.none_of.items()}
        lowered = replace(row, attributes={name.lower(): values for name, values in row.attributes.items()})
        return super()._passes(row, condition) and super()._passes(lowered, Filter(none_of=names))


# The ability ``Narrowing``.


def breaks_narrowing[S: type[NarrowingStore]](
    check: str, *, raises: type[BaseException] = AssertionError
) -> Callable[[S], S]:
    def register(store: S) -> S:
        add(store.__name__, Broken(check, lambda: replace(memory_subject(store), narrows=True), raises))
        return store

    return register


class Narrowed(NarrowingStore):
    """Its ``nearest`` answers something else than the true one."""

    def _altered(self, found: Any) -> Any:
        return found

    @override
    def nearest_of(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter, fields: int) -> Any:
        return self._altered(super().nearest_of(build_id, words, vector, condition, fields))


_ARRAYS = ('record', 'kind', 'lexical', 'similarity')


def changed(found: Any, **values: Any) -> Any:
    names = (*_ARRAYS, 'threshold', 'lowest', 'highest', 'total')
    return type(found)(**({name: getattr(found, name) for name in names} | values))


def only(found: Any, kept: Any) -> Any:
    """The answer with these of its fields."""
    return changed(found, **{name: getattr(found, name)[kept] for name in _ARRAYS})


_PROMISE = 'nearest_sends_fields_as_candidates_has_them_and_says_what_it_left_out'


@breaks_narrowing(_PROMISE)
class LeavesOutAFieldWithAWord(Narrowed):
    @override
    def _altered(self, found: Any) -> Any:
        worded = np.flatnonzero(~np.isnan(found.lexical))[:1]
        return only(found, np.delete(np.arange(len(found.record)), worded))


@breaks_narrowing(_PROMISE)
class SaysThatNoFieldIsMissing(Narrowed):
    @override
    def _altered(self, found: Any) -> Any:
        return changed(found, threshold=-np.inf)


@breaks_narrowing(_PROMISE)
class LeavesOutFieldsAtTheThreshold(Narrowed):
    @override
    def _altered(self, found: Any) -> Any:
        return only(found, ~(np.isnan(found.lexical) & (found.similarity == np.float32(found.threshold))))


@breaks_narrowing(_PROMISE)
class LowestOfTheSentFields(Narrowed):
    @override
    def _altered(self, found: Any) -> Any:
        there = found.similarity[~np.isnan(found.similarity)]
        return changed(found, lowest=float(there.min()) if len(there) else np.nan)


@breaks_narrowing(_PROMISE)
class HighestOfTheFieldsWithAWord(Narrowed):
    @override
    def _altered(self, found: Any) -> Any:
        there = found.similarity[~np.isnan(found.similarity) & ~np.isnan(found.lexical)]
        return changed(found, highest=float(there.max()) if len(there) else np.nan)


@breaks_narrowing(_PROMISE)
class TotalOfTheSentRecords(Narrowed):
    @override
    def _altered(self, found: Any) -> Any:
        return changed(found, total=len(set(found.record.tolist())))


@breaks_narrowing(_PROMISE)
class SortsTheFieldsOfARecordByKind(Narrowed):
    @override
    def _altered(self, found: Any) -> Any:
        return only(found, np.lexsort((found.kind, found.record)))


@breaks_narrowing('nearest_sends_far_fewer_fields_than_a_large_build_has')
class SendsEveryField(NarrowingStore):
    @override
    def nearest_of(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter, fields: int) -> Any:
        return super().nearest_of(build_id, words, vector, condition, 2**62)


@breaks_narrowing('identify_gives_the_records_in_the_order_asked')
class IdentifiesInTheOrderOfNumbers(NarrowingStore):
    @override
    def identify_in(self, build_id: str, numbers: Sequence[int]) -> list[RecordId]:
        return super().identify_in(build_id, sorted(numbers))


@breaks_narrowing('identify_gives_the_records_in_the_order_asked', raises=pytest.fail.Exception)
class SkipsUnknownNumbers(NarrowingStore):
    @override
    def identify_in(self, build_id: str, numbers: Sequence[int]) -> list[RecordId]:
        held = self._numbers(build_id)
        return [held[number] for number in numbers if number in held]


@breaks_narrowing('a_narrowed_read_of_a_build_that_is_not_there_raises', raises=pytest.fail.Exception)
class IdentifiesNothingInAGoneBuild(NarrowingStore):
    @override
    def identify_in(self, build_id: str, numbers: Sequence[int]) -> list[RecordId]:
        try:
            return super().identify_in(build_id, numbers)
        except BuildGoneError:
            return []


@breaks_narrowing('a_narrowed_read_that_a_removal_interrupts_is_complete_or_raises')
class NarrowsARemovedBuildAsEmpty(NarrowingStore):
    @override
    def nearest_of(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter, fields: int) -> Any:
        try:
            return super().nearest_of(build_id, words, vector, condition, fields)
        except BuildGoneError:
            none = np.array([], dtype=np.int32)
            return SimpleNamespace(
                record=none,
                kind=none.astype(np.int8),
                lexical=none.astype(np.float64),
                similarity=none.astype(np.float32),
                threshold=-np.inf,
                lowest=np.nan,
                highest=np.nan,
                total=0,
            )

    @override
    def identify_in(self, build_id: str, numbers: Sequence[int]) -> list[RecordId]:
        return super().identify_in(build_id, numbers) if numbers else []
