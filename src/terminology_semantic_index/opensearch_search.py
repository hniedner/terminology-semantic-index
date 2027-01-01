"""The queries of a search in OpenSearch, and the scores that they give as arrays.

A search has two steps. The first finds the best records by one kind of score. The second reads that score for all
fields of all records that the first steps found. The score of a field is the same in both.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from itertools import batched
from itertools import islice
import math
import re
import struct
from typing import TYPE_CHECKING
from typing import cast

from .arrays import load_numpy
from .completion import HEAD_LENGTH
from .errors import IndexStorageError
from .store import Candidates
from .store import RecordId
from .vectors import LONGEST

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    import numpy as np

    from .arrays import Array
    from .opensearch_requests import Json
    from .store import Filter
    from .store import RecordRow

__all__ = [
    'NAME_PREFIX',
    'SCORED',
    'Place',
    'all_of',
    'any_of',
    'any_word',
    'asked_of',
    'assembled',
    'attribute_of',
    'attribute_token',
    'compared',
    'digest',
    'not_found_by',
    'numbers_of',
    'one_of',
    'passing',
    'products',
    'record_id',
    'record_text',
    'ways_to',
]

# The server takes at most this many values in one clause.
_MOST_VALUES = 65_536
# The fields with the words of a text and of a record.
_BY_WORDS = frozenset({'words', 'all_words'})
_MOST_LOOKED_FOR = 100
# A word that every version of Python and of this package splits off alike.
_PLAIN_WORD = re.compile(r'\b[a-z]+\b', re.IGNORECASE | re.ASCII)
# The dot product with 64-bit numbers. The server's own function for it gave other last digits while the server warmed
# up, which moves records from one page to another. A score must not be negative, so products below 0 become the numbers
# between 0 and 1, and the others those from 1 on. `_product` turns that back.
_PRODUCT = (
    'float[] v = doc["vector"].value; List q = params.q; double s = 0; '
    'for (int i = 0; i < v.length; ++i) { s += (double) v[i] * ((Number) q.get(i)).doubleValue(); } '
    'return s >= 0 ? 1 + s : 1 / (1 - s);'
)
# What a field is asked for beside its score. All of these are unique together, and give the order of the answer.
SCORED = ('record', 'position', 'kind', 'siblings')
NAME_PREFIX = 'name_prefix'

# A record, the position of a field in it, the kind of the field, and how many fields the record has.
type Place = tuple[str, int, int, int]


def record_text(record: RecordId) -> str:
    """One text for key and source, whose order is that of ``RecordId``, because NUL is in neither of them."""
    return '\0'.join(record)


def record_id(text: str) -> RecordId:
    key, _, source = text.partition('\0')
    return RecordId(key, source)


def digest(text: str) -> str:
    """Stands for a text that must be equal as a whole. The server refuses to index a text of more than 32,766 bytes."""
    return sha256(text.encode()).hexdigest()


def attribute_token(name: str, value: str) -> str:
    return digest(f'{name}\0{value}')


def one_of(field: str, values: Iterable[str]) -> Json:
    """Any of the values, or nothing if there are none."""
    return any_of([{'terms': {field: list(part)}} for part in batched(values, _MOST_VALUES)])


def passing(condition: Filter) -> list[Json]:
    """The filter as clauses for a field or a record."""
    clauses = [_holds(name, values) for name, values in condition.any_of.items()]
    refused = [_holds(name, values) for name, values in condition.none_of.items()]
    return [*clauses, {'bool': {'must_not': refused}}]  # which passes everything if there are none


def _holds(name: str, values: Iterable[str]) -> Json:
    return one_of('attributes', [attribute_token(name, value) for value in values])


def attribute_of(row: RecordRow) -> Json:
    """The first attribute that this record holds. Without one, which is damage, nothing."""
    held = (attribute_token(name, value) for name, values in row.attributes.items() for value in values)
    return one_of('attributes', islice(held, 1))


def ways_to(rows: Sequence[RecordRow], *, completion: bool = False) -> dict[str, Json]:
    """For each field by which these records can be found, a query that has to find one of them.

    Of the attributes and names the first one. Of the words the first plain one of every text, in both fields that
    hold words: not every text is searched by words, so these two can only be compared with each other.
    """
    ways = dict(reversed([way for row in rows for way in (*_ways_by_attribute(row), *_ways_by_name(row, completion))]))
    words = _plain_words(rows)
    own = one_of('record', [record_text(row.id) for row in rows])
    by_words = {'words': _way('field', own, 'words', words), 'all_words': _way('record', own, 'all_words', words)}
    return {**ways, **by_words} if words else ways


def _plain_words(rows: Iterable[RecordRow]) -> list[str]:
    found = (_PLAIN_WORD.search(field.text) for row in rows for field in row.fields)
    return list(dict.fromkeys(word[0].lower() for word in found if word))[:_MOST_LOOKED_FOR]


def _ways_by_attribute(row: RecordRow) -> Iterator[tuple[str, Json]]:
    own = one_of('record', [record_text(row.id)])
    for name, values in row.attributes.items():
        yield from (('attributes', _way('record', own, 'attributes', [attribute_token(name, one)])) for one in values)


def _ways_by_name(row: RecordRow, completion: bool) -> Iterator[tuple[str, Json]]:
    own = one_of('record', [record_text(row.id)])
    for name in (field.name for field in row.fields if field.name is not None):
        yield 'name', _way('field', own, 'name', [digest(name)])
        yield 'all_names', _way('record', own, 'all_names', [digest(name)])
        if completion:
            yield NAME_PREFIX, _way('field', own, NAME_PREFIX, [name[:HEAD_LENGTH]])


def _way(role: str, own: Json, field: str, values: Sequence[str]) -> Json:
    return all_of([{'term': {'role': role}}, own, one_of(field, values)])


def not_found_by(found: Mapping[str, int]) -> str | None:
    """The first field by which nothing was found, although a record holds it."""
    # Whether a text is searched by words shows only in the other one of the two.
    unknown = frozenset[str]() if any(map(found.get, _BY_WORDS)) else _BY_WORDS
    return next((field for field, number in found.items() if not number and field not in unknown), None)


def all_of(clauses: Sequence[Json], *, scored: Json | None = None) -> Json:
    """What passes all clauses. Its score is that of ``scored``, which must match too."""
    return {'bool': {'filter': [*clauses], 'must': [] if scored is None else [scored]}}


def any_word(field: str, words: Iterable[str]) -> Json:
    """A field with one of the words, or nothing if there are none. A word that is asked twice counts twice."""
    asked = [{'term': {field: {'value': word, 'boost': times}}} for word, times in Counter(words).items()]
    return any_of(asked)


def any_of(clauses: Sequence[Json]) -> Json:
    """What passes one of the clauses. Without any, the server would take a query for everything."""
    return {'bool': {'should': list(clauses), 'minimum_should_match': 1}} if clauses else {'match_none': {}}


def numbers_of(vector: bytes, similarity: str) -> list[float]:
    """The numbers of a vector. For the cosine they are brought to the length 1, so that it is the dot product too.

    A vector of zeros stays one, and has the product 0 with every other.
    """
    numbers = list(cast('tuple[float, ...]', struct.unpack(f'<{len(vector) // 4}f', vector)))
    length = math.hypot(*numbers) if similarity == 'cosine' else 0
    return [number / length for number in numbers] if length else numbers


def asked_of(vector: bytes, similarity: str) -> tuple[list[float], float]:
    """The numbers of the vector of a query for the script, and by how much they make a product larger.

    The server keeps a score as a number of 32 bits, and beside the 1 of the script a small product would be lost. So
    the query gets the greatest length of a vector, with which the product of the two longest ones still fits.
    """
    numbers = numbers_of(vector, similarity)
    length = math.hypot(*numbers) if similarity == 'dot' else 0
    times = LONGEST / length if length else 1.0
    return [number * times for number in numbers], times


def compared(vector: Sequence[float], clauses: Sequence[Json]) -> Json:
    """The fields with a vector that pass the clauses, with the similarity as their score."""
    script = {'lang': 'painless', 'source': _PRODUCT, 'params': {'q': vector}}
    return {'script_score': {'query': all_of([{'exists': {'field': 'vector'}}, *clauses]), 'script': script}}


def assembled(
    fields: Sequence[tuple[Place, float]], lexical: Iterable[tuple[Place, float]], times: float
) -> Candidates:
    """The fields in their order, with similarities decoded from the script's scores.

    An input score of 0 marks a missing vector; the output similarity is NaN for that field. Other scores encode
    ``times`` the product, as ``asked_of`` says.
    """
    numpy = load_numpy()
    places = [place for place, _ in fields]
    numbers = _numbered(places)
    by_words = dict(lexical)
    return Candidates(
        records=list(map(record_id, numbers)),
        record=numpy.array([numbers[text] for text, *_ in places], dtype=numpy.int32),
        kind=_kinds(places),
        lexical=numpy.array([by_words.get(place, math.nan) for place in places], dtype=numpy.float64),
        similarity=products(fields, times),
    )


def _kinds(places: Sequence[Place]) -> Array[np.int8]:
    numpy = load_numpy()
    try:
        return numpy.array([kind for _, _, kind, _ in places], dtype=numpy.int8)
    except OverflowError:
        raise IndexStorageError('Stored fields have an unknown kind') from None


def _numbered(places: Sequence[Place]) -> dict[str, int]:
    """The records in their order, each with its number, if all their fields are there."""
    sizes = Counter(text for text, *_ in places)
    if any(sizes[text] != siblings for text, _, _, siblings in places):
        raise IndexStorageError('A record of the build has lost a field')
    return {text: number for number, text in enumerate(sizes)}


def products(fields: Sequence[tuple[Place, float]], times: float) -> Array[np.float32]:
    """What the script compared, or NaN for 0, which it never gives."""
    numpy = load_numpy()
    moved = numpy.array([score for _, score in fields], dtype=numpy.float64)
    with numpy.errstate(divide='ignore'):
        product = numpy.where(moved >= 1, moved - 1, 1 - 1 / moved)
    return numpy.where(numpy.equal(moved, 0), numpy.nan, product / times).astype(numpy.float32)
