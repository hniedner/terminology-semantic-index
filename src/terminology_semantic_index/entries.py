"""From a record of the caller to the rows of a store: what is refused, what is indexed, and under which kind."""

from __future__ import annotations

from collections.abc import Collection
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Set
from dataclasses import replace
import json
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

from .errors import IndexBuildError
from .errors import shown
from .ingest import SourceRecord
from .ingest import has_text_keys
from .store import LONGEST_ID
from .store import FieldRow
from .store import RecordId
from .store import RecordRow
from .words import find_words
from .words import is_blank
from .words import is_storable
from .words import name_key
from .words import own_texts
from .words import plain

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence

    from .profile import Profile
    from .profile import TextKind

__all__ = ['Entry', 'embedded_kinds', 'embedded_texts', 'prepare', 'store_row']

_PAIR = 2


class Entry(NamedTuple):
    """A checked record. ``texts`` are the position of a kind in the profile and the text, in the order of the kinds."""

    id: RecordId
    payload: str
    texts: tuple[tuple[int, str], ...]
    attributes: Mapping[str, tuple[str, ...]]


def prepare(record: SourceRecord, profile: Profile) -> Entry:
    """Check a record and choose the texts that are stored, or raise ``IndexBuildError``.

    A record may leave out its source if the profile has only one. Blank texts are dropped. A text that a record repeats
    is stored once, under the first of its kinds; a later kind keeps its own copy only if it has a use (embedded, words
    or exact) that no stored copy of the text has. Within one kind the texts keep their order.

    Refused are: a blank key; a source or an attribute that the profile does not have; an unknown kind; a missing text
    of a required kind; a second text of a single kind, also an equal one; a record without a text that is embedded; a
    NUL or a lone surrogate in a key, a text or the value of an attribute; a key that is too long together with its
    source; and a payload that is not JSON. The error names the record.
    """
    if not isinstance(cast('object', record), SourceRecord):
        raise IndexBuildError('A record must be a SourceRecord')
    record_id = _record_id(record, profile)
    if record_id.source not in profile.policies:
        raise _refused(record, 'names a source that the build does not have')
    _require_short(record, record_id)
    return Entry(record_id, _payload(record), _texts(record, profile), _attributes(record, profile))


def is_prepared(entry: Entry, profile: Profile) -> bool:
    """Whether ``prepare`` gives an entry with these texts and attributes. All its kinds are in the profile."""
    kinds = tuple(replace(kind, required=False) for kind in profile.kinds)
    fields = tuple((kinds[number].name, text) for number, text in entry.texts)
    record = SourceRecord(entry.id.key, fields, source=entry.id.source, attributes=entry.attributes)
    try:
        again = prepare(record, replace(profile, kinds=kinds))
    except IndexBuildError:
        return False
    return again.texts == entry.texts and _has_required(entry, profile)


def _has_required(entry: Entry, profile: Profile) -> bool:
    return all(_is_served(entry, profile, number) for number, kind in enumerate(profile.kinds) if kind.required)


def _is_served(entry: Entry, profile: Profile, wanted: int) -> bool:
    """Whether a kind has a text, or a text of the kinds before it has all its uses, so that its own was not stored."""
    served: dict[str, set[str]] = {}
    for number, text in entry.texts:
        if number == wanted:
            return True
        if number < wanted:
            served.setdefault(text, set()).update(_uses(profile.kinds[number]))
    return any(_uses(profile.kinds[wanted]) <= uses for uses in served.values())


def _attributes(record: SourceRecord, profile: Profile) -> dict[str, tuple[str, ...]]:
    if not isinstance(cast('object', record.attributes), Mapping):
        raise _refused(record, 'needs a mapping of names to tuples of texts as its attributes')
    values = [_values(record, profile, name) for name in record.attributes]
    attributes = dict(values)
    if len(attributes) != len(values):  # a class of texts can hold two apart that have the same content
        raise _refused(record, 'names an attribute twice')
    return attributes


def _payload(record: SourceRecord) -> str:
    if not isinstance(cast('object', record.payload), dict):  # a search could not give it back
        raise _refused(record, 'has a payload that is no dictionary')
    try:
        text = json.dumps(record.payload, allow_nan=False)
        is_kept = has_text_keys(record.payload)
    except RecursionError:
        raise _refused(record, 'has a payload that is nested too deeply') from None
    except (TypeError, ValueError):  # whose text and notes can hold a part of the payload
        raise _refused(record, 'has a payload that is not JSON') from None
    if not is_kept:
        raise _refused(record, 'has a payload with a key that is no text')
    return text


def _refused(record: SourceRecord, reason: str) -> IndexBuildError:
    return IndexBuildError(f'Record {shown(record.key)} {reason}')


def _record_id(record: SourceRecord, profile: Profile) -> RecordId:
    key = _storable(record, 'key', record.key)
    if not key.strip():
        raise _refused(record, 'has no key')
    source = _only_source(record, profile) if record.source is None else record.source
    return RecordId(key, _storable(record, 'source', source))


def _require_short(record: SourceRecord, record_id: RecordId) -> None:
    if len(''.join(record_id).encode()) > LONGEST_ID:
        raise _refused(record, f'has a key that has more than {LONGEST_ID:,} bytes together with its source')


def _only_source(record: SourceRecord, profile: Profile) -> str:
    if len(profile.policies) > 1:
        raise _refused(record, 'names no source, and the build has several')
    return next(iter(profile.policies))


def _storable(record: SourceRecord, what: str, text: str) -> str:
    """The content of a text, which its class could hide from a check."""
    if not isinstance(cast('object', text), str):
        raise _refused(record, f'has a {what} that is no text')
    content = plain(text)
    if not is_storable(content):
        raise _refused(record, f'has a {what} with a NUL character or a lone surrogate')
    return content


def _texts(record: SourceRecord, profile: Profile) -> tuple[tuple[int, str], ...]:
    supplied = _by_kind(record, profile)
    for kind in profile.kinds:
        _require_number(record, kind, len(supplied[kind.name]))
    kept = tuple(_without_repetitions(profile, supplied))
    if not any(profile.kinds[number].embedded for number, _ in kept):
        raise _refused(record, 'has no text that is embedded')
    return kept


def _by_kind(record: SourceRecord, profile: Profile) -> dict[str, list[str]]:
    texts: dict[str, list[str]] = {kind.name: [] for kind in profile.kinds}
    kinds = tuple(texts)  # not a dictionary, for which a wrong name can be of an impossible type
    for name, text in _pairs(record):
        if name not in kinds:
            raise _refused(record, f'has a text of the unknown kind {shown(name)}')
        content = _storable(record, 'text', text)
        if not is_blank(content):
            texts[name].append(content)
    return texts


def _is_pair(value: object) -> bool:
    """A tuple, a list or a row of a table. A text of two letters and a set of two texts could be taken apart too."""
    if not isinstance(value, Collection) or isinstance(value, str | bytes | Set | Mapping):
        return False
    return getattr(value, 'ndim', 1) == 1 and len(value) == _PAIR


def _pairs(record: SourceRecord) -> list[tuple[str, str]]:
    given = cast('object', record.fields)
    pairs = list(given) if isinstance(given, Iterable) else [None]
    if not all(map(_is_pair, pairs)):
        raise _refused(record, 'needs pairs of a kind and a text as its fields')
    return cast('list[tuple[str, str]]', pairs)


def _require_number(record: SourceRecord, kind: TextKind, texts: int) -> None:
    if kind.required and not texts:
        raise _refused(record, f'has no text of the kind {kind.name!r}')
    if kind.single and texts > 1:
        raise _refused(record, f'has several texts of the kind {kind.name!r}')


def _without_repetitions(profile: Profile, supplied: Mapping[str, Iterable[str]]) -> Iterator[tuple[int, str]]:
    served: dict[str, set[str]] = {}
    for number, kind in enumerate(profile.kinds):
        uses = _uses(kind)
        for text in supplied[kind.name]:
            known = served.setdefault(text, set())
            if uses - known:
                known |= uses
                yield number, text


def _uses(kind: TextKind) -> set[str]:
    return {use for use, wanted in (('vector', kind.embedded), ('words', kind.words), ('name', kind.exact)) if wanted}


def _values(record: SourceRecord, profile: Profile, name: str) -> tuple[str, tuple[str, ...]]:
    if name not in profile.attributes:
        raise _refused(record, f'has the attribute {shown(name)}, which the profile does not have')
    values = own_texts(record.attributes[name])
    if values is None:
        raise _refused(record, f'needs texts in a tuple, a list or a set for the attribute {shown(name)}')
    return plain(name), tuple(_storable(record, 'value of an attribute', value) for value in values)


def embedded_texts(entry: Entry, profile: Profile) -> list[str]:
    """The texts of the entry that need a vector, in their order."""
    return [text for number, text in entry.texts if profile.kinds[number].embedded]


def embedded_kinds(entry: Entry, profile: Profile) -> list[int]:
    """The positions of the kinds of ``embedded_texts``."""
    return [number for number, _ in entry.texts if profile.kinds[number].embedded]


def store_row(entry: Entry, profile: Profile, vectors: Sequence[bytes]) -> tuple[RecordRow, int]:
    """The row of the entry, and how many of its words were too long for the word index.

    ``vectors`` belong to ``embedded_texts``, in the same order.
    """
    if len(vectors) != len(embedded_texts(entry, profile)):
        raise ValueError('Every embedded text needs one vector')
    remaining = iter(vectors)
    made = [_field(profile.kinds[number], number, text, remaining) for number, text in entry.texts]
    row = RecordRow(
        id=entry.id, payload=entry.payload, fields=tuple(field for field, _ in made), attributes=entry.attributes
    )
    return row, sum(left_out for _, left_out in made)


def _field(kind: TextKind, number: int, text: str, vectors: Iterator[bytes]) -> tuple[FieldRow, int]:
    words, left_out = find_words(text) if kind.words else (None, 0)
    name = name_key(text) if kind.exact else None
    vector = next(vectors) if kind.embedded else None
    return FieldRow(kind=number, text=text, words=words, name=name, vector=vector), left_out
