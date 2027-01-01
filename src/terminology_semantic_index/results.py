"""What the index gives back, as objects with named fields, so that a field can be added later."""

from __future__ import annotations

from dataclasses import dataclass
import sys
from typing import TYPE_CHECKING
from typing import Literal
from typing import cast

from .catalog import KNOWN_OF_MANIFEST
from .catalog import Manifest
from .catalog import read_manifest
from .decoding import Answer
from .decoding import read_answer
from .decoding import read_choice
from .decoding import read_list
from .decoding import read_number
from .decoding import read_object
from .decoding import read_optional
from .decoding import read_text
from .decoding import read_values
from .fusion import MODES
from .fusion import Mode

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .catalog import BuildState
    from .catalog import Report

__all__ = [
    'Activation',
    'BuildStatus',
    'Completion',
    'Completions',
    'Hit',
    'Page',
    'Readiness',
    'Record',
    'RecordSnapshot',
    'WordMatch',
]

type WordMatch = Literal['any', 'all', 'phrase', 'exact']

WORD_MATCHES: tuple[WordMatch, ...] = ('any', 'all', 'phrase', 'exact')


@dataclass(frozen=True, slots=True, kw_only=True)
class Record(Answer):
    """A record of a build, with the payload that its source supplied."""

    key: str
    source: str
    release: str
    payload: dict[str, object]

    @classmethod
    def from_dict(cls, value: object) -> Record:
        """From the data of ``to_dict``, also of a later version that added fields. ``IndexCompatibilityError``."""
        return read_answer(cls.__name__, _record, _RECORD, value)


@dataclass(frozen=True, slots=True, kw_only=True)
class Hit(Answer):
    """A ranked record. ``matched_on`` is the winning kind; opt-in ``matched_text`` is the original text."""

    record: Record
    rank: int
    score: float
    lexical: float
    vector: float
    matched_on: str
    matched_text: str | None = None

    @classmethod
    def from_dict(cls, value: object) -> Hit:
        """From the data of ``to_dict``, also of a later version that added fields. ``IndexCompatibilityError``."""
        return read_answer(cls.__name__, _hit, _HIT, value)


@dataclass(frozen=True, slots=True, kw_only=True)
class Page(Answer):
    """``total`` counts all records that match. ``window`` is how many of them can be paged, or None for all.

    In vector and hybrid mode every record that passes the filter matches. So ``total`` is no number of relevant hits,
    and is not to be shown as one. In lexical mode a record holds the required words in one text, or has the query as
    its exact name. ``word_match`` says what is required: one word, all words, the words as a phrase, or the exact name.

    ``words_not_searched`` is the number of words of the query that a search by words left out, because there were too
    many or because they are too long. In vector mode it is 0: the model gets the whole query.

    ``words_searched`` is the list sent for an opt-in English plurals search in lexical mode, or None otherwise.
    """

    hits: tuple[Hit, ...]
    total: int
    window: int | None
    words_not_searched: int
    manifest: Manifest
    words_searched: tuple[str, ...] | None = None
    word_match: WordMatch = 'any'

    @classmethod
    def from_dict(cls, value: object) -> Page:
        """From the data of ``to_dict``, also of a later version that added fields. ``IndexCompatibilityError``."""
        return read_answer(cls.__name__, _page, _PAGE, value)


@dataclass(frozen=True, slots=True, kw_only=True)
class Completion:
    """One exact-enabled text, with its record, kind and original spelling."""

    key: str
    source: str
    kind: str
    text: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Completions:
    """Suggestions and their build. ``more`` is None when the completion mode does not check it."""

    manifest: Manifest
    suggestions: tuple[Completion, ...]
    order: str = 'name_start_v1'
    more: bool | None = None
    too_short: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class RecordSnapshot(Answer):
    """A record, or None if the build does not hold it, and the build that was read."""

    manifest: Manifest
    record: Record | None

    @classmethod
    def from_dict(cls, value: object) -> RecordSnapshot:
        """From the data of ``to_dict``, also of a later version that added fields. ``IndexCompatibilityError``."""
        return read_answer(cls.__name__, _snapshot, _SNAPSHOT, value)


@dataclass(frozen=True, slots=True, kw_only=True)
class Readiness(Answer):
    """The build that serves, and the modes in which this index can search it."""

    manifest: Manifest
    modes: tuple[Mode, ...]

    @classmethod
    def from_dict(cls, value: object) -> Readiness:
        """From the data of ``to_dict``, also of a later version that added fields. ``IndexCompatibilityError``."""
        return read_answer(cls.__name__, _readiness, _READINESS, value)


@dataclass(frozen=True, slots=True, kw_only=True)
class Activation(Answer):
    """The active build, and superseded builds whose rows could not be deleted yet; the next activation tries again."""

    manifest: Manifest
    pending: tuple[str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class BuildStatus(Answer):
    """A build in the list.

    ``activation`` is the number of its last activation. ``reports`` are its latest evaluations by ranking, and
    ``evidence`` the ones that it passed and that admit it since its activation. ``admitted``
    says whether this index may serve it with its ranking. ``abandoned`` is known only for a build that is building, and
    only in some stores: whether its builder is dead.
    """

    manifest: Manifest
    state: BuildState
    active: bool
    activation: int | None
    withdrawn: bool
    admitted: bool
    reports: Mapping[str, Report]
    evidence: Mapping[str, Report]
    abandoned: bool | None


# The keys of each answer and of the objects in it.
_RECORD: Mapping[str, object] = dict.fromkeys(('key', 'source', 'release', 'payload'))
_HIT: Mapping[str, object] = {
    **dict.fromkeys(('rank', 'score', 'lexical', 'vector', 'matched_on', 'matched_text')),
    'record': _RECORD,
}
_PAGE: Mapping[str, object] = {
    **dict.fromkeys(('total', 'window', 'words_not_searched', 'words_searched', 'word_match')),
    'hits': _HIT,
    'manifest': KNOWN_OF_MANIFEST,
}
_SNAPSHOT: Mapping[str, object] = {'manifest': KNOWN_OF_MANIFEST, 'record': _RECORD}
_READINESS: Mapping[str, object] = {'manifest': KNOWN_OF_MANIFEST, 'modes': None}


def _page(value: object) -> Page:
    hits, total, window, left_out, manifest, searched, word_match = read_values(
        {'words_searched': None, 'word_match': 'any', **read_object(value)},
        'hits',
        'total',
        'window',
        'words_not_searched',
        'manifest',
        'words_searched',
        'word_match',
    )
    return Page(
        hits=tuple(_hit(hit) for hit in read_list(hits)),
        total=read_number(total),
        window=read_optional(read_number, window),
        words_not_searched=read_number(left_out),
        manifest=read_manifest(manifest),
        words_searched=None if searched is None else tuple(map(read_text, read_list(searched))),
        word_match=read_choice(word_match, WORD_MATCHES),
    )


def _hit(value: object) -> Hit:
    record, rank, score, lexical, vector, matched_on, matched_text = read_values(
        {'matched_text': None, **read_object(value)},
        'record',
        'rank',
        'score',
        'lexical',
        'vector',
        'matched_on',
        'matched_text',
    )
    return Hit(
        record=_record(record),
        rank=read_number(rank),
        score=_score(score),
        lexical=_score(lexical),
        vector=_score(vector),
        matched_on=read_text(matched_on),
        matched_text=read_optional(read_text, matched_text),
    )


def _score(value: object) -> float:
    if type(value) not in {int, float} or not abs(cast('float', value)) <= sys.float_info.max:
        raise TypeError
    return float(cast('float', value))


def _record(value: object) -> Record:
    key, source, release, payload = read_values(value, 'key', 'source', 'release', 'payload')
    return Record(
        key=read_text(key), source=read_text(source), release=read_text(release), payload=read_object(payload)
    )


def _snapshot(value: object) -> RecordSnapshot:
    manifest, record = read_values(value, 'manifest', 'record')
    return RecordSnapshot(manifest=read_manifest(manifest), record=read_optional(_record, record))


def _readiness(value: object) -> Readiness:
    manifest, modes = read_values(value, 'manifest', 'modes')
    # A later service can know a mode that this version cannot ask for. Its probe has to stay readable.
    named = [read_text(mode) for mode in read_list(modes)]
    return Readiness(
        manifest=read_manifest(manifest), modes=tuple(read_choice(mode, MODES) for mode in named if mode in MODES)
    )
