"""The file of an evaluation set: questions with the records to find, floors, and what they were measured with.

A set is a calibration of one index: the floors mean something only for the model, the profile and the ranking that they
were measured with. So the file names them, and an evaluation of a build that differs is refused.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from reprlib import repr as shown
from typing import TYPE_CHECKING
from typing import cast

from .addresses import without_address
from .catalog import Embedding
from .decoding import read_choice
from .decoding import read_list
from .decoding import read_object
from .decoding import read_values
from .decoding import read_written_json
from .embeddings import SIMILARITIES
from .embeddings import Similarity
from .errors import EvaluationSetError
from .searching import MAX_QUERY_LENGTH
from .store import RecordId
from .words import is_blank
from .words import is_storable

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Mapping

__all__ = [
    'EvaluationSet',
    'Floor',
    'Judgment',
    'Questions',
    'load_questions',
    'load_set',
    'read_questions',
    'read_set',
]

FORMAT = 1


@dataclass(frozen=True, slots=True, kw_only=True)
class Judgment:
    """A question and the records that answer it. It counts as answered at the rank of the first of them."""

    query: str
    category: str
    expected: tuple[RecordId, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class Floor:
    """The least that a mode has to reach."""

    hit_at_5: float
    mrr_at_10: float


@dataclass(frozen=True, slots=True, kw_only=True)
class EvaluationSet:
    """A set as ``read_set`` gives it. Only that function checks a set completely, so do not make one yourself.

    ``releases`` holds for each source the versions that it was measured for, or None for any. ``profile`` is the digest
    of the profile and ``ranking`` the identity of the ranking. ``digest`` is the SHA-256 of the file. A set that is
    ``test_only`` measures every build and admits no production build.
    """

    version: str
    digest: str
    test_only: bool
    releases: Mapping[str, tuple[str, ...] | None]
    model: Embedding
    profile: str
    ranking: str
    vector: Floor
    hybrid: Floor
    judgments: tuple[Judgment, ...]
    lexical: Floor | None = None

    def __post_init__(self) -> None:
        # Also for a set that code made or changed: what is unknown on both sides would count as equal.
        if self.model.revision is None:
            raise EvaluationSetError('model.revision must be a text that is not blank')
        _require_lexical_floor(self.ranking, self.lexical)
        if not self.test_only:
            _require_above_0(self.vector, 'floors.vector')
            _require_above_0(self.hybrid, 'floors.hybrid')
            if self.lexical is not None:
                _require_above_0(self.lexical, 'floors.lexical')


@dataclass(frozen=True, slots=True, kw_only=True)
class Questions:
    """Questions with the records to find, for a comparison. They hold no floors and are bound to no build.

    Only ``read_questions`` checks them completely, so do not make them yourself.
    """

    version: str
    digest: str
    judgments: tuple[Judgment, ...]


def _require_above_0(floor: Floor, name: str) -> None:
    for part, least in (('hit_at_5', floor.hit_at_5), ('mrr_at_10', floor.mrr_at_10)):
        if least <= 0:
            raise EvaluationSetError(f'{name}.{part} must be above 0, or the set must be test_only')


def _require_lexical_floor(ranking: str, floor: Floor | None) -> None:
    english = _has_english_plurals(ranking)
    if english and floor is None:
        raise EvaluationSetError('floors.lexical is required with ranking.plurals = english_v1')
    if not english and floor is not None:
        raise EvaluationSetError('floors.lexical is only allowed with ranking.plurals = english_v1')


def _has_english_plurals(ranking: str) -> bool:
    try:
        parts = read_object(cast('object', json.loads(ranking)))
    except (TypeError, ValueError):
        raise EvaluationSetError('ranking must be a JSON object') from None
    return parts.get('plurals') == 'english_v1'


def load_set(path: Path) -> EvaluationSet:
    """Read a set from its file. An ``OSError`` if the file cannot be read."""
    with without_address(path):
        content = Path(path).read_bytes()
    return read_set(content)


def read_set(content: bytes) -> EvaluationSet:
    """Read a set from the bytes of its file, or raise ``EvaluationSetError``.

    Every key is needed and no other is allowed, none twice. The lexical floor is needed only for English plurals.
    Refused are also: a wrong type; blank texts; a query that
    is longer than a search allows, or the same as another one without the blanks around both; no query, or one without
    an expected record; an expected record twice in one query, of a source that ``releases`` does not name, or without a
    source if there are several; a floor outside of 0 to 1, or of 0 in a set that is not ``test_only``, because such a
    floor lets everything pass; a model without a revision; and a ranking that is not an object of texts and numbers.
    """
    document = _document(content)
    version, test_only, releases, model, profile, ranking, floors, queries = _version_1(document)
    accepted = _releases(releases)
    extra = ('lexical',) if 'lexical' in _object(floors, 'floors') else ()
    vector, hybrid, *lexical = _part(floors, 'floors', 'vector', 'hybrid', *extra)
    return EvaluationSet(
        version=_text(version, 'version'),
        digest=hashlib.sha256(content).hexdigest(),
        test_only=_flag(test_only, 'test_only'),
        releases=accepted,
        model=_model(model),
        profile=_text(profile, 'profile'),
        ranking=_ranking(ranking),
        vector=_floor(vector, 'floors.vector'),
        hybrid=_floor(hybrid, 'floors.hybrid'),
        judgments=_judgments(queries, set(accepted)),
        lexical=_floor(lexical[0], 'floors.lexical') if lexical else None,
    )


def load_questions(path: Path) -> Questions:
    """Read questions from their file. An ``OSError`` if the file cannot be read."""
    with without_address(path):
        content = Path(path).read_bytes()
    return read_questions(content)


def read_questions(content: bytes) -> Questions:
    """Read questions from the bytes of their file, or raise ``EvaluationSetError``.

    The file has exactly the keys ``format``, ``version``, ``sources`` and ``queries``. The queries are those of an
    evaluation set, and ``sources`` lists the sources of their records.
    """
    version, sources, queries = _of_format_1(_document(content), 'version', 'sources', 'queries')
    named = tuple(_text(source, 'A name in sources') for source in _entries(sources, 'sources'))
    if len(set(named)) != len(named):
        raise EvaluationSetError('sources names a source twice')
    return Questions(
        version=_text(version, 'version'),
        digest=hashlib.sha256(content).hexdigest(),
        judgments=_judgments(queries, set(named)),
    )


def _document(content: bytes) -> object:
    try:
        return read_written_json(content.decode())
    except (ValueError, RecursionError) as error:
        raise EvaluationSetError(f'The file is not JSON in UTF-8 without repeated keys: {error}') from error


def _version_1(document: object) -> list[object]:
    return _of_format_1(
        document,
        'version',
        'test_only',
        'releases',
        'model',
        'profile',
        'ranking',
        'floors',
        'queries',
    )


def _of_format_1(document: object, *keys: str) -> list[object]:
    number, *parts = _part(document, 'The set', 'format', *keys)
    if type(number) is not int or number != FORMAT:
        raise EvaluationSetError(f'The set has the format {shown(number)}; this version of the package reads {FORMAT}')
    return parts


def _part(value: object, name: str, *keys: str) -> list[object]:
    try:
        return read_values(value, *keys)
    except (TypeError, ValueError):
        raise EvaluationSetError(f'{name} needs exactly the keys {", ".join(keys)}') from None


def _object(value: object, name: str) -> dict[str, object]:
    try:
        return read_object(value)
    except TypeError:
        raise EvaluationSetError(f'{name} must be an object') from None


def _entries(value: object, name: str) -> list[object]:
    try:
        entries = read_list(value)
    except TypeError:
        entries = []
    if not entries:
        raise EvaluationSetError(f'{name} must be a list that is not empty')
    return entries


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or not is_storable(value):
        raise EvaluationSetError(f'{name} must be a text that is not blank')
    return value


def _flag(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise EvaluationSetError(f'{name} must be true or false')
    return value


def _releases(value: object) -> dict[str, tuple[str, ...] | None]:
    releases = _object(value, 'releases')
    if not releases:
        raise EvaluationSetError('releases must name a source')
    return {
        _text(source, 'A source'): None if versions is None else _versions(versions, f'releases.{source}')
        for source, versions in releases.items()
    }


def _versions(value: object, name: str) -> tuple[str, ...]:
    return tuple(_text(version, name) for version in _entries(value, name))


def _model(value: object) -> Embedding:
    provider, model, revision, dimensions, similarity = _part(
        value, 'model', 'provider', 'model', 'revision', 'dimensions', 'similarity'
    )
    if type(dimensions) is not int or dimensions < 1:
        raise EvaluationSetError('model.dimensions must be a positive whole number')
    return Embedding(
        provider=_text(provider, 'model.provider'),
        model=_text(model, 'model.model'),
        revision=_text(revision, 'model.revision'),
        dimensions=dimensions,
        similarity=_similarity(similarity),
    )


def _similarity(value: object) -> Similarity:
    try:
        return read_choice(value, SIMILARITIES)
    except ValueError:
        raise EvaluationSetError(f'model.similarity must be one of: {", ".join(SIMILARITIES)}') from None


def _ranking(value: object) -> str:
    parts = _object(value, 'ranking')
    for name, part in parts.items():
        _require_ranking_part(name, part)
    return json.dumps(parts, sort_keys=True, separators=(',', ':'))


def _require_ranking_part(name: str, part: object) -> None:
    if name == 'preferred_name_first':
        if part is not True:
            raise EvaluationSetError('ranking.preferred_name_first must be true if present')
    elif isinstance(part, bool) or not isinstance(part, str | int | float):
        raise EvaluationSetError(f'ranking.{name} must be a text or a number')


def _floor(value: object, name: str) -> Floor:
    hit, rank = _part(value, name, 'hit_at_5', 'mrr_at_10')
    return Floor(hit_at_5=_fraction(hit, f'{name}.hit_at_5'), mrr_at_10=_fraction(rank, f'{name}.mrr_at_10'))


def _fraction(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= 1:
        raise EvaluationSetError(f'{name} must be a number from 0 to 1')
    return float(value)


def _judgments(value: object, sources: Collection[str]) -> tuple[Judgment, ...]:
    judgments = tuple(
        _judgment(query, f'queries[{number}]', sources) for number, query in enumerate(_entries(value, 'queries'))
    )
    [(repeated, times)] = Counter(judgment.query.strip() for judgment in judgments).most_common(1)
    if times > 1:
        raise EvaluationSetError(f'queries holds the query {repeated!r} twice')
    return judgments


def _query(value: object, name: str) -> str:
    text = _text(value, name)
    if is_blank(text):  # which a search refuses
        raise EvaluationSetError(f'{name} must be a text that is not blank')
    if len(text.strip()) > MAX_QUERY_LENGTH:
        raise EvaluationSetError(f'{name} has more than {MAX_QUERY_LENGTH} characters')
    return text


def _judgment(value: object, name: str, sources: Collection[str]) -> Judgment:
    query, category, expected = _part(value, name, 'query', 'category', 'expected')
    text = _query(query, f'{name}.query')
    records = tuple(_record(record, f'{name}.expected', sources) for record in _entries(expected, f'{name}.expected'))
    if len(set(records)) != len(records):
        raise EvaluationSetError(f'{name}.expected holds one record twice')
    return Judgment(query=text, category=_text(category, f'{name}.category'), expected=records)


def _record(value: object, name: str, sources: Collection[str]) -> RecordId:
    if isinstance(value, str):
        if len(sources) > 1:
            raise EvaluationSetError(f'{name} needs a source for each record, because the set has several')
        return RecordId(_text(value, name), next(iter(sources)))
    source, key = _part(value, name, 'source', 'key')
    named = _text(source, name)
    if named not in sources:
        raise EvaluationSetError(f'{name} names a source that the file does not list')
    return RecordId(_text(key, name), named)
