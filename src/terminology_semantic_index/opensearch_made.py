"""Whether an index is kept as the store asked for it.

A template of an operator can add to the mapping and the settings of a new index, and both can be changed later. That
can make answers wrong without an error. A new index is refused for every difference, so no harmful one must be known.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import chain
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast
from typing import override

from .errors import IndexCapabilityError

if TYPE_CHECKING:
    from collections.abc import Iterator

    from .opensearch_requests import Json

__all__ = ['require_as_sent', 'require_kept', 'require_settings']

# Settings that only say what an index is, where and how its copies are kept, and what is logged. With a dot at the end
# all that begin so. No answer depends on them.
_FREE = (
    'uuid',
    'creation_date',
    'provided_name',
    'version.',
    'number_of_replicas',
    'auto_expand_replicas',
    'routing.allocation.',
    'unassigned.node_left.',
    'priority',
    'hidden',
    'refresh_interval',
    'codec',
    'codec.',
    'merge.',
    'translog.',
    'requests.cache.enable',
    'search.slowlog.',
    'indexing.slowlog.',
)
# What somebody can add to the mapping of a finished build so that a search by words finds or scores differently.
_CHANGES_SEARCH = {'search_analyzer', 'norms', 'boost'}


class _Missing:
    """In place of a value that is not there. A text could be the value of somebody."""

    @override
    def __repr__(self) -> str:
        return 'nothing'


_MISSING = _Missing()


class _Difference(NamedTuple):
    where: tuple[str, ...]
    sent: object
    found: object


def require_as_sent(name: str, mapping: Json, made: Json) -> None:
    """For a new index: nothing is missing, changed or added."""
    _refuse(name, next(_differences({'_meta': {}, **mapping}, _comparable(made, mapping)), None))


def require_kept(name: str, mapping: Json, made: Json) -> None:
    """For a finished build that was compared when it was made: what a newer server or a hand adds changes no answer."""
    differences = _differences({'_meta': {}, **mapping}, _comparable(made, mapping))
    _refuse(name, next((each for each in differences if not _is_harmless(each)), None))


def require_settings(name: str, sent: Json, shown: Json, *, may_have_more: bool = False) -> None:
    own, given = dict(_flat(sent)), cast('Json', shown.get('settings', {}))
    changed = _changed_settings(own, {**cast('Json', shown.get('defaults', {})), **given})
    _refuse(name, next(chain(changed, () if may_have_more else _added_settings(own, given)), None))


def _changed_settings(own: Json, found: Json) -> Iterator[_Difference]:
    """The server gives a value as a text. One that was not set, as in an older build, has its default."""
    for setting, value in own.items():
        shown = found.get(setting, _MISSING)
        if _text(shown) != _text(value) and not (_is_limit(setting) and _is_at_least(shown, value)):
            yield _Difference((setting,), value, shown)


def _is_limit(setting: str) -> bool:
    """No answer depends on it. A request that needs more is refused, so a higher one is as good."""
    return setting.startswith('index.max_') or setting.endswith('.limit')


def _is_at_least(shown: object, value: object) -> bool:
    text = str(shown)
    return text.isdecimal() and int(text) >= cast('int', value)


def _added_settings(own: Json, given: Json) -> Iterator[_Difference]:
    for setting in sorted({*given} - {*own}):
        if not _is_free(setting.removeprefix('index.')):
            yield _Difference((setting,), _MISSING, given[setting])


def _refuse(name: str, difference: _Difference | None) -> None:
    if difference is not None:
        where, sent, found = difference
        way = '.'.join(where)
        asked = (
            f'needs at least {_shown(sent)}. Requests could fail, but no answer was wrong: setting it back is enough'
            if _is_limit(way) and sent is not _MISSING
            else f'set {_shown(sent)}. Answers could be wrong'
        )
        raise IndexCapabilityError(
            f'The index {name} is not as the store makes it: {way} is {_shown(found)}, and the store {asked}. '
            'A template of an operator can have set it, somebody can have changed it, or the server is newer than '
            'this version of the package knows'
        )


def _shown(value: object) -> str:
    text = repr(value)
    return text if len(text) <= 100 else f'{text[:100]}...'  # noqa: PLR2004 - enough to find it


def _comparable(made: Json, mapping: Json) -> Json:
    """Without what tools note beside our own words, and without the one default that OpenSearch 3 adds to a vector."""
    noted = _only(_inner(made, '_meta'), _inner(mapping, '_meta'))
    properties = _inner(made, 'properties')
    vector = _inner(properties, 'vector')
    if vector.get('doc_values') is True:
        shorter = {name: value for name, value in vector.items() if name != 'doc_values'}
        properties = {**properties, 'vector': shorter}
    return {**made, **({'properties': properties} if properties else {}), '_meta': noted}


def _inner(outer: Json, name: str) -> Json:
    inner = outer.get(name)
    return cast('Json', inner) if isinstance(inner, dict) else {}


def _only(noted: Json, own: Json) -> Json:
    return {name: value for name, value in noted.items() if name in own}


def _differences(sent: object, found: object, *way: str) -> Iterator[_Difference]:
    if isinstance(sent, Mapping) and isinstance(found, Mapping):
        ours, theirs = cast('Json', sent), cast('Json', found)
        for name in sorted({*ours, *theirs}):
            yield from _differences(ours.get(name, _MISSING), theirs.get(name, _MISSING), *way, name)
    elif sent != found:
        yield _Difference(way, sent, found)


def _is_harmless(difference: _Difference) -> bool:
    return difference.sent is _MISSING and difference.where[-1] not in _CHANGES_SEARCH


def _is_free(setting: str) -> bool:
    return any(setting.startswith(free) if free.endswith('.') else setting == free for free in _FREE)


def _text(value: object) -> object:
    return cast('list[object]', value) if isinstance(value, list) else str(value).lower()


def _flat(settings: Json, begin: str = '') -> Iterator[tuple[str, object]]:
    """``{'index': {'knn': False}, 'analysis': ...}`` as the names that the server shows: ``index.knn``."""
    for name, value in settings.items():
        way = f'{begin}.{name}' if begin else name
        if isinstance(value, Mapping):
            yield from _flat(cast('Json', value), way)
        else:
            yield way if way.startswith('index.') else f'index.{way}', value
