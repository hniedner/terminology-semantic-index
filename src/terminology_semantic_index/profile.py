"""What a build indexes of its records: the kinds of text, the attributes, and how the texts of a source were chosen."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import asdict
from dataclasses import dataclass
import hashlib
import json
import re
from typing import SupportsIndex
from typing import cast

from .decoding import read_flag
from .decoding import read_list
from .decoding import read_object
from .decoding import read_optional
from .decoding import read_text
from .decoding import read_values
from .words import is_storable

__all__ = ['Profile', 'TextKind', 'TextPolicy', 'read_profile']

ATTRIBUTE = re.compile(r'[A-Za-z0-9_-]{1,64}')
# A store keeps the position of a kind in one signed byte.
_MOST_KINDS = 127
_FLAGS = ('required', 'single', 'embedded', 'words', 'exact')
_KINDS = 'The kinds of a profile must be a tuple of TextKind, because their order counts'


@dataclass(frozen=True, slots=True, kw_only=True)
class TextKind:
    """One kind of text and what it is used for.

    A record without a ``required`` kind is refused, and so is one with two texts of a ``single`` kind. An ``embedded``
    text gets a vector, ``words`` makes it searchable by words, and a query that equals an ``exact`` text ranks its
    record first. A kind needs at least one of these three uses.
    """

    name: str
    required: bool = False
    single: bool = False
    embedded: bool = True
    words: bool = True
    exact: bool = False

    def __post_init__(self) -> None:
        _require_name(self.name, 'kind of text')
        for flag in _FLAGS:
            if not isinstance(getattr(self, flag), bool):
                raise ValueError(f'{flag} of the kind {self.name} must be True or False')
        if not any((self.embedded, self.words, self.exact)):
            raise ValueError(f'Texts of the kind {self.name} have no use')


@dataclass(frozen=True, slots=True, kw_only=True)
class TextPolicy:
    """The name that the caller gave to the way its texts are chosen, and the digest of the configuration, if any."""

    name: str
    digest: str | None = None

    def __post_init__(self) -> None:
        _require_name(self.name, 'text policy')
        if not isinstance(cast('object', self.digest), str | None):
            raise ValueError('The digest of a text policy must be a text or None')


@dataclass(frozen=True, slots=True, kw_only=True)
class Profile:
    """The kinds of text in the order of priority, the text policy of every source, and the names of the attributes.

    ``ValueError`` if no kind is embedded, if there is no source or no kind, if a name is blank or used twice, or if the
    name of an attribute is not 1 to 64 characters out of ASCII letters, digits, ``-`` and ``_``.
    """

    kinds: tuple[TextKind, ...]
    policies: Mapping[str, TextPolicy]
    attributes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # Copies in the types that a stored profile has, so that an equal one is equal.
        object.__setattr__(
            self, 'attributes', _ordered(self.attributes, 'The attributes of a profile must be a tuple of names')
        )
        object.__setattr__(self, 'kinds', _ordered(self.kinds, _KINDS))
        object.__setattr__(self, 'policies', _own_policies(self.policies))
        _require_only_kinds(self.kinds)
        _require_kinds(self.kinds)
        if not self.policies:
            raise ValueError('A profile needs a text policy for each source')
        for source in self.policies:
            _require_name(source, 'source')
        if not all(map(_is_attribute, self.attributes)):
            raise ValueError('The name of an attribute has 1 to 64 ASCII letters, digits, "-" and "_"')
        _require_different(self.attributes, 'attribute')

    @property
    def digest(self) -> str:
        """The identity of the profile: SHA-256 in hexadecimal digits. The order of the kinds counts."""
        document = json.dumps(asdict(self), sort_keys=True, separators=(',', ':'))
        return hashlib.sha256(document.encode()).hexdigest()


def _own_policies(given: object) -> dict[str, TextPolicy]:
    policies = dict(cast('Mapping[str, object]', given)) if isinstance(given, Mapping) else {'': None}
    if not all(isinstance(policy, TextPolicy) for policy in policies.values()):
        raise ValueError('The policies of a profile must be a mapping of sources to a TextPolicy')
    return cast('dict[str, TextPolicy]', policies)


def has_kind(profile: Profile, number: object) -> bool:
    """Whether a stored number is the place of a kind. A changed table can hold a text there."""
    return isinstance(number, SupportsIndex) and 0 <= int(number) < len(profile.kinds)


def _is_attribute(name: object) -> bool:
    return isinstance(name, str) and ATTRIBUTE.fullmatch(name) is not None


def iterator_of(value: object) -> Iterator[object] | None:
    """What Python goes through, or None. Use only this one, because some hand out what they hold only once.

    ``Iterable`` does not count a collection that has positions only.
    """
    try:
        return iter(cast('Iterable[object]', value))
    except TypeError:
        return None


def _ordered(given: object, message: str) -> tuple[object, ...]:
    """A text is a sequence of its characters, as far as the type goes. A set has another order in each process."""
    found = None if isinstance(given, str | set | frozenset) else iterator_of(given)
    if found is None:
        raise ValueError(message)
    return tuple(found)


def _require_name(name: str, what: str) -> None:
    if not isinstance(cast('object', name), str) or not name.strip() or not is_storable(name):
        raise ValueError(f'A {what} needs a name without a NUL character or a lone surrogate')


def _require_only_kinds(kinds: Sequence[object]) -> None:
    if not all(isinstance(kind, TextKind) for kind in kinds):
        raise ValueError(_KINDS)


def _require_kinds(kinds: Sequence[TextKind]) -> None:
    if len(kinds) > _MOST_KINDS:
        raise ValueError(f'A profile has at most {_MOST_KINDS} kinds of text')
    _require_different([kind.name for kind in kinds], 'kind of text')
    if not any(kind.embedded for kind in kinds):
        raise ValueError('A profile needs a kind of text that is embedded')


def _require_different(names: Sequence[str], what: str) -> None:
    if len(set(names)) != len(names):
        raise ValueError(f'Each {what} needs another name')


def read_profile(value: object) -> Profile:
    """A profile from the JSON of ``asdict``. A damaged one raises ``TypeError`` or ``ValueError``."""
    kinds, policies, attributes = read_values(value, 'kinds', 'policies', 'attributes')
    return Profile(
        kinds=tuple(_read_kind(kind) for kind in read_list(kinds)),
        policies={source: _read_policy(policy) for source, policy in read_object(policies).items()},
        attributes=tuple(read_text(name) for name in read_list(attributes)),
    )


def _read_kind(value: object) -> TextKind:
    name, *flags = read_values(value, 'name', 'required', 'single', 'embedded', 'words', 'exact')
    required, single, embedded, words, exact = map(read_flag, flags)
    return TextKind(name=read_text(name), required=required, single=single, embedded=embedded, words=words, exact=exact)


def _read_policy(value: object) -> TextPolicy:
    name, digest = read_values(value, 'name', 'digest')
    return TextPolicy(name=read_text(name), digest=read_optional(read_text, digest))
