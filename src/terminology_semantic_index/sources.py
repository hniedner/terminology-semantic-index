"""The file that describes a source: where the key, the texts and the attributes are in a raw record, and its pages."""

from __future__ import annotations

from dataclasses import asdict
from dataclasses import fields
import hashlib
import json
import pathlib
import re
from typing import TYPE_CHECKING
from typing import cast
from urllib.parse import urlsplit

from .addresses import without_address
from .errors import ConfigurationError
from .paths import Path
from .paths import read_path
from .profile import ATTRIBUTE
from .profile import Profile
from .profile import TextKind
from .profile import TextPolicy
from .raw_records import Layout
from .reading import Pages
from .reading import Releases
from .reading import Source
from .tables import entries_of
from .tables import read_format_1
from .tables import read_table
from .tables import text_of

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence

__all__ = ['Source', 'load_source', 'profile_of', 'read_source']

# Far more records than a source gives in one answer.
_LARGEST_PAGE = 1_000_000
_FLAGS = tuple(field.name for field in fields(TextKind) if field.name != 'name')


def profile_of(sources: Sequence[Source]) -> Profile:
    """The profile of a collection with these sources, which need the same kinds of text and the same attributes.

    The attributes are sorted, because their order in the files has no meaning.
    """
    if not sources:
        raise ConfigurationError('A collection needs a source')
    policies = {source.name: source.policy for source in sources}
    if len(policies) != len(sources):
        raise ConfigurationError('Two files describe the same source')
    first, *others = sources
    for other in others:
        _require_same_use(first, other)
    return Profile(kinds=first.kinds, policies=policies, attributes=tuple(sorted(first.attributes)))


def _require_same_use(one: Source, other: Source) -> None:
    if (one.kinds, sorted(one.attributes)) != (other.kinds, sorted(other.attributes)):
        raise ConfigurationError(
            f'The sources {one.name!r} and {other.name!r} need the same kinds of text in the same order, with the same '
            'flags, and the same attributes'
        )


def load_source(path: pathlib.Path) -> Source:
    """Read the file of a source. An ``OSError`` if it cannot be read."""
    with without_address(path):
        content = pathlib.Path(path).read_bytes()
    return read_source(content)


def read_source(content: bytes) -> Source:
    """Read the TOML of a source, or raise ``ConfigurationError``, which names the key at fault."""
    table = read_format_1(
        content,
        needed=('source', 'key', 'text_policy', 'text'),
        optional=('key_pattern', 'attributes', 'must_equal', 'release', 'pages'),
    )
    texts = _kinds(table['text'])
    attributes = _attributes(table.get('attributes', {}))
    source, release = _must_equal(table.get('must_equal'))
    releases, pages = _releases(table.get('release')), _pages(table.get('pages'))
    _require_one_release(releases, pages, release)
    name = text_of(table, 'source')
    policy = TextPolicy(name=text_of(table, 'text_policy'), digest=_digest(texts, attributes))
    profile = _profile(tuple(kind for kind, _ in texts), name, policy, tuple(attributes))
    return Source(
        name=name,
        kinds=profile.kinds,
        policy=policy,
        attributes=profile.attributes,
        layout=Layout(
            key=_path(table, 'key'),
            key_pattern=_pattern(table),
            texts=texts,
            attributes=attributes,
            source=source,
            release=release,
        ),
        releases=releases,
        pages=pages,
    )


def _profile(kinds: tuple[TextKind, ...], name: str, policy: TextPolicy, attributes: tuple[str, ...]) -> Profile:
    try:
        return Profile(kinds=kinds, policies={name: policy}, attributes=attributes)
    except ValueError as error:
        raise ConfigurationError(str(error)) from error


def _digest(texts: Iterable[tuple[TextKind, Path]], attributes: Mapping[str, Path]) -> str:
    document = {
        'text': [asdict(kind) | {'path': path.text} for kind, path in texts],
        'attributes': {name: path.text for name, path in attributes.items()},
    }
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _path(table: Mapping[str, object], key: str, name: str = '') -> Path:
    path = read_path(text_of(table, key, name))
    if path is None:
        raise ConfigurationError(f'{name}{key} must be a path: keys joined by dots, one of them with [] or [key=text]')
    return path


def _pattern(table: Mapping[str, object]) -> re.Pattern[str] | None:
    if 'key_pattern' not in table:
        return None
    try:
        return re.compile(text_of(table, 'key_pattern'))
    except (re.error, OverflowError, RecursionError) as error:
        raise ConfigurationError(f'key_pattern is not a regular expression: {error}') from error


def _kinds(value: object) -> tuple[tuple[TextKind, Path], ...]:
    if not isinstance(value, list) or not value:
        raise ConfigurationError('text must be a list of tables, each written as [[text]]')
    texts: dict[str, tuple[TextKind, Path]] = {}
    for number, entry in enumerate(cast('list[object]', value)):
        kind, path = _kind(entry, f'text[{number}].')
        if kind.name in texts:
            raise ConfigurationError(f'text[{number}].kind is that of another text')
        texts[kind.name] = kind, path
    return tuple(texts.values())


def _kind(value: object, name: str) -> tuple[TextKind, Path]:
    table = read_table(value, name, needed=('kind', 'path'), optional=_FLAGS)
    flags = {flag: _flag(table[flag], f'{name}{flag}') for flag in _FLAGS if flag in table}
    label = text_of(table, 'kind', name)
    try:
        kind = TextKind(name=label, **flags)
    except ValueError as error:
        raise ConfigurationError(f'{name}kind: {error}') from error
    return kind, _path(table, 'path', name)


def _flag(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigurationError(f'{name} must be true or false')
    return value


def _attributes(value: object) -> dict[str, Path]:
    table = entries_of(value, 'attributes.')
    for key in table:
        if not ATTRIBUTE.fullmatch(key):
            raise ConfigurationError(f'attributes.{key} needs a name of 1 to 64 ASCII letters, digits, "-" and "_"')
    return {key: _path(table, key, 'attributes.') for key in table}


def _must_equal(value: object) -> tuple[Path | None, Path | None]:
    """The paths to the source and to the release."""
    if value is None:
        return None, None
    table = read_table(value, 'must_equal.', needed=(), optional=('source', 'release'))
    if not table:
        raise ConfigurationError('must_equal needs source or release')
    return _optional_path(table, 'source', 'must_equal.'), _optional_path(table, 'release', 'must_equal.')


def _optional_path(table: Mapping[str, object], key: str, name: str) -> Path | None:
    return _path(table, key, name) if key in table else None


def _require_one_release(releases: Releases | None, pages: Pages | None, release: Path | None) -> None:
    if pages is None:
        if releases is not None:
            raise ConfigurationError('release needs pages, which are read of it')
    elif release is None and '{release}' not in pages.address:
        raise ConfigurationError('pages.address needs {release}, or must_equal.release, to keep the releases apart')


def _releases(value: object) -> Releases | None:
    if value is None:
        return None
    table = read_table(value, 'release.', needed=('address', 'version'), optional=('date',))
    return Releases(
        address=_address(table, 'release.'),
        version=_path(table, 'version', 'release.'),
        date=_optional_path(table, 'date', 'release.'),
    )


def _pages(value: object) -> Pages | None:
    if value is None:
        return None
    table = read_table(value, 'pages.', needed=('address', 'size', 'total', 'records'))
    size = table['size']
    if type(size) is not int or not 1 <= size <= _LARGEST_PAGE:
        raise ConfigurationError(f'pages.size must be a whole number from 1 to {_LARGEST_PAGE}')
    return Pages(
        address=_address(table, 'pages.'),
        size=size,
        total=_path(table, 'total', 'pages.'),
        records=_path(table, 'records', 'pages.'),
    )


def _address(table: Mapping[str, object], name: str) -> str:
    address = text_of(table, 'address', name)
    if not _is_safe(address):
        raise ConfigurationError(
            f'{name}address must be an https address without a user name, password, fragment or '
            'blank, and with the whole host'
        )
    return address


def _is_plain(address: str) -> bool:
    """``urlsplit`` leaves line breaks out in silence, and they would go on to ``fetch``."""
    return address.isprintable() and not set(address) & {' ', '#'}


def _is_safe(address: str) -> bool:
    try:
        parts = urlsplit(address)
        _ = parts.port  # a wrong one raises
        # With a brace, the source could choose the server.
        names_server = bool(parts.hostname) and not set(parts.netloc) & {'@', '{', '}'}
        return parts.scheme == 'https' and names_server and _is_plain(address)
    except ValueError:
        return False
