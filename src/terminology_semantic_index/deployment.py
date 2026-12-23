"""The file that describes a deployment for the command: sources, store, ranking, and functions of the operator."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from importlib import import_module
import re
from typing import TYPE_CHECKING
from typing import cast
from typing import override

from .embeddings import EmbeddingProvider
from .engine import SemanticIndex
from .errors import ConfigurationError
from .errors import IndexStorageError
from .errors import SemanticIndexError
from .evaluation_sets import load_set
from .fusion import Ranking
from .postgres_connection import is_from_driver
from .postgres_store import PostgresStore
from .sources import load_source
from .sqlite_store import SqliteStore
from .tables import read_format_1
from .tables import read_table
from .tables import text_of

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence
    import pathlib

    from .embeddings import Similarity
    from .evaluation_sets import EvaluationSet
    from .postgres_connection import Connection
    from .reading import Request
    from .reading import Source
    from .store import Store

__all__ = ['Deployment', 'OperatorFunctionError', 'load_deployment']

_FUNCTION = re.compile(r'[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*', re.ASCII)


class OperatorFunctionError(SemanticIndexError):
    """A function that the deployment file names cannot be imported, failed, or returned something else."""

    code: str = 'operator_function'


@dataclass(frozen=True, slots=True, kw_only=True)
class Deployment:
    """A deployment. Its functions are imported when a step needs them, not when the file is read."""

    store: Callable[[], Store]
    ranking: Ranking
    keep: int
    sources: tuple[pathlib.Path, ...]
    evaluation: pathlib.Path | None
    provider: str | None
    request: str | None

    def open(self, on_event: Callable[[str, dict[str, object]], None], *, with_provider: bool) -> SemanticIndex:
        """The index. ``with_provider`` loads the model, if the file names one."""
        provider = _provider(self.provider) if with_provider and self.provider else None
        return SemanticIndex(self.store(), provider, ranking=self.ranking, on_event=on_event)

    def read_sources(self) -> list[Source]:
        if not self.sources:
            raise ConfigurationError('sources names no file, and this step needs one')
        return [_read(path, load_source) for path in self.sources]

    def read_evaluation_set(self) -> EvaluationSet:
        if self.evaluation is None:
            raise ConfigurationError('evaluation is missing, and this step needs it')
        return _read(self.evaluation, load_set)

    def load_request(self) -> Request:
        if self.request is None:
            raise ConfigurationError('request is missing, and a source without a file of records needs it')
        name, request = self.request, cast('Request', _made(self.request))

        def ask(address: str) -> bytes:
            answer = cast('object', request(address))
            if not isinstance(answer, bytes):
                raise TypeError('it returned no bytes')
            return answer

        return _guarded(name, ask)


def _read[Content](path: pathlib.Path, read: Callable[[pathlib.Path], Content]) -> Content:
    try:
        return read(path)
    except OSError as error:
        raise ConfigurationError(f'{path} cannot be read: {error.strerror}') from error
    except SemanticIndexError as error:
        raise ConfigurationError(f'{path}: {error}') from error


# Functions of the operator


def _made(name: str, *, connects: bool = False) -> object:
    """What the function returns."""
    module, _, function = name.partition(':')

    def load() -> object:
        return cast('Callable[[], object]', getattr(import_module(module), function))()

    return _guarded(name, load, connects=connects)()


def _failed(name: str, error: BaseException, *, connects: bool = False) -> OperatorFunctionError:
    reason = type(error).__name__ if connects else f'{type(error).__name__}: {error}'
    return OperatorFunctionError(f'{name} failed with {reason}')


def _guarded[**Given, Result](
    name: str, function: Callable[Given, Result], *, connects: bool = False
) -> Callable[Given, Result]:
    """The function, whose errors say which one it is.

    The text of an error is left out if the function ``connects``, because it can hold a password, and an error of the
    driver is one of the store.
    """

    def call(*args: Given.args, **kwargs: Given.kwargs) -> Result:
        try:
            return function(*args, **kwargs)
        except SemanticIndexError:
            raise
        except (Exception, SystemExit) as error:
            if connects and is_from_driver(error):
                raise IndexStorageError(f'{name} got no connection: {type(error).__name__}') from None
            raise _failed(name, error, connects=connects) from (None if connects else error)

    return call


class _Provider(EmbeddingProvider):
    """The provider of the operator. Its identity is taken again after each call, because the index compares it."""

    def __init__(self, name: str, inner: EmbeddingProvider) -> None:
        self._name: str = name
        self._inner: EmbeddingProvider = inner
        _guarded(name, self._identify)()

    def _identify(self) -> None:
        self.name: str = self._inner.name
        self.model: str = self._inner.model
        self.revision: str | None = self._inner.revision
        self.similarity: Similarity = self._inner.similarity

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        def call() -> Sequence[Sequence[float]]:
            vectors = list(self._inner.embed(texts))  # a generator would run after this call
            self._identify()
            return vectors

        return _guarded(self._name, call)()

    @override
    def embed_query(self, text: str) -> Sequence[float]:
        def call() -> Sequence[float]:
            vector = self._inner.embed_query(text)
            self._identify()
            return vector

        return _guarded(self._name, call)()


def _provider(name: str) -> EmbeddingProvider:
    made = _made(name)
    if not isinstance(made, EmbeddingProvider):
        raise OperatorFunctionError(f'{name} returned no embedding provider')
    return _Provider(name, made)


# The file


def load_deployment(path: pathlib.Path) -> Deployment:
    """Read a deployment file. ``ConfigurationError`` names the key at fault. Paths in it are relative to it."""
    return _read(path, lambda file: _deployment(file.read_bytes(), file.absolute().parent))


def _deployment(content: bytes, folder: pathlib.Path) -> Deployment:
    table = read_format_1(
        content, needed=('store',), optional=('sources', 'evaluation', 'provider', 'request', 'keep', 'ranking')
    )
    store = read_table(table['store'], 'store.', needed=('kind',), optional=('path', 'schema', 'connection'))
    provider, request = _function(table, 'provider'), _function(table, 'request')
    connection = _function(store, 'connection', 'store.')
    _require_own_module(provider, (request, connection))
    evaluation = _optional_text(table, 'evaluation')
    return Deployment(
        store=_store(store, connection, folder),
        ranking=_ranking(table.get('ranking')),
        keep=_keep(table.get('keep', 1)),
        sources=tuple(folder / name for name in _names(table.get('sources', []))),
        evaluation=None if evaluation is None else folder / evaluation,
        provider=provider,
        request=request,
    )


def _optional_text(table: Mapping[str, object], key: str, name: str = '') -> str | None:
    return text_of(table, key, name) if key in table else None


def _function(table: Mapping[str, object], key: str, name: str = '') -> str | None:
    function = _optional_text(table, key, name)
    if function is not None and not _FUNCTION.fullmatch(function):
        raise ConfigurationError(f'{name}{key} must name a function, as in package.module:function')
    return function


def _require_own_module(provider: str | None, others: Iterable[str | None]) -> None:
    """Else a step that needs no model would load it with the other function."""
    if provider and any(other and other.partition(':')[0] == provider.partition(':')[0] for other in others):
        raise ConfigurationError('provider needs a module of its own, without another function that the file names')


def _names(value: object) -> list[str]:
    names = cast('list[object]', value) if isinstance(value, list) else [None]
    if not all(isinstance(name, str) and name.strip() for name in names):
        raise ConfigurationError('sources must be a list of paths')
    return cast('list[str]', names)


def _keep(value: object) -> int:
    if type(value) is not int or value < 1:
        raise ConfigurationError('keep must be a positive whole number')
    return value


def _ranking(value: object) -> Ranking:
    if value is None:
        return Ranking()
    weights = read_table(value, 'ranking.', needed=('lexical_weight', 'vector_weight'))
    if not all(type(weight) in {int, float} for weight in weights.values()):
        raise ConfigurationError('ranking needs numbers')
    try:
        return Ranking(**cast('dict[str, float]', weights))
    except ValueError as error:
        raise ConfigurationError(f'ranking: {error}') from error


def _store(table: Mapping[str, object], connection: str | None, folder: pathlib.Path) -> Callable[[], Store]:
    kind = text_of(table, 'kind', 'store.')
    if kind == 'sqlite':
        [path] = _exactly(table, 'path')
        return partial(SqliteStore, folder / path)
    if kind == 'postgresql' and connection is not None:
        schema, _ = _exactly(table, 'schema', 'connection')
        return _postgres(connection, schema)
    raise ConfigurationError('store.kind must be sqlite, or postgresql with a connection')


def _exactly(table: Mapping[str, object], *keys: str) -> list[str]:
    """The texts of a kind of store, which has no other keys."""
    settings = read_table(dict(table), 'store.', needed=('kind', *keys))
    return [text_of(settings, key, 'store.') for key in keys]


def _postgres(connection: str, schema: str) -> Callable[[], Store]:
    try:
        _ = PostgresStore(partial(_checked_connection, _none), schema)
    except ValueError as error:
        raise ConfigurationError(f'store.schema: {error}') from error
    return partial(_postgres_store, connection, schema)


def _none() -> None:
    """In place of the function of the operator, which is not loaded to read the file."""


def _postgres_store(connection: str, schema: str) -> Store:
    make = cast('Callable[[], object]', _made(connection, connects=True))
    return PostgresStore(_guarded(connection, partial(_checked_connection, make), connects=True), schema)


def _checked_connection(make: Callable[[], object]) -> Connection:
    made = make()
    if not hasattr(made, 'cursor'):
        raise TypeError
    return cast('Connection', made)
