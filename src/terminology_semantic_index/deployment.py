"""The file that describes a deployment for the command: sources, store, ranking, and functions of the operator."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from importlib import import_module
from itertools import count
from itertools import islice
import re
import struct
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast
from typing import override

from .addresses import is_no_file
from .addresses import shown_path
from .addresses import without_address
from .building import embedding_of
from .building import of_one_model
from .building import require_kept_model
from .decoding import read_choice
from .embeddings import EmbeddingProvider
from .engine import SemanticIndex
from .errors import ConfigurationError
from .errors import SemanticIndexError
from .evaluation_sets import load_questions
from .evaluation_sets import load_set
from .fusion import PLURAL_RULES
from .fusion import Ranking
from .opensearch_store import OpenSearchStore
from .postgres_connection import milliseconds
from .postgres_connection import role_name
from .postgres_connection import storage_error_of
from .postgres_store import PostgresStore
from .sources import load_source
from .sqlite_store import SqliteStore
from .tables import entries_of
from .tables import read_format_1
from .tables import read_table
from .tables import text_of
from .vectors import vector_bytes

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence
    import pathlib

    from .embeddings import Similarity
    from .evaluation_sets import EvaluationSet
    from .evaluation_sets import Questions
    from .fusion import PluralRule
    from .opensearch_requests import Send
    from .postgres_connection import Connection
    from .reading import Fetch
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
    fetch: str | None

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

    @staticmethod
    def read_questions(path: pathlib.Path) -> Questions:
        return _read(path, load_questions)

    def load_fetch(self) -> Callable[[str], Fetch]:
        """What gives the function for each source by its name, so that an error says for which one it was."""
        if self.fetch is None:
            raise ConfigurationError('fetch is missing, and a source without a file of records needs it')
        named = _Named(self.fetch, 'fetch must name a function that takes an address and returns bytes')
        return partial(named.fetching, named.imported())


def _read[Content](path: pathlib.Path, read: Callable[[pathlib.Path], Content]) -> Content:
    try:
        with without_address(path):
            return read(path)
    except OSError as error:
        raise ConfigurationError(f'{shown_path(path)} cannot be read: {error.strerror}') from error
    except SemanticIndexError as error:
        raise ConfigurationError(f'{path}: {error}') from error


# Functions of the operator


class _Named(NamedTuple):
    """A function that the file names, and in words how it is called, which the details of an error repeat."""

    name: str
    contract: str

    # The wrappers take every error but that of the keyboard: a cancelled task of `asyncio` is no `Exception`.

    def load(self) -> Callable[..., object]:
        module, _, attribute = self.name.partition(':')
        function = cast('object', getattr(import_module(module), attribute))
        if not callable(function):
            raise TypeError('it is no function')
        return function

    def loaded(self) -> Callable[..., object]:
        """For a store: an ``OSError`` of the module is no failure of the store, which nobody has asked yet."""
        try:
            return self.load()
        except OSError as error:
            raise self.failed(error) from None

    def imported(self) -> Callable[..., object]:
        """The function. An error of the package has no meaning of its own while a module is imported."""
        try:
            return self.load()
        except KeyboardInterrupt:
            raise
        except BaseException as error:
            raise self.failed(error) from None

    def failed(self, error: BaseException, where: str = '', **details: object) -> OperatorFunctionError:
        return self.refused(f'{type(error).__name__}{where}', **details)

    def refused(self, reason: str, **details: object) -> OperatorFunctionError:
        return OperatorFunctionError(f'{self.name} failed with {reason}', code=None, **details, expected=self.contract)

    def guarded[**Given, Result](self, function: Callable[Given, Result]) -> Callable[Given, Result]:
        """The function, whose errors say which one it is. Those of the package keep their code and text."""

        def call(*args: Given.args, **kwargs: Given.kwargs) -> Result:
            try:
                return function(*args, **kwargs)
            except (SemanticIndexError, KeyboardInterrupt):
                raise
            except BaseException as error:
                raise self.failed(error) from None

        return call

    def fetching(self, function: Callable[..., object], source: str) -> Fetch:
        """As ``guarded``, but an error also names the request. The query of an address can hold a key."""
        numbers = count(1)

        def call(address: str) -> bytes:
            number, asked = next(numbers), address.partition('?')[0]
            try:
                return _content(function(address))
            except KeyboardInterrupt:
                raise
            except BaseException as error:
                where = f' at request {number} for the source {source}, {asked}'
                raise self.failed(error, where, source=source, address=asked, request=number) from None

        return call

    def connecting[Result](self, function: Callable[[], Result]) -> Callable[[], Result]:
        """As ``guarded``, but an error of the driver, or of the store, means that the store cannot be used."""

        def call() -> Result:
            try:
                return function()
            except (KeyboardInterrupt, OperatorFunctionError):
                raise
            except BaseException as error:
                kind = storage_error_of(error)
                if kind is not None:
                    raise kind(f'{self.name} got no connection: {type(error).__name__}') from None
                raise self.failed(error) from None

        return call

    def sending(self, function: Callable[..., object]) -> Send:
        """As ``connecting``, but an ``OSError`` passes: it means that no answer came, which the store reports."""

        def call(method: str, path: str, body: bytes | None) -> tuple[int, bytes]:
            try:
                return _answer(function(method, path, body))
            except (OSError, KeyboardInterrupt):
                raise
            except BaseException as error:
                raise self.failed(error) from None

        return call


def _content(value: object) -> bytes:
    if not isinstance(value, bytes):
        raise TypeError('it returned no bytes')
    return value


def _answer(value: object) -> tuple[int, bytes]:
    match value:
        case (int(status), bytes(content)):
            return status, content
        case _:
            raise TypeError


def _own_row(vector: Sequence[float]) -> tuple[float, ...]:
    """A checked copy, because a provider can fill one row again for each text."""
    packed = vector_bytes(vector)
    return cast('tuple[float, ...]', struct.unpack(f'<{len(packed) // 4}f', packed))


class _Provider(EmbeddingProvider):
    """The provider of the operator. Its identity is taken again after each call, because the index compares it."""

    def __init__(self, named: _Named, inner: EmbeddingProvider) -> None:
        self._named: _Named = named
        self._inner: EmbeddingProvider = inner
        named.guarded(self._identify)()

    def _identify(self) -> None:
        self.name: str = self._inner.name
        self.model: str = self._inner.model
        self.revision: str | None = self._inner.revision
        self.similarity: Similarity = self._inner.similarity
        self.longest_input: str | None = self._inner.longest_input

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        def call() -> Sequence[Sequence[float]]:
            given, before = list(texts), embedding_of(self._inner, 0)
            # Now, because a generator would run after this call, and one more, because it could have no end.
            found = islice(self._inner.embed(list(given)), len(given) + 1)
            vectors, model = of_one_model(self._inner, before, found, _own_row)
            self._identify()
            _ = require_kept_model(self, model)
            return vectors

        return self._named.guarded(call)()

    @override
    def shortened(self, texts: Sequence[str]) -> Sequence[bool] | None:
        def call() -> Sequence[bool] | None:
            answers = self._inner.shortened(list(texts))
            told = None if answers is None else list(islice(answers, len(texts) + 1))
            self._identify()
            return told

        return self._named.guarded(call)()

    @override
    def embed_query(self, text: str) -> Sequence[float]:
        def call() -> Sequence[float]:
            vector = _own_row(self._inner.embed_query(text))
            self._identify()
            return vector

        return self._named.guarded(call)()


def _provider(name: str) -> EmbeddingProvider:
    named = _Named(name, 'provider must name a function without arguments that returns an EmbeddingProvider')
    made = named.guarded(named.imported())()
    if not isinstance(made, EmbeddingProvider):
        raise named.refused('a value of another kind')
    return _Provider(named, made)


# The file


def load_deployment(path: pathlib.Path) -> Deployment:
    """Read a deployment file. ``ConfigurationError`` names the key at fault. Paths in it are relative to it."""
    return _read(path, lambda file: _deployment(file.read_bytes(), file.absolute().parent))


def _deployment(content: bytes, folder: pathlib.Path) -> Deployment:
    table = read_format_1(
        content, needed=('store',), optional=('sources', 'evaluation', 'provider', 'fetch', 'keep', 'ranking')
    )
    store = read_table(
        table['store'],
        'store.',
        needed=('kind',),
        optional=('path', 'schema', 'role', 'statement_timeout', 'connect', 'prefix', 'send'),
    )
    provider, fetch = _function(table, 'provider'), _function(table, 'fetch')
    connect, send = _function(store, 'connect', 'store.'), _function(store, 'send', 'store.')
    _require_own_module(provider, (fetch, connect, send))
    evaluation = _optional_text(table, 'evaluation')
    return Deployment(
        store=_store(store, connect or send, folder),
        ranking=_ranking(table.get('ranking')),
        keep=_keep(table.get('keep', 1)),
        sources=tuple(_path(folder, name, key) for key, name in _names(table.get('sources', [])).items()),
        evaluation=None if evaluation is None else _path(folder, evaluation, 'evaluation'),
        provider=provider,
        fetch=fetch,
    )


def _path(folder: pathlib.Path, name: str, key: str) -> pathlib.Path:
    """An address can hold a password, and errors name the path. A file that is there is none, whatever its name is."""
    if is_no_file(name, folder):
        raise ConfigurationError(f'{key} must be the path of a file and no address')
    return folder / name


def _optional_text(table: Mapping[str, object], key: str, name: str = '') -> str | None:
    return text_of(table, key, name) if key in table else None


def _function(table: Mapping[str, object], key: str, name: str = '') -> str | None:
    function = _optional_text(table, key, name)
    if function is not None and not _FUNCTION.fullmatch(function):
        raise ConfigurationError(f'{name}{key} must name a function, as in package.module:function')
    return function


def _require_own_module(provider: str | None, others: Iterable[str | None]) -> None:
    """Else a step that needs no model would load it with the other function, also with one of a module below."""
    if provider is None:
        return
    module = provider.partition(':')[0]
    if any(other and other.startswith((f'{module}:', f'{module}.')) for other in others):
        raise ConfigurationError('provider needs a module of its own, without another function that the file names')


def _names(value: object) -> dict[str, str]:
    if not isinstance(value, list):
        raise ConfigurationError('sources must be a list of paths')
    names = {f'sources[{number}]': name for number, name in enumerate(cast('list[object]', value))}
    return {key: text_of(names, key) for key in names}


def _keep(value: object) -> int:
    if type(value) is not int or value < 1:
        raise ConfigurationError('keep must be a positive whole number')
    return value


def _ranking(value: object) -> Ranking:
    if value is None:
        return Ranking()
    options = ('plurals', 'preferred_name_first')
    given = entries_of(value, 'ranking.').keys()
    keys = () if given and given <= set(options) else ('lexical_weight', 'vector_weight')
    table = read_table(value, 'ranking.', needed=keys, optional=options)
    weights = _weights(table, keys)
    plurals = _plurals(table.get('plurals', 'off'))
    try:
        return Ranking(
            plurals=plurals,
            preferred_name_first=cast('bool', table.get('preferred_name_first', False)),
            **cast('dict[str, float]', weights),
        )
    except ValueError as error:
        raise ConfigurationError(f'ranking: {error}') from error


def _weights(table: Mapping[str, object], keys: tuple[str, ...]) -> dict[str, object]:
    weights = {key: table[key] for key in keys}
    if not all(type(weight) in {int, float} for weight in weights.values()):
        raise ConfigurationError('ranking needs numbers')
    return weights


def _plurals(value: object) -> PluralRule:
    try:
        return read_choice(value, PLURAL_RULES)
    except ValueError:
        raise ConfigurationError('ranking.plurals must be off or english_v1') from None


def _store(table: Mapping[str, object], function: str | None, folder: pathlib.Path) -> Callable[[], Store]:
    kind = text_of(table, 'kind', 'store.')
    if kind == 'sqlite':
        [path] = _exactly(table, 'path')
        named = _path(folder, path, 'store.path')
        if not named.name:
            raise ConfigurationError('store.path must name a file')
        return partial(SqliteStore, named)
    if kind not in _REMOTE:
        raise ConfigurationError(f'store.kind must be sqlite, {" or ".join(_REMOTE)}')
    return _REMOTE[kind](partial(_Named, cast('str', function)), table)


def _exactly(table: Mapping[str, object], *keys: str) -> list[str]:
    """The texts of a kind of store, which has no other keys."""
    settings = read_table(dict(table), 'store.', needed=('kind', *keys))
    return [text_of(settings, key, 'store.') for key in keys]


def _postgres(connect: Callable[[str], _Named], table: Mapping[str, object]) -> Callable[[], Store]:
    needed = dict(table)
    statement_timeout = cast('float | None', needed.pop('statement_timeout', None))
    schema, role, _ = _exactly(needed, 'schema', 'role', 'connect')
    named = connect('store.connect must name a function without arguments that returns a DB-API connection')
    with _wrong('store.role'):
        _ = role_name(role)
    with _wrong('store.statement_timeout'):
        _ = milliseconds(statement_timeout)
    with _wrong('store.schema'):
        _ = PostgresStore(partial(_connection, dict), schema, role=role)  # which loads and connects nothing

    def opened() -> Store:
        connecting = named.connecting(partial(_connection, named.connecting(named.loaded)()))
        return PostgresStore(connecting, schema, role=role, statement_timeout=statement_timeout)

    return opened


@contextmanager
def _wrong(key: str) -> Generator[None]:
    try:
        yield
    except ValueError as error:
        raise ConfigurationError(f'{key}: {error}') from error


def _connection(function: Callable[[], object]) -> Connection:
    made = function()
    if not hasattr(made, 'cursor'):
        raise TypeError
    return cast('Connection', made)


def _opensearch(send: Callable[[str], _Named], table: Mapping[str, object]) -> Callable[[], Store]:
    prefix, _ = _exactly(table, 'prefix', 'send')
    named = send(
        'store.send must name a function that takes a method, a path and a body and returns a status and bytes'
    )
    with _wrong('store.prefix'):
        _ = OpenSearchStore(lambda _method, _path, _body: (0, b''), prefix)  # which sends nothing
    return lambda: OpenSearchStore(named.sending(named.connecting(named.loaded)()), prefix)


# What opens the kinds of store on a server.
_REMOTE = {'postgresql': _postgres, 'opensearch': _opensearch}
