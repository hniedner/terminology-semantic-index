"""The command ``tsi``: each step is one call of the public API, with a JSON result and an exit code.

The section "Command for operators" on the design page describes the steps, the file and the exit codes.
"""

from __future__ import annotations

from argparse import ArgumentParser
from argparse import Namespace
from collections.abc import Callable
from contextlib import ExitStack
from contextlib import contextmanager
from contextlib import redirect_stderr
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from itertools import chain
import json
from pathlib import Path
import sys
import traceback
from typing import TYPE_CHECKING
from typing import BinaryIO
from typing import NamedTuple
from typing import NoReturn
from typing import TextIO
from typing import cast
from typing import override

from .deployment import OperatorFunctionError
from .deployment import load_deployment
from .engine import require_release
from .errors import ConfigurationError
from .errors import EvaluationSetError
from .errors import IndexBuildError
from .errors import IndexStorageError
from .errors import SemanticIndexError
from .fusion import MODES
from .ingest import SourceRelease
from .ingest import utc_now
from .sources import profile_of
from .store import CatalogConflictError

if TYPE_CHECKING:
    from collections.abc import Generator
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from .deployment import Deployment
    from .engine import SemanticIndex
    from .ingest import SourceRecord
    from .profile import Profile
    from .reading import Fetch
    from .reading import Source

__all__ = ['main']

# Exit codes
_SUCCESS, _UNEXPECTED, _WRONG_CALL, _NO_STORE, _OPERATOR_FUNCTION, _REFUSED, _INTERRUPTED = 0, 1, 2, 3, 4, 5, 130


class _CallError(SemanticIndexError):
    """The arguments of the command do not fit."""

    code: str = 'invalid_call'


class _Parser(ArgumentParser):
    @override
    def error(self, message: str) -> NoReturn:
        raise _CallError(message)


class _Result(NamedTuple):
    """What a step prints, and whether it is good enough for the next one."""

    value: object
    good: bool = True


class _Heard:
    """Standard error. If nobody reads it any more, the step goes on: its result and its exit code still tell the truth.

    Also for the functions of the operator, whose output goes there. All but writing is that of the stream itself.
    """

    def __init__(self, stream: TextIO | None) -> None:
        self.is_lost: bool = stream is None  # it was closed
        self._stream: TextIO = stream or StringIO()

    def write(self, text: str) -> int:
        self._try(lambda: self._stream.write(text))
        return len(text)

    def writelines(self, lines: Iterable[str]) -> None:
        for line in lines:
            _ = self.write(line)

    def flush(self) -> None:
        self._try(self._stream.flush)

    def _try(self, action: Callable[[], object]) -> None:
        if self.is_lost:
            return
        try:
            _ = action()
        except UnicodeError:  # a ValueError too, and the stream is whole
            raise
        except (OSError, ValueError):  # the second one of a stream that was closed
            self.is_lost, self._stream = True, StringIO()

    def __getattr__(self, name: str) -> object:
        return cast('object', getattr(self._stream, name))


def main(arguments: Sequence[str] | None = None) -> int:
    """Run one step and return its exit code. ``arguments`` are those of the command line by default."""
    heard = _Heard(sys.stderr)
    with redirect_stderr(cast('TextIO', cast('object', heard))):
        code = _main(arguments)
    heard.flush()  # a rest can still be there that nobody reads
    if heard.is_lost:
        sys.stderr = StringIO()  # else Python writes again at its end, and fails with another exit code
    return code


def _main(arguments: Sequence[str] | None) -> int:
    given = _Given()
    try:
        _ = _parser().parse_args(arguments, given)  # `--help` ends here with `SystemExit`
    except (SemanticIndexError, KeyboardInterrupt) as error:
        return _ended(error)
    try:
        return _run(given)
    except BaseException as error:  # also what is no `Exception`, such as a task of `asyncio` that was cancelled
        if given.show_errors:
            _uncover(error)
        return _ended(error, is_shown=given.show_errors)


def _uncover(error: BaseException) -> None:
    """Let the traceback show the errors that were left out of it because their text can hold a password."""
    inner: BaseException | None = error
    seen: list[BaseException] = []  # errors can name each other as their cause
    while inner is not None and not any(inner is one for one in seen):
        seen.append(inner)
        inner.__suppress_context__ = False
        inner = inner.__cause__ or inner.__context__


def _ended(error: BaseException, *, is_shown: bool = False) -> int:
    match error:
        case KeyboardInterrupt():
            return _fail(_INTERRUPTED, 'interrupted', 'The step was interrupted', {})
        case SemanticIndexError():
            if is_shown:
                traceback.print_exception(error)
            return _fail(_exit_code(error), error.code, str(error), error.details)
        case _:
            traceback.print_exception(error)
            return _fail(_UNEXPECTED, 'unexpected', f'{type(error).__name__}: {error}', {})


def _run(given: _Given) -> int:
    step, _ = _STEPS[given.step]
    with redirect_stdout(sys.stderr):
        result = step(load_deployment(given.deployment), given)
    try:
        if sys.stdout is None:
            raise OSError('standard output is closed')
        print(json.dumps(result.value), flush=True)  # noqa: T201
    except (OSError, ValueError) as error:  # the second one of a stream that was closed
        sys.stdout = StringIO()  # else Python writes again at its end, and fails with another exit code
        return _fail(_UNEXPECTED, 'unexpected', f'The step was done, but its result was not written: {error}', {})
    return _SUCCESS if result.good else _REFUSED


def _exit_code(error: SemanticIndexError) -> int:
    match error:
        case _CallError() | ConfigurationError() | EvaluationSetError():
            return _WRONG_CALL
        case IndexStorageError() | CatalogConflictError() | SemanticIndexError(code='unsupported_format'):
            return _NO_STORE
        case OperatorFunctionError():
            return _OPERATOR_FUNCTION
        case _:
            return _REFUSED


def _fail(exit_code: int, code: str, message: str, details: Mapping[str, object]) -> int:
    _say('error', details, code=code, message=message)
    return exit_code


def _type_name(value: object) -> str:
    return type(value).__name__


def _say(event: str, details: Mapping[str, object], **more: object) -> None:
    # An error out of a function of the operator can hold anything in its details, also itself.
    try:
        line = json.dumps({'event': event, **more, 'details': details}, default=_type_name, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as error:
        line = json.dumps({'event': event, **more, 'details': {'unreadable': type(error).__name__}})
    print(line, file=sys.stderr, flush=True)  # noqa: T201


# Arguments


class _Given(Namespace):
    """What was given; argparse replaces what a step has."""

    step: str = ''
    deployment: Path = Path()
    show_errors: bool = False
    build_id: str = ''
    to: Path = Path()
    questions: Path = Path()
    final: bool = False
    keep: int | None = None
    mode: str = ''
    without_provider: bool = False
    sample: bool = False
    records: Sequence[str] = ()
    release: Sequence[str] = ()
    retrieved: Sequence[str] = ()


def _parser() -> ArgumentParser:
    parser = _Parser(prog='tsi', description='Build, evaluate and serve an index as a deployment file describes it.')
    steps = parser.add_subparsers(dest='step', metavar='step', required=True, parser_class=_Parser)
    parsers = {
        name: steps.add_parser(name, help=help_, description=help_, allow_abbrev=False)
        for name, (_, help_) in _STEPS.items()
    }
    for added in parsers.values():
        _ = added.add_argument('deployment', type=Path, help='the deployment file')
        _ = added.add_argument(
            '--show-errors',
            action='store_true',
            help='print the whole traceback of an error, with texts that can hold a password',
        )
    for name in ('activate', 'rollback', 'discard', 'binding', 'evaluate', 'compare', 'rebuild', 'export'):
        _ = parsers[name].add_argument('build_id', metavar='build', help='the id of a build')
    check = parsers['check']
    _ = check.add_argument('--mode', choices=MODES, default='lexical', help='the mode that is needed')
    _ = check.add_argument('--without-provider', action='store_true', help='do not load the model')
    _ = parsers['export'].add_argument(
        '--to', type=Path, required=True, metavar='FOLDER', help='a folder that is not there'
    )
    compare = parsers['compare']
    _ = compare.add_argument(
        '--questions', type=Path, required=True, metavar='FILE', help='questions with their answers'
    )
    _ = compare.add_argument('--final', action='store_true', help='also score the half that was set aside')
    _ = parsers['activate'].add_argument('--keep', type=int, help='how many earlier builds stay for a rollback')
    _ = parsers['build'].add_argument('--sample', action='store_true', help='a sample, which needs no evaluation')
    _add_records(parsers['build'])
    _add_records(parsers['sample'])
    return parser


def _add_records(parser: ArgumentParser) -> None:
    for name, value, help_ in (
        ('--records', 'FILE', 'a file of JSON lines with the records of a source'),
        ('--release', 'VERSION', 'the release of the records; for a file it is needed'),
        ('--retrieved', 'TIME', 'when the file was retrieved'),
    ):
        _ = parser.add_argument(name, action='append', default=[], metavar=f'[SOURCE=]{value}', help=help_)


# Steps


def _opened(deployment: Deployment, *, with_provider: bool = False) -> SemanticIndex:
    return deployment.open(_say, with_provider=with_provider)


def _embedding(deployment: Deployment) -> SemanticIndex:
    if deployment.provider is None:
        raise ConfigurationError('provider is missing in the deployment file, and this step needs it')
    return _opened(deployment, with_provider=True)


def _list(deployment: Deployment, _: _Given) -> _Result:
    return _Result([status.to_dict() for status in _opened(deployment).list_builds()])


def _check(deployment: Deployment, given: _Given) -> _Result:
    ready = _opened(deployment, with_provider=not given.without_provider).verify_active()
    return _Result(ready.to_dict(), good=given.mode in ready.modes)


def _activate(deployment: Deployment, given: _Given) -> _Result:
    keep = deployment.keep if given.keep is None else given.keep
    if keep < 1:
        raise _CallError('--keep must be a positive whole number')
    return _Result(_opened(deployment).activate(given.build_id, keep=keep).to_dict())


def _rollback(deployment: Deployment, given: _Given) -> _Result:
    return _Result(_opened(deployment).rollback(given.build_id).to_dict())


def _discard(deployment: Deployment, given: _Given) -> _Result:
    return _Result(_opened(deployment).discard_build(given.build_id))


def _binding(deployment: Deployment, given: _Given) -> _Result:
    return _Result(_opened(deployment).evaluation_binding(given.build_id))


def _evaluate(deployment: Deployment, given: _Given) -> _Result:
    judged = deployment.read_evaluation_set()
    report = _embedding(deployment).evaluate(given.build_id, judged)
    return _Result(report, good=report['passed'] is True)


def _compare(deployment: Deployment, given: _Given) -> _Result:
    questions = deployment.read_questions(given.questions)
    return _Result(_embedding(deployment).compare(given.build_id, questions, final=given.final))


def _export(deployment: Deployment, given: _Given) -> _Result:
    index = _opened(deployment)
    try:
        manifest = index.export_vectors(given.build_id, given.to)
    except OSError as error:
        raise _CallError(f'{given.to} cannot be written: {error.strerror}') from error
    return _Result({'folder': str(given.to), 'manifest': manifest.to_dict()})


def _rebuild(deployment: Deployment, given: _Given) -> _Result:
    return _Result(_embedding(deployment).rebuild(given.build_id).to_dict())


def _build(deployment: Deployment, given: _Given) -> _Result:
    with _supplied(deployment, given) as (index, records, releases, profile):
        kind = 'sample' if given.sample else 'production'
        return _Result(index.build(records, releases, profile, kind=kind).to_dict())


def _sample(deployment: Deployment, given: _Given) -> _Result:
    with _supplied(deployment, given) as (index, records, releases, profile):
        return _Result(index.upsert_records(records, releases, profile).to_dict())


# Records


type _Supplied = tuple[SemanticIndex, Iterable[SourceRecord], list[SourceRelease], Profile]


class _Part(NamedTuple):
    """How one source is read: from the open file, or else as pages, of the newest release if none is stated."""

    source: Source
    lines: BinaryIO | None
    release: SourceRelease | None


@contextmanager
def _supplied(deployment: Deployment, given: _Given) -> Generator[_Supplied]:
    """The records of all sources with their releases. What can be wrong in the call is checked before any is read."""
    sources = deployment.read_sources()
    profile = profile_of(sources)
    with ExitStack() as opened:
        parts = _parts(sources, given, opened)
        fetch = _fetch(deployment, parts)
        index = _embedding(deployment)
        read = [_read(part, fetch, opened) for part in parts]
        yield index, chain.from_iterable(records for _, records in read), [release for release, _ in read], profile


def _fetch(deployment: Deployment, parts: list[_Part]) -> Callable[[str], Fetch] | None:
    return None if all(part.lines for part in parts) else deployment.load_fetch()


def _parts(sources: list[Source], given: _Given, opened: ExitStack) -> list[_Part]:
    names = [source.name for source in sources]
    files = _by_source('--records', given.records, names)
    versions = _by_source('--release', given.release, names)
    times = _by_source('--retrieved', given.retrieved, names)
    _require('--release', files, versions)
    _require('--records', times, files)
    parts: list[_Part] = []
    for source in sources:
        release = _release(source.name, versions.get(source.name), times.get(source.name))
        if source.name in files:
            parts.append(_Part(source, opened.enter_context(_open(files[source.name])), release))
        else:
            _require_pages(source, release)
            parts.append(_Part(source, None, release))
    return parts


def _release(source: str, version: str | None, retrieved: str | None) -> SourceRelease | None:
    if version is None:
        return None
    release = SourceRelease(source, version, retrieved_at=retrieved)
    try:
        require_release(release)
    except IndexBuildError as error:
        raise _CallError(f'--release or --retrieved of {source}: {error}') from error
    return release


def _open(name: str) -> BinaryIO:
    try:
        return Path(name).open('rb')
    except OSError as error:
        raise ConfigurationError(f'{name} cannot be read: {error.strerror}') from error


def _require_pages(source: Source, release: SourceRelease | None) -> None:
    if source.pages is None:
        raise ConfigurationError(f'The file of the source {source.name} has no [pages], so --records is needed')
    if source.releases is None and release is None:
        raise ConfigurationError(f'The file of the source {source.name} has no [release], so --release is needed')


def _require(option: str, stated: Iterable[str], given: Mapping[str, str]) -> None:
    for source in stated:
        if source not in given:
            raise _CallError(f'{option} is needed for {source} too')


def _by_source(option: str, values: Iterable[str], names: list[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    for value in values:
        source, stated = _split(value, names)
        if source not in names or not stated:
            raise _CallError(f'{option} needs SOURCE=VALUE with one of the sources {", ".join(names)}')
        if source in found:
            raise _CallError(f'{option} is given twice for {source}')
        found[source] = stated
    return found


def _split(value: str, names: list[str]) -> tuple[str, str]:
    if len(names) == 1 and '=' not in value:
        return names[0], value
    # The longest name first, because a name can hold the sign too.
    for name in sorted(names, key=len, reverse=True):
        if value.startswith(f'{name}='):
            return name, value.removeprefix(f'{name}=')
    return '', ''


type _Read = tuple[SourceRelease, Iterator[SourceRecord]]


def _read(part: _Part, fetch: Callable[[str], Fetch] | None, opened: ExitStack) -> _Read:
    if part.lines is not None and part.release is not None:
        return part.release, part.source.read_lines(part.lines, part.release)
    fetch_of = cast('Callable[[str], Fetch]', fetch)
    return _read_pages(part.source, part.release, fetch_of(part.source.name), opened)


def _read_pages(source: Source, stated: SourceRelease | None, fetch: Fetch, opened: ExitStack) -> _Read:
    release = source.latest_release(fetch) if stated is None else replace(stated, retrieved_at=utc_now())

    def progress(pages: int, records: int, total: int) -> None:
        _say('source_read', {'source': source.name, 'pages': pages, 'records': records, 'total': total})

    return release, opened.enter_context(source.read_pages(release, fetch, progress=progress))


_STEPS: dict[str, tuple[Callable[[Deployment, _Given], _Result], str]] = {
    'list': (_list, 'List all builds.'),
    'check': (_check, 'Check the active build, and which modes of search it can serve.'),
    'build': (_build, 'Build from all sources. The new build is not active.'),
    'binding': (_binding, 'Show what an evaluation set for a build has to name.'),
    'evaluate': (_evaluate, 'Evaluate a build with the set of the deployment.'),
    'compare': (_compare, 'Compare rankings on a build with your questions.'),
    'activate': (_activate, 'Serve a build from now on.'),
    'rollback': (_rollback, 'Leave the active build, which is named, for the one before it.'),
    'discard': (_discard, 'Delete a build that is neither active nor kept.'),
    'rebuild': (_rebuild, 'Embed the stored records of a build again.'),
    'export': (_export, 'Write the embedded texts of a build with their vectors into a new folder.'),
    'sample': (_sample, 'Add records to the active sample, and activate it.'),
}
