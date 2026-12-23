"""An operator of ``tsi``: the files of a deployment, the modules with its functions, and one call of the command.

The fixture ``tsi`` in ``conftest.py`` runs the command in the process of the test.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from importlib import invalidate_caches
import json
import sys
from typing import TYPE_CHECKING
from typing import Any
import uuid

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence
    from pathlib import Path

    import pytest

# Functions of the operator

PROVIDER = """
from terminology_semantic_index.embeddings import HashingEmbeddingProvider

def make():
    return HashingEmbeddingProvider()
"""


class Operator:
    """The files of an operator: ``etc`` holds the deployment, ``work`` is the current directory."""

    def __init__(self, root: Path) -> None:
        self.etc = root / 'etc'
        self.work = root / 'work'
        self.modules = root / 'modules'
        self.package = f'tsi_operator_{uuid.uuid4().hex}'
        for directory in (self.etc, self.work, self.modules / self.package):
            directory.mkdir(parents=True)
        _ = (self.modules / self.package / '__init__.py').write_text('')

    def function(self, module: str, body: str, name: str = 'make') -> str:
        """Write a module of the operator, and give the name of its function as a deployment file writes it."""
        _ = (self.modules / self.package / f'{module}.py').write_text(body)
        invalidate_caches()
        return f'{self.package}.{module}:{name}'

    def made(self, function: str) -> Any:
        """What a function of a module returns, as the application gets it for the same name."""
        module, _, name = function.partition(':')
        return getattr(import_module(module), name)()

    def provider(self) -> str:
        return self.function('model', PROVIDER)

    def deployment(  # noqa: PLR0913 - one argument for each key of the file
        self,
        *,
        provider: str | None = '',
        sources: Sequence[str] | None = ('colours.toml',),
        fetch: str | None = None,
        evaluation: str | None = None,
        keep: str | None = None,
        ranking: tuple[float, float] | None = None,
        store: str = 'kind = "sqlite"\npath = "index.sqlite3"',
        name: str = 'deployment.toml',
    ) -> str:
        """Write a deployment file, with the hashing model if ``provider`` is left out, and give its relative path."""
        lines = ['format = 1']
        if sources is not None:
            lines.append(f'sources = {json.dumps(list(sources))}')
        named = {
            'provider': self.provider() if provider == '' else provider,
            'fetch': fetch,
            'evaluation': evaluation,
        }
        lines += [f'{key} = {json.dumps(value)}' for key, value in named.items() if value is not None]
        if keep is not None:
            lines.append(f'keep = {keep}')
        lines.append(f'[store]\n{store}')
        if ranking is not None:
            lines.append(f'[ranking]\nlexical_weight = {ranking[0]}\nvector_weight = {ranking[1]}')
        _ = (self.etc / name).write_text('\n'.join(lines) + '\n')
        return f'../etc/{name}'

    def lines(self, name: str, documents: Iterable[Mapping[str, object]]) -> str:
        """Write a file of JSON lines into the current directory, and give its name."""
        _ = (self.work / name).write_text(''.join(json.dumps(one) + '\n' for one in documents))
        return name


def installed[Site: Operator](made: Site, monkeypatch: pytest.MonkeyPatch) -> Iterator[Site]:
    """The modules of the operator can be imported, and ``work`` is the current directory."""
    monkeypatch.syspath_prepend(str(made.modules))
    monkeypatch.chdir(made.work)
    yield made
    for name in [name for name in sys.modules if name.split('.')[0] == made.package]:
        del sys.modules[name]


# One call of the command


@dataclass(frozen=True)
class Run:
    code: int
    out: str
    err: str

    @property
    def result(self) -> Any:
        """The one JSON document on standard output. Anything beside it does not parse."""
        return json.loads(self.out)

    @property
    def events(self) -> list[dict[str, Any]]:
        return [json.loads(line) for line in self.err.splitlines()]

    def succeeded(self) -> Any:
        assert self.code == 0, self.err
        return self.result

    def failed(self, exit_code: int, code: str) -> str:
        """No result, and the error line last. It gives the message with the details."""
        assert (self.code, self.out) == (exit_code, ''), self.err
        line = json.loads(self.err.splitlines()[-1])
        assert line.keys() == {'event', 'code', 'message', 'details'}
        assert (line['event'], line['code']) == ('error', code), line
        assert isinstance(line['details'], dict)
        return ' '.join([line['message'], *map(str, line['details'].values())])


type Tsi = Callable[..., Run]
