"""Build an index of the newest monthly release of NCIt with your model.

python -P examples/ncit/build.py index.sqlite3 your_package.your_module:provider

``provider`` is a function without arguments that returns the embedding provider. Reading and embedding the whole
terminology takes long. The new build is not active: evaluate and activate it as the README says.
"""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
import sys
from typing import IO
from typing import TYPE_CHECKING
from typing import override
from urllib.request import HTTPRedirectHandler
from urllib.request import build_opener

from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.sources import load_source
from terminology_semantic_index.sources import profile_of
from terminology_semantic_index.sqlite_store import SqliteStore

if TYPE_CHECKING:
    from http.client import HTTPMessage
    from urllib.request import Request

    from terminology_semantic_index.catalog import Manifest
    from terminology_semantic_index.reading import Request as Ask

SOURCE = Path(__file__).with_name('ncit.toml')


class NoRedirect(HTTPRedirectHandler):
    """An answer that names another address, which could be one without encryption, is an error."""

    @override
    def redirect_request(
        self, req: Request, fp: IO[bytes], code: int, msg: str, headers: HTTPMessage, newurl: str
    ) -> None:
        return None


def request(address: str) -> bytes:
    """The answer to an address of the source. Proxies, retries and other certificates would be set here."""
    with build_opener(NoRedirect).open(address, timeout=60) as answer:
        return answer.read()


def build(index: SemanticIndex, ask: Ask = request) -> Manifest:
    source = load_source(SOURCE)
    release = source.latest_release(ask)
    with source.read_pages(release, ask, progress=print) as records:
        return index.build(records, [release], profile_of([source]), kind='production')


def main(path: str, provider: str) -> None:
    module, _, name = provider.partition(':')
    index = SemanticIndex(SqliteStore(Path(path)), getattr(import_module(module), name)())
    print(build(index).build_id)  # noqa: T201


if __name__ == '__main__':
    main(*sys.argv[1:])
