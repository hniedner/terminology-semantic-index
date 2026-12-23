"""Build an index of the newest monthly release of NCIt with your model.

python -P examples/ncit/build.py index.sqlite3 your_package.your_module:provider

``provider`` is a function without arguments that returns the embedding provider. Reading and embedding the whole
terminology takes long. The new build is not active: evaluate and activate it as the README says.
"""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
import sys
from typing import TYPE_CHECKING
from urllib.request import urlopen

from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.sources import load_source
from terminology_semantic_index.sources import profile_of
from terminology_semantic_index.sqlite_store import SqliteStore

if TYPE_CHECKING:
    from terminology_semantic_index.catalog import Manifest
    from terminology_semantic_index.reading import Request

SOURCE = Path(__file__).with_name('ncit.toml')


def request(address: str) -> bytes:
    """The answer to an address of the source. Proxies, retries and other certificates would be set here."""
    with urlopen(address, timeout=60) as answer:  # noqa: S310 - the source file accepts only https
        if not answer.url.startswith('https://'):
            raise ValueError(f'{address} led to an address without encryption')
        return answer.read()


def build(index: SemanticIndex, ask: Request = request) -> Manifest:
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
