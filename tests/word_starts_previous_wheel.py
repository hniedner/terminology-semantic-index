"""Build the legacy SQLite fixture with the installed 1.0.0 wheel."""

from __future__ import annotations

from importlib.metadata import distribution
from pathlib import Path
import sys

import terminology_semantic_index as package
from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.profile import Profile
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.profile import TextPolicy
from terminology_semantic_index.sqlite_store import SqliteStore


def main(path: Path) -> None:
    dist = distribution('terminology-semantic-index')
    installed = Path(str(dist.locate_file('terminology_semantic_index/__init__.py'))).resolve()
    assert Path(package.__file__).resolve() == installed
    assert installed.is_relative_to(Path(sys.prefix).resolve())
    assert package.__version__ == dist.version == '1.0.0'

    profile = Profile(
        kinds=(TextKind(name='name', required=True, single=True, exact=True, words=True),),
        policies={'legacy': TextPolicy(name='test')},
    )
    index = SemanticIndex(SqliteStore(path), HashingEmbeddingProvider(128))
    build = index.build(
        [SourceRecord('kidney', (('name', 'Renal Cell Carcinoma'),), source='legacy')],
        (SourceRelease('legacy', 'r1'),),
        profile,
        kind='sample',
    )
    sys.stdout.write(index.activate(build.build_id).manifest.build_id + '\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
