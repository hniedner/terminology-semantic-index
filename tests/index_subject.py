"""What the tests of ``SemanticIndex`` share: four records, a model that counts, and stores that act at one operation."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Sequence
import json
from typing import TYPE_CHECKING
from typing import Any
from typing import override

from memory_store import Database
from memory_store import MemoryStore
from terminology_semantic_index import catalog
from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.fusion import Ranking
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.profile import Profile
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.profile import TextPolicy

if TYPE_CHECKING:
    from terminology_semantic_index.catalog import BuildKind
    from terminology_semantic_index.catalog import Catalog
    from terminology_semantic_index.catalog import Manifest
    from terminology_semantic_index.store import Store

SOURCE = 'reference-source'
VERSION = 'release/a'
RELEASE = SourceRelease(SOURCE, VERSION, '2026-01-02')
KINDS = (
    TextKind(name='name', required=True, single=True, exact=True),
    TextKind(name='synonym'),
    TextKind(name='definition'),
)
PROFILE = Profile(kinds=KINDS, policies={SOURCE: TextPolicy(name='reference-1')}, attributes=('status',))


def record(key: str, name: str, *texts: str, source: str | None = None, status: str = 'Active') -> SourceRecord:
    """A record with a name and, if given, a synonym and a definition."""
    return SourceRecord(
        key,
        (('name', name), *zip(('synonym', 'definition'), texts, strict=False)),
        payload={'label': name, 'nested': {'list': [1]}},
        source=source,
        attributes={'status': (status,)},
    )


def records() -> list[SourceRecord]:
    """The records of the recorded scores."""
    return [
        record('C1', 'alpha', 'alpha twin', 'alpha delta'),
        record('C2', 'alpha', 'alpha twin', 'alpha delta'),
        record('C3', 'beta', 'alpha', 'beta epsilon'),
        record('C4', 'gamma', 'gamma twin', 'alpha epsilon', status='Retired'),
    ]


class Model(HashingEmbeddingProvider):
    """The hashing model with another identity if wanted, which counts how often it is asked."""

    def __init__(self, dimensions: int = 128, **identity: Any) -> None:
        super().__init__(dimensions)
        for name, value in identity.items():
            setattr(self, name, value)
        self.calls: int = 0

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        self.calls += 1
        return super().embed(texts)


class Limited(Model):
    """A model that reads ``longest`` characters of a text and says which texts it shortened; None: it cannot say."""

    def __init__(self, longest: int | None, limit: str | None = None) -> None:
        super().__init__()
        self.longest: int | None = longest
        self.longest_input = limit
        self.embedded: list[str] = []
        self.asked: list[str] = []

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        given = list(texts)
        self.embedded += given
        return super().embed(given)

    @override
    def shortened(self, texts: Sequence[str]) -> Sequence[bool] | None:
        self.asked += texts
        return None if self.longest is None else [len(text) > self.longest for text in texts]


class Events(list[tuple[str, dict[str, object]]]):
    def __bool__(self) -> bool:
        return True

    def __call__(self, name: str, details: dict[str, object]) -> None:
        self.append((name, details))

    def named(self, name: str) -> list[dict[str, object]]:
        return [details for event, details in self if event == name]


class Hooked(MemoryStore):
    """A memory store that runs an action at an operation, and notes what it was asked for.

    The actions are ``finish``, ``remove`` and ``replace`` before the operation, and ``replaced`` after the catalog was
    replaced. An action that competes with the handle uses a ``MemoryStore`` of its own on the same database.
    """

    def __init__(self, database: Database, **options: Any) -> None:
        super().__init__(database, **options)
        self.actions: dict[str, Callable[[], None]] = {}
        self.counted: list[str] = []
        self.catalog_reads: int = 0
        self.replacements: int = 0

    def _run(self, operation: str) -> None:
        self.actions.get(operation, lambda: None)()

    @override
    def catalog_version(self) -> str | None:
        return None if self._db.catalog is None else self._db.catalog.version

    @override
    def read_catalog(self) -> Any:
        self.catalog_reads += 1
        return super().read_catalog()

    @override
    def replace_catalog(self, document: str, expected: str | None) -> str:
        self.replacements += 1
        self._run('replace')
        version = super().replace_catalog(document, expected)
        self._run('replaced')
        return version

    @override
    def counts(self, build_id: str) -> catalog.Counts:
        self.counted.append(build_id)
        return super().counts(build_id)

    @override
    def finish(self, build_id: str) -> None:
        self._run('finish')
        super().finish(build_id)

    @override
    def remove(self, build_id: str) -> None:
        self._run('remove')
        super().remove(build_id)


class Compactable(Hooked):
    """A hooked store that can give back space, and notes what it found each time it was asked to.

    Each note holds the build, what the catalog called it, and the builds of which the store held rows. The action
    ``compact`` runs after that.
    """

    def __init__(self, database: Database, **options: Any) -> None:
        super().__init__(database, **options)
        self.compacted: list[tuple[str, str | None, set[str]]] = []

    def compact(self, build_id: str) -> None:
        build = read(MemoryStore(self._db)).builds.get(build_id)
        self.compacted.append((build_id, None if build is None else build.state, set(self._db.builds)))
        self._run('compact')


def fail(error: BaseException) -> Callable[[], None]:
    def action() -> None:
        raise error

    return action


def opened(store: Store, provider: HashingEmbeddingProvider | None = None, **options: Any) -> SemanticIndex:
    """An index with a model; ``SemanticIndex(store)`` is one without."""
    return SemanticIndex(store, provider or Model(), **options)


def built(
    index: SemanticIndex,
    supplied: Iterable[SourceRecord] | None = None,
    releases: Sequence[SourceRelease] = (RELEASE,),
    profile: Profile = PROFILE,
    kind: BuildKind = 'sample',
) -> Manifest:
    return index.build(records() if supplied is None else supplied, releases, profile, kind=kind)


def served(index: SemanticIndex, supplied: Iterable[SourceRecord] | None = None, **options: Any) -> Manifest:
    """A build that is active."""
    return index.activate(built(index, supplied, **options).build_id).manifest


def read(store: Store) -> Catalog:
    stored = store.read_catalog()
    assert stored is not None
    return catalog.decode(stored.document)


def edit(database: Database, step: Callable[[Catalog], Catalog]) -> None:
    """Change the catalog as another process would, without the engine."""
    store = MemoryStore(database)
    stored = store.read_catalog()
    assert stored is not None
    _ = store.replace_catalog(catalog.encode(step(catalog.decode(stored.document))), stored.version)


def made_by(database: Database, build_id: str, rule: str | None) -> None:
    """Change the stored catalog as another version would have written this build, with its rule for words.

    None stands for a candidate of 1.0.0, which wrote no rule, and format 1.
    """
    store = MemoryStore(database)
    stored = store.read_catalog()
    assert stored is not None
    document = json.loads(stored.document)
    manifest = document['builds'][build_id]['manifest']
    _ = manifest.pop('words', None)
    if rule is not None:
        manifest['words'] = rule
    has_rules = any('words' in build['manifest'] for build in document['builds'].values())
    document['format'] = 2 if has_rules else 1
    _ = store.replace_catalog(json.dumps(document), stored.version)


# The weights of the original code, under which its scores and reports were recorded.
ORIGINAL = Ranking(lexical_weight=0.55, vector_weight=0.45)


def admit(database: Database, build_id: str, ranking: Ranking | None = None) -> None:
    """A passing report, for tests that need an admitted build and no questions."""
    identity = (ranking or Ranking()).identity(MemoryStore(database).ranking)
    report = {'build_id': build_id, 'passed': True}
    edit(database, lambda held: catalog.record_report(held, build_id, identity, report))
