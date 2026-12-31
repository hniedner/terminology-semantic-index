"""What the tests of ``SemanticIndex`` share: four records, a model that counts, and stores that act at one operation."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
import itertools
import json
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from typing import override

from memory_store import Database
from memory_store import MemoryStore
from terminology_semantic_index import catalog
from terminology_semantic_index.completion import NameCompletion
from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.errors import SemanticIndexError
from terminology_semantic_index.fusion import Ranking
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.profile import Profile
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.profile import TextPolicy
from terminology_semantic_index.store import AllWordSearch
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import PageFields
from terminology_semantic_index.store import PhraseSearch
from terminology_semantic_index.store import WordStartCompletion
from terminology_semantic_index.words import name_key

if TYPE_CHECKING:
    from terminology_semantic_index.catalog import BuildKind
    from terminology_semantic_index.catalog import Catalog
    from terminology_semantic_index.catalog import Manifest
    from terminology_semantic_index.fusion import Mode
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


class Marking(MemoryStore):
    """A memory store with a cheap look at a build: how many records it holds now."""

    def mark(self, build_id: str) -> object:
        return len(self._index(build_id).rows)


def counted_by(store: Store) -> list[str]:
    """The builds whose rows this store counts from now on, one entry for each count."""
    counted, count = list[str](), store.counts

    def noting(build_id: str) -> catalog.Counts:
        counted.append(build_id)
        return count(build_id)

    cast('Any', store).counts = noting
    return counted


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


# Searches with a filter, and what each must give. For a store whose server can hide from it what a filter asks for.

NOT_RETIRED = Filter(none_of={'status': ('Retired',)})
FILTERS = {
    'none_of': NOT_RETIRED,
    'any_of': Filter(any_of={'status': ('Active',)}),
    'both': Filter(any_of={'status': ('Active', 'Retired')}, none_of={'status': ('Retired',)}),
    'none_of-a-value-of-no-record': Filter(none_of={'status': ('Unknown',)}),
    'any_of-a-value-of-no-record': Filter(any_of={'status': ('Unknown',)}),
}
# Without a value there is nothing to leave out, and nothing that a record could have.
WITHOUT_VALUES = {'none_of-nothing': Filter(none_of={'status': ()}), 'any_of-nothing': Filter(any_of={'status': ()})}
# The last one has no word, so it finds a record only by its exact name.
SEARCHES: dict[str, tuple[str, Mode]] = {
    'lexical': ('alpha', 'lexical'),
    'vector': ('alpha', 'vector'),
    'hybrid': ('alpha', 'hybrid'),
    'name-without-a-word': ('+++', 'lexical'),
}
# How the keys of the records with an attribute begin, among the keys K0000, K0001 and so on of those without.
PLACES = {'first': 'A', 'middle': 'K0020-', 'last': 'Z'}
# What a rule of the server can hide from the user of a store beside the attributes: by `role` a total is counted, and
# each search is sorted by `record`.
HIDDEN = {
    'attributes': ('attributes',),
    'attributes-and-role': ('attributes', 'role'),
    'attributes-and-record': ('attributes', 'record'),
}


def without_attributes(number: int) -> list[SourceRecord]:
    return [replace(record(f'K{at:04}', 'beta'), attributes={}) for at in range(number)]


def with_attributes(place: str = 'first', others: int = 0) -> list[SourceRecord]:
    """An active and a retired record for each text of ``SEARCHES``, and others that have no attribute."""
    begin = PLACES[place]
    return [
        record(f'{begin}1', 'alpha'),
        record(f'{begin}2', 'alpha', status='Retired'),
        record(f'{begin}3', '+++'),
        record(f'{begin}4', '+++', status='Retired'),
        *without_attributes(others),
    ]


def _passes(one: SourceRecord, condition: Filter) -> bool:
    status = set(one.attributes.get('status', ()))
    wanted, unwanted = condition.any_of.get('status'), condition.none_of.get('status', ())
    return (wanted is None or not status.isdisjoint(wanted)) and status.isdisjoint(unwanted)


def _asked(filters: dict[str, Filter]) -> list[tuple[str, str, Mode, Filter]]:
    return [
        (f'{name} {search}', text, mode, condition)
        for (name, condition), (search, (text, mode)) in itertools.product(filters.items(), SEARCHES.items())
    ]


def right_answers(supplied: Sequence[SourceRecord], filters: dict[str, Filter] = FILTERS) -> dict[str, object]:
    """For each filter and search the total and the keys of the hits. By meaning every record is found."""
    return {
        title: (len(keys), keys)
        for title, text, mode, condition in _asked(filters)
        for keys in [
            sorted(
                one.key
                for one in supplied
                if _passes(one, condition) and (mode != 'lexical' or ('name', text) in one.fields)
            )
        ]
    }


def answers(index: SemanticIndex, filters: dict[str, Filter] = FILTERS) -> dict[str, object]:
    """What the index gives for the same, or the code of its refusal. All records must fit on one page."""
    found: dict[str, object] = {}
    for title, text, mode, condition in _asked(filters):
        try:
            page = index.search_page(text, mode=mode, condition=condition, limit=1000)
        except SemanticIndexError as error:
            found[title] = error.code
        else:
            found[title] = page.total, sorted(hit.record.key for hit in page.hits)
    return found


def answers_of_the_store(store: Store, build: str) -> dict[str, object]:
    """What `exact` and `total` of a store give for each filter, or the code of their refusal. Nothing is asked before.

    `words` and `candidates` give rows to the engine, which asks one of these two before it shows anything.
    """
    asked: dict[str, Callable[[Filter], object]] = {
        'exact': lambda condition: sorted(one.key for one in store.exact(build, name_key('alpha'), condition, 9)),
        'total': lambda condition: store.total(build, None, None, condition),
        'total-by-words': lambda condition: store.total(build, ['alpha'], None, condition),
        'total-by-name': lambda condition: store.total(build, None, name_key('+++'), condition),
    }
    found: dict[str, object] = {}
    for (name, condition), (search, ask) in itertools.product(FILTERS.items(), asked.items()):
        try:
            found[f'{name} {search}'] = ask(condition)
        except SemanticIndexError as error:
            found[f'{name} {search}'] = error.code
    return found


def not_refused(given: dict[str, object], hidden: str = 'attributes') -> dict[str, object]:
    """The searches that were answered, or refused with another code, although the server hides what a filter asks for.

    If it hides more than the attributes, another check can come first, and every error of the package is enough.
    """
    is_more = len(HIDDEN[hidden]) > 1
    return {
        title: one
        for title, one in given.items()
        if one != 'missing_capability' and not (is_more and isinstance(one, str))
    }


# A rule of the server that begins for an index in use, and what it hides: a field or, with document-level security, the
# documents that its query does not find. Then what the next check gives: the modes that are left, or the code of its
# refusal. Last what the error of a refused search says.
MASKED_FIELD = r'index \S+-\S+ .*`{}`.*`masked_fields`'
HIDDEN_LATER: dict[str, tuple[str, str, tuple[Mode, ...] | str, str]] = {
    'vector-masked': ('masked_fields', 'vector', 'missing_capability', MASKED_FIELD.format('vector')),
    # As OpenSearch 2.19.0 masks a vector: every document still has one, with other numbers.
    'vector-of-another-width': ('masked_fields of 2.19.0', 'vector', ('lexical',), MASKED_FIELD.format('vector')),
    'vector-fls': ('fls', 'vector', 'missing_capability', 'vector'),
    'words-masked': ('masked_fields', 'words', 'missing_capability', MASKED_FIELD.format('words')),
    # Then nothing is found by any field, so the error must not blame the vectors.
    'role-masked': ('masked_fields', 'role', 'missing_capability', r'its own field `(?!vector`)\w+`.*`masked_fields`'),
    # The server adds 1 to the score of each hit, also if the query hides nothing or only filters.
    'dls-that-changes-scores': ('dls', '{"match_all": {}}', 'missing_capability', 'document-level security'),
    'dls-that-hides-a-record': (
        'dls',
        '{"bool": {"filter": [{"bool": {"must_not": {"range": {"record": {"gte": "A4"}}}}}]}}',
        'missing_capability',
        'document-level security',
    ),
}


def checked(index: SemanticIndex) -> tuple[Mode, ...] | str:
    """The modes that a check of readiness names, or the code of its refusal."""
    try:
        return index.verify_active().modes
    except SemanticIndexError as error:
        return error.code


def answers_while_hidden(case: str, right: dict[str, object]) -> dict[str, object]:
    """What the searches give after a check has found the rule. Those by words go on only if it still names their mode."""
    left = HIDDEN_LATER[case][2]
    refused = left if isinstance(left, str) else 'missing_capability'
    return {title: one if SEARCHES[title.partition(' ')[2]][1] in left else refused for title, one in right.items()}


# Another index changes the collection while one is checked or searched.


@dataclass
class Moment:
    """Runs an action once: before that call of a store which has this number, counted from 0 after both were set."""

    number: int = 0
    action: Callable[[], object] | None = None

    def is_reached(self) -> None:
        if self.action is None:
            return
        self.number -= 1
        if self.number < 0:
            action, self.action = self.action, None
            _ = action()


def stepping(store: Store, moment: Moment) -> Store:
    """The same store, which says before each call of the engine that a moment is reached."""

    def told(call: Callable[..., Any]) -> Callable[..., Any]:
        def telling(*given: Any) -> Any:
            moment.is_reached()
            return call(*given)

        return telling

    calls = ('catalog_version', 'read_catalog', 'mark', 'counts', 'require_as_made', 'require_vectors')
    optional = ('words_all', 'total_all', 'complete_names', 'complete_word_starts', 'page_fields', 'words_phrase')
    for name in (*calls, 'exact', 'words', 'candidates', 'total', 'read', *optional):
        if hasattr(store, name):
            setattr(store, name, told(getattr(store, name)))
    return store


# What the other index does. Three builds are complete then: the active one, the next one and a spare one. The first two
# changes take the active build away and delete its rows.
CHANGES: dict[str, Callable[[SemanticIndex, str, str, str], object]] = {
    'supersede': lambda other, _, following, __: (other.activate(following), served(other)),
    'roll-back-and-discard': lambda other, active, *_: (other.rollback(active), other.discard_build(active)),
    'roll-back': lambda other, active, *_: other.rollback(active),
    'build-discard-and-activate': lambda other, _, following, spare: (
        built(other),
        other.discard_build(spare),
        other.activate(following),
    ),
}
CALLS: dict[str, Callable[[SemanticIndex], Any]] = {
    'check': lambda index: index.verify_active(),
    'search': lambda index: index.search_page('alpha'),
    'all-words': lambda index: index.search_page('alpha', mode='lexical', word_match='all'),
    'phrase': lambda index: index.search_page('alpha', mode='lexical', word_match='phrase'),
    'completion': lambda index: index.complete('al'),
    'word-starts': lambda index: index.complete('al', match='word_starts'),
    'matched-text': lambda index: index.search_page('alpha', include_matched_text=True),
    # Of an index that has not looked at the build before, so it counts, which a later check may not need to.
    'first check': lambda index: index.verify_active(),
}
_NEEDS = {
    'all-words': AllWordSearch,
    'phrase': PhraseSearch,
    'completion': NameCompletion,
    'word-starts': WordStartCompletion,
    'matched-text': PageFields,
}


def _calls_for(store: Store) -> dict[str, Callable[[SemanticIndex], Any]]:
    return {name: call for name, call in CALLS.items() if name not in _NEEDS or isinstance(store, _NEEDS[name])}


def answers_during(open_at: Callable[[Moment], Store], other: SemanticIndex, change: str) -> dict[str, str]:
    """Let the other index make the change before each call of the store in turn, until none is left.

    It gives for each of these moments what was wrong, or nothing. A check and a search may answer from a build that was
    active then. Only if just that one was removed, they may say `build_state` instead. After that the same index has to
    answer as one that is opened now.
    """
    found = dict[str, str]()
    for name in _calls_for(other.store):
        for number in range(100):
            said = _said_at(number, open_at, other, CHANGES[change], name)
            if said is None:
                break
            found[f'{name} {number}'] = said
    return found


def _said_at(
    number: int,
    open_at: Callable[[Moment], Store],
    other: SemanticIndex,
    change: Callable[[SemanticIndex, str, str, str], object],
    name: str,
) -> str | None:
    """What was wrong if the change came before the call of this number, or None if there were fewer calls."""
    _ = served(other)
    active = served(other, [*records(), record('C8', 'alpha')]).build_id
    following, spare = built(other).build_id, built(other).build_id
    moment = Moment()
    index = opened(open_at(moment))
    if name != 'first check':
        _ = index.search_page('alpha')
    moment.number, moment.action = number, lambda: change(other, active, following, spare)
    said = _said(CALLS[name], index, other, active)
    if moment.action is not None:
        return None
    return said or _said_later(index, opened(open_at(Moment())))


def _said_later(index: SemanticIndex, fresh: SemanticIndex) -> str:
    for title, call in _calls_for(index.store).items():
        try:
            if call(index) != call(fresh):
                return f'another answer to a later {title}'
        except SemanticIndexError as error:
            return f'a later {title}: {error.code}: {error}'
    return ''


def _said(call: Callable[[SemanticIndex], Any], index: SemanticIndex, other: SemanticIndex, active: str) -> str:
    """What is wrong with the answer during a change, or nothing."""
    try:
        answer = call(index)
    except IndexStateError as error:
        kept = {one.manifest.build_id for one in other.list_builds() if one.state == 'complete'}
        return '' if error.code == 'build_state' and active not in kept else f'{error.code}: {error}'
    except SemanticIndexError as error:
        return f'{error.code}: {error}'
    now = other.get_active_manifest()
    allowed = {active, None if now is None else now.build_id}
    total = getattr(answer, 'total', answer.manifest.counts.records)
    is_right = answer.manifest.build_id in allowed and total == answer.manifest.counts.records
    return '' if is_right else f'an answer of build {answer.manifest.build_id} with {total} records'


def seen_during_a_build(index: SemanticIndex, other: SemanticIndex) -> list[tuple[str, int]]:
    """The build that a check names and the total of a search, while the other index has written half of a build, and
    after it has finished it."""
    seen = list[tuple[str, int]]()

    def look() -> None:
        seen.append((index.verify_active().manifest.build_id, index.search_page('alpha').total))

    def supplied() -> Iterable[SourceRecord]:
        yield from (record(f'D{number}', 'alpha') for number in range(100))  # more than are written at once
        look()
        yield record('E1', 'alpha')

    _ = built(other, supplied())
    look()
    return seen
