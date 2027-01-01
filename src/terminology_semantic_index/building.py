"""How the records of a build are embedded and written, in batches and outside every transaction."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from itertools import batched
from itertools import chain
from itertools import compress
from itertools import islice
from typing import TYPE_CHECKING
from typing import cast

from .catalog import Counts
from .catalog import Embedding
from .catalog import Shortened
from .embeddings import SIMILARITIES
from .entries import embedded_kinds
from .entries import embedded_texts
from .entries import store_row
from .errors import IndexBuildError
from .errors import IndexCompatibilityError
from .errors import IndexModelRevisionError
from .errors import IndexStateError
from .errors import shown
from .store import Layout
from .vectors import is_alike
from .vectors import vector_bytes

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Generator
    from collections.abc import Sequence

    from .catalog import Manifest
    from .collection import Collection
    from .embeddings import EmbeddingProvider
    from .entries import Entry
    from .store import RecordId
    from .store import RecordRow

__all__ = [
    'embedding_of',
    'of_one_model',
    'require_kept_model',
    'require_known_similarity',
    'require_same_model',
    'without_repeated_keys',
    'write_build',
]

_BATCH = 64
# A report of the progress after this many batches.
_REPORT = 16


def require_known_similarity(provider: EmbeddingProvider) -> None:
    if provider.similarity not in SIMILARITIES:
        raise IndexCompatibilityError(
            f'The similarity of a model must be one of: {", ".join(SIMILARITIES)}', code='unknown_similarity'
        )


def _require_identity(provider: EmbeddingProvider) -> None:
    """Before anything is embedded, because the catalog would refuse another type only at the end of the build."""
    require_known_similarity(provider)
    _require_text('name', provider.name)
    _require_text('model', provider.model)
    for name, value in {'revision': provider.revision, 'longest_input': provider.longest_input}.items():
        if value is not None:
            _require_text(name, value, ' or None')


def _require_text(name: str, value: object, otherwise: str = '') -> None:
    if not isinstance(value, str):
        raise IndexCompatibilityError(
            f'{name} of the provider must be a text{otherwise}, and it is of the type {type(value).__name__}'
        )


def embedding_of(provider: EmbeddingProvider, dimensions: int) -> Embedding:
    """The identity of the provider's model, with the width that its vectors have."""
    return Embedding(
        provider=provider.name,
        model=provider.model,
        revision=provider.revision,
        dimensions=dimensions,
        similarity=provider.similarity,
    )


def require_same_model(provider: EmbeddingProvider, build_id: str, stored: Embedding) -> str | None:
    """Refuse a model other than that of the build, and give its revision. A build can have an unknown revision."""
    runtime = embedding_of(provider, stored.dimensions)
    differs = _differences(stored, runtime)
    if differs.keys() - {'revision'}:
        named = ', '.join(f'{name} {one["build"]!r} and not {one["provider"]!r}' for name, one in differs.items())
        raise IndexCompatibilityError(
            f'Build {build_id} was embedded with another model than that of the provider: {named}',
            build_id=build_id,
            differences=differs,
        )
    if stored.revision not in {None, runtime.revision}:
        raise IndexModelRevisionError(
            f'Build {build_id} was embedded with revision {stored.revision} of the model, '
            f'and the provider has {runtime.revision or "one that it does not know"}',
            build_id=build_id,
            differences=differs,
        )
    return runtime.revision


def _differences(stored: Embedding, runtime: Embedding) -> dict[str, dict[str, object]]:
    """What the model of a build and that of the provider do not have in common."""
    ours, theirs = asdict(stored), asdict(runtime)
    return {name: {'build': ours[name], 'provider': theirs[name]} for name in ours if ours[name] != theirs[name]}


def without_repeated_keys(entries: Iterable[Entry]) -> Generator[Entry]:
    seen: set[RecordId] = set()
    for entry in entries:
        if entry.id in seen:
            raise IndexBuildError(f'Record {shown(entry.id.key)} of {shown(entry.id.source)} was supplied twice')
        seen.add(entry.id)
        yield entry


@dataclass(slots=True)
class _Writer:
    """A build while its rows are written, with what it holds so far."""

    collection: Collection
    provider: EmbeddingProvider
    manifest: Manifest
    embedding: Embedding | None = None
    records: int = 0
    vectors: int = 0
    words_left_out: int = 0
    sources: set[str] = field(default_factory=set[str])
    # The kinds of all texts.
    texts: Counter[int] = field(default_factory=Counter[int])
    # The kinds of the texts that the model shortened, or None once the provider could not say it.
    shortened: Counter[int] | None = field(default_factory=Counter[int])

    def add(self, batch: Sequence[Entry]) -> None:
        texts = [embedded_texts(entry, self.manifest.profile) for entry in batch]
        _require_identity(self.provider)
        flat = list(chain.from_iterable(texts))
        vectors, used = _embed(self.provider, flat)
        self._count_shortened(batch, _asked(self.provider, flat))
        kept = require_kept_model(self.provider, used)  # again, because the provider was asked something else
        self._begin(replace(kept, dimensions=len(vectors[0]) // 4))
        packed = iter(vectors)
        rows = [self._row(entry, list(islice(packed, len(own)))) for entry, own in zip(batch, texts, strict=True)]
        self.collection.store.write(self.manifest.build_id, rows)
        self.records += len(rows)
        self.vectors += len(vectors)

    def _count_shortened(self, batch: Iterable[Entry], answers: Sequence[bool] | None) -> None:
        if answers is None:
            self.shortened = None
        if answers is not None and self.shortened is not None:
            kinds = chain.from_iterable(embedded_kinds(entry, self.manifest.profile) for entry in batch)
            self.shortened.update(compress(kinds, answers))

    def _all_shortened(self) -> Shortened | None:
        if self.shortened is None:
            return None
        kinds = {
            kind.name: self.shortened[number]
            for number, kind in enumerate(self.manifest.profile.kinds)
            if kind.embedded
        }
        return Shortened(limit=self.provider.longest_input, kinds=kinds)

    def _row(self, entry: Entry, vectors: Sequence[bytes]) -> RecordRow:
        row, left_out = store_row(entry, self.manifest.profile, vectors)
        self.sources.add(row.id.source)
        self.words_left_out += left_out
        self.texts.update(one.kind for one in row.fields)
        return row

    def _begin(self, embedding: Embedding) -> None:
        """Create the build with the width of the first vectors, and refuse another one after that."""
        if self.embedding is None:
            self.embedding = embedding
            _create(self.collection, self.manifest, embedding)
        elif self.embedding != embedding:
            raise IndexCompatibilityError('The model or the width of its vectors changed during the build')

    def finished(self) -> Manifest:
        return replace(
            self.manifest,
            counts=Counts(records=self.records, fields=self.texts.total(), vectors=self.vectors),
            embedding=self.embedding,
            words_left_out=self.words_left_out,
            texts={kind.name: self.texts[number] for number, kind in enumerate(self.manifest.profile.kinds)},
            shortened=self._all_shortened(),
        )


def write_build(
    collection: Collection, provider: EmbeddingProvider, manifest: Manifest, entries: Iterable[Entry]
) -> Manifest:
    """Write at least one entry as the rows of a build that the catalog lists as building, and give its final manifest.

    The rows are finished and counted, but the build is not complete before the catalog says so.
    """
    writer = _Writer(collection, provider, manifest)
    for number, batch in enumerate(batched(entries, _BATCH), 1):
        writer.add(batch)
        if number % _REPORT == 0:
            collection.notify('index_embedding_progress', {'build_id': manifest.build_id, 'records': writer.records})
    collection.store.finish(manifest.build_id)
    finished = writer.finished()
    collection.require_rows(finished)
    _tell_shortened(collection, finished)
    _tell_empty(collection, finished)
    _tell_empty_sources(collection, finished, writer.sources)
    return finished


def _tell_shortened(collection: Collection, finished: Manifest) -> None:
    if finished.shortened is not None and any(finished.shortened.kinds.values()):
        collection.notify('index_texts_shortened', {'build_id': finished.build_id, **asdict(finished.shortened)})


def _tell_empty(collection: Collection, finished: Manifest) -> None:
    """A kind without any text can be a wrong path in a source file."""
    without = [name for name, number in (finished.texts or {}).items() if not number]
    if without:
        collection.notify('index_kinds_without_texts', {'build_id': finished.build_id, 'kinds': without})


def _tell_empty_sources(collection: Collection, finished: Manifest, sources: set[str]) -> None:
    absent = [release.source for release in finished.releases if release.source not in sources]
    if absent:
        collection.notify('index_sources_without_records', {'build_id': finished.build_id, 'sources': absent})


def _asked(provider: EmbeddingProvider, texts: list[str]) -> list[bool] | None:
    """Which of the texts the model shortened, if the provider can say it."""
    answers = provider.shortened(list(texts))  # its own list, which it may change
    answers = None if answers is None else _own_answers(texts, answers)
    _require_identity(provider)  # again, because a provider may load its tokenizer only for this question
    if answers is None:
        return None
    _require_one_for_each(texts, answers)
    return [bool(answer) for answer in answers]


def _own_answers(texts: Sequence[str], answers: object) -> list[bool]:
    try:
        found = iter(cast('Iterable[bool]', answers))
    except TypeError:
        raise IndexCompatibilityError('Embedding provider gave no list that says whether texts are shortened') from None
    return list(islice(found, len(texts) + 1))  # it could have no end


def _require_one_for_each(texts: Sequence[str], answers: Sequence[object]) -> None:
    if len(answers) != len(texts):
        raise IndexCompatibilityError(
            'Embedding provider answered for an unexpected number of texts whether they are shortened'
        )
    # NumPy calls its own type `bool` too. A length or a None for one text would be counted as a yes or a no.
    if any(type(answer).__name__ != 'bool' for answer in answers):
        raise IndexCompatibilityError('Embedding provider answered neither true nor false whether a text is shortened')


def _create(collection: Collection, manifest: Manifest, embedding: Embedding) -> None:
    layout = Layout(
        attributes=manifest.profile.attributes, dimensions=embedding.dimensions, similarity=embedding.similarity
    )
    collection.store.create(manifest.build_id, layout)
    # Whoever discarded the build before this moment removed nothing, so the builder has to notice it.
    build = collection.read().builds.get(manifest.build_id)
    if build is None or build.state != 'building':
        raise IndexStateError(f'Build {manifest.build_id} was discarded while it began')


def require_kept_model(provider: EmbeddingProvider, before: Embedding) -> Embedding:
    """The model must be the same after it has embedded. It may know its revision only then.

    Use what this gives, because another reading could already be that of another model.
    """
    after = embedding_of(provider, before.dimensions)
    revision = after.revision if before.revision is None else before.revision
    if after != replace(before, revision=revision):
        raise IndexCompatibilityError('The model changed while it was used; repeat the call')
    return after


def of_one_model[Row](
    provider: EmbeddingProvider, before: Embedding, vectors: Iterable[Sequence[float]], own: Callable[..., Row]
) -> tuple[list[Row], Embedding]:
    """An own copy of each vector, and the one model that gave them all. It may say its revision only while it embeds.

    Go on from this model, because ``before`` with an unknown revision would accept every later one.
    """
    model, rows = before, list[Row]()
    for vector in vectors:
        model = require_kept_model(provider, model)
        # Now, because a library can fill one array again for each text.
        rows.append(own(vector))
    return rows, require_kept_model(provider, model)


def _embed(provider: EmbeddingProvider, texts: list[str]) -> tuple[list[bytes], Embedding]:
    before = embedding_of(provider, 0)
    given = provider.embed(list(texts))  # its own list, which it may change
    try:
        found = iter(given)
    except TypeError as error:  # a provider can break its type
        raise IndexCompatibilityError('Embedding provider returned no vectors') from error
    vectors, model = of_one_model(provider, before, islice(found, len(texts) + 1), vector_bytes)  # it could have no end
    if len(vectors) != len(texts):
        raise IndexCompatibilityError('Embedding provider returned an unexpected vector count')
    _require_one_width(set(map(len, vectors)))
    _require_vectors_of_their_own(provider, texts, vectors)
    return vectors, model


def _shared(texts: list[str], vectors: list[bytes]) -> dict[bytes, list[str]]:
    """Each vector of several different texts with these texts, in the order in which each was there last."""
    holders: dict[bytes, dict[str, None]] = {}
    for text, vector in zip(texts, vectors, strict=True):
        same = holders.setdefault(vector, {})
        _ = same.pop(text, None)
        same[text] = None
    return {vector: list(same) for vector, same in holders.items() if len(same) > 1}


def _to_ask(same: list[str]) -> str:
    """The text whose vector is most likely wrong, if one array held them all: that array has the vector of the last."""
    *others, last = same
    return next((text for text in others if text.casefold() != last.casefold()), others[0])


def _require_vectors_of_their_own(provider: EmbeddingProvider, texts: list[str], vectors: list[bytes]) -> None:
    """Refuse an array that the provider filled again for another text: it stands for both, with the vector of the last.

    A right model can give several texts one vector too, such as ``IL-2`` and ``il-2``. So ask it for one text alone, of
    the vector whose texts differ most in more than case. One question finds most such arrays, and not all.
    """
    shared = _shared(texts, vectors)
    if not shared:
        return
    given = max(shared, key=lambda vector: len({text.casefold() for text in shared[vector]}))
    [alone], _ = _embed(provider, [_to_ask(shared[given])])
    if not is_alike(alone, given, compare_norms=provider.similarity == 'dot'):
        raise IndexCompatibilityError(
            'Embedding provider gave several texts one vector, and gives one of them alone another one. Perhaps it '
            'fills one array again for each text and returns that array several times: each text needs an array of its '
            'own, such as a copy'
        )


def _require_one_width(widths: set[int]) -> None:
    if len(widths) != 1 or 0 in widths:
        raise IndexCompatibilityError('Embedding provider returned inconsistent vector dimensions')
