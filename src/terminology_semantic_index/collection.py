"""One collection: its catalog as this handle saw it last, the steps that change it, and the removal of builds."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC
from datetime import datetime
from functools import partial
import threading
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import final
from typing import override

from .catalog import REMOVABLE
from .catalog import Catalog
from .catalog import decode
from .catalog import discard
from .catalog import encode
from .catalog import is_kept
from .catalog import removable
from .catalog import remove
from .errors import IndexStateError
from .errors import IndexStorageError
from .store import BuildGoneError
from .store import CatalogConflictError

if TYPE_CHECKING:
    from collections.abc import Generator
    from collections.abc import Mapping

    from .catalog import Manifest
    from .store import Store
    from .store import StoredCatalog

__all__ = ['Collection', 'Notify']

type Notify = Callable[[str, dict[str, object]], None]

# In seconds, for the thread that reads the catalog.
_PATIENCE = 4
# How often a step is repeated after another writer won the race.
_ATTEMPTS = 10


@final
class _Loading:
    """After a change all threads want the whole catalog at once, which can fill the memory of a small server.

    A copy has a lock of its own, so that an index can still be handed to another process.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()  # one thread can take it twice, because a signal can start a search

    @override
    def __reduce__(self) -> tuple[type[_Loading], tuple[()]]:
        return _Loading, ()

    @contextmanager
    def one_at_a_time(self) -> Generator[None]:
        """Whoever waits too long goes on too, such as in a forked process, in which nobody gives the lock back."""
        is_mine = self._lock.acquire(timeout=_PATIENCE)
        try:
            yield
        finally:
            if is_mine:
                self._lock.release()


class _Held(NamedTuple):
    version: str
    catalog: Catalog


@final
class Collection:
    """What the engine does with the catalog of a store. The rules of each step are in ``catalog``."""

    def __init__(self, store: Store, notify: Notify) -> None:
        self.store: Store = store
        self.notify: Notify = notify
        self._held: _Held | None = None
        self._loading = _Loading()

    def read(self) -> Catalog:
        """The latest catalog. It is parsed once for each version, so nobody may change it."""
        held = self._held
        version = None if held is None else self.store.catalog_version()
        if held is not None and held.version == version:
            return held.catalog
        with self._loading.one_at_a_time():
            return self._read_since(held, version)

    def _read_since(self, before: _Held | None, version: str | None) -> Catalog:
        """The catalog that another thread has read meanwhile, if it has the version that this one has seen."""
        held = self._held
        if held is not None and held is not before and held.version == (version or self.store.catalog_version()):
            return held.catalog
        return self._loaded()

    def _loaded(self) -> Catalog:
        stored = self.store.read_catalog()
        if self._is_missing(stored) or stored is None:
            raise self._absent()
        return self._parsed(stored)

    def _parsed(self, stored: StoredCatalog) -> Catalog:
        try:
            catalog = decode(stored.document)
        except IndexStorageError as error:
            error.location = self.store.location
            raise
        self._held = _Held(stored.version, catalog)
        return catalog

    def exists(self) -> bool:
        return not self._is_missing(self.store.catalog_version())

    def _is_missing(self, found: object) -> bool:
        """Raise if it was there before: a lost collection is not begun anew without a word."""
        if found is None and self._held is not None:
            raise self.damage('The collection has disappeared')
        return found is None

    def _absent(self) -> IndexStorageError:
        """There is none at this place, such as before the first build. One that was read before is damage instead."""
        location = self.store.location
        other = ', or it was lost and this role may not read `indices:monitor/stats*`'
        reason = other if location.startswith('OpenSearch') else ''
        return IndexStorageError(f'The collection does not exist{reason}', location=location, code='no_collection')

    def damage(self, message: str) -> IndexStorageError:
        return IndexStorageError(message, location=self.store.location)

    def step(self, change: Callable[[Catalog], Catalog], *, creates: bool = False) -> tuple[Catalog, Catalog]:
        """Change the catalog, and give it from before and after. A step that changes nothing was done before.

        If another writer replaced the catalog meanwhile, the step is repeated on the new one, with all its checks.
        """
        for _ in range(_ATTEMPTS):
            stored = self._stored(creates)
            before = Catalog() if stored is None else self._parsed(stored)
            after = change(before)
            if after == before or self._try_replace_catalog(encode(after), stored):
                return before, after
        raise CatalogConflictError(f'Other writers changed the catalog {_ATTEMPTS} times meanwhile; try again')

    def _stored(self, may_be_missing: bool) -> StoredCatalog | None:
        stored = self.store.read_catalog()
        if self._is_missing(stored) and not may_be_missing:
            raise self._absent()
        return stored

    def _try_replace_catalog(self, document: str, stored: StoredCatalog | None) -> bool:
        try:
            _ = self.store.replace_catalog(document, None if stored is None else stored.version)
        except CatalogConflictError:
            return False
        return True

    def require_rows(self, manifest: Manifest) -> None:
        """Refuse a build that holds other numbers of rows than it had when it was completed."""
        build_id = manifest.build_id
        try:
            counts = self.store.counts(build_id)
        except BuildGoneError as error:
            build = self.read().builds.get(build_id)
            if build is None or build.state in REMOVABLE:
                raise
            raise self.damage(f'The store has lost build {build_id}') from error
        if counts != manifest.counts:
            raise self.damage(f'Build {build_id} has lost rows since it was completed')

    # Removal

    def remove_leftovers(self, catalog: Catalog) -> tuple[str, ...]:
        """Delete the rows of every superseded or discarded build, and give the builds for which that failed.

        It takes the catalog that a step gave, so that no failure to read it again hides the success of the step.
        """
        failures = self._failed_removals(removable(catalog))
        self._report(failures)
        return tuple(failures)

    def _failed_removals(self, initial_candidates: list[str]) -> dict[str, Exception]:
        if not initial_candidates:
            return {}
        try:
            confirmed = self._rewrite_catalog()
        except (IndexStorageError, IndexStateError) as error:
            return dict.fromkeys(initial_candidates, error)
        failures: dict[str, Exception] = {}
        for build_id in removable(confirmed):
            if error := self._try_remove(build_id):
                failures[build_id] = error
        return failures

    def _rewrite_catalog(self) -> Catalog:
        """The catalog, written once more as it is.

        A server can show a change that it could not write to its disk, and lose it later. What such a change
        superseded can be the build that serves then. This write succeeds only if every change before it is kept.
        """
        for _ in range(_ATTEMPTS):
            stored = self._stored(may_be_missing=False)
            if stored is not None and self._try_replace_catalog(stored.document, stored):
                return decode(stored.document)
        raise CatalogConflictError(f'Other writers changed the catalog {_ATTEMPTS} times meanwhile')

    def _try_remove(self, build_id: str) -> Exception | None:
        try:
            self.store.remove(build_id)
            _ = self.step(partial(remove, build_id=build_id))
        except (IndexStorageError, IndexStateError) as error:
            return error
        return None

    def _report(self, failures: Mapping[str, Exception]) -> None:
        if failures:
            reasons = {build_id: str(error) for build_id, error in failures.items()}
            self.notify('index_build_removal_pending', {'build_ids': list(failures), 'reasons': reasons})

    def tidy(self) -> None:
        """Before a build: give up builds with a dead builder, report those of which nobody knows, remove leftovers."""
        if not self.exists():
            return
        for build in self.read().builds.values():
            if build.state == 'building':
                self._look_after(build.manifest)
        _ = self.remove_leftovers(self.read())

    def _look_after(self, manifest: Manifest) -> None:
        abandoned = self.store.is_abandoned(manifest.build_id)
        if abandoned:
            _ = self.step(partial(_discard_unfinished, build_id=manifest.build_id))
        elif abandoned is None:
            age = datetime.now(UTC) - datetime.fromisoformat(manifest.started_at)
            self.notify(
                'index_build_unfinished',
                {
                    'build_id': manifest.build_id,
                    'started_at': manifest.started_at,
                    'age_seconds': round(age.total_seconds()),
                },
            )

    @contextmanager
    def giving_up(self, build_id: str) -> Generator[None]:
        """Discard the build and delete its rows if the block fails, also after an interrupt.

        An error of the clean-up does not replace that of the block, but is added to it as a note. Another interrupt
        ends the clean-up at once; the next build finds what is left.
        """
        try:
            yield
        except BaseException as error:
            try:
                self._give_up(build_id)
            except Exception as second:
                error.add_note(f'The clean-up failed too: {type(second).__name__}')
            raise

    def _give_up(self, build_id: str) -> None:
        try:
            _ = self.step(partial(_discard_unserved, build_id=build_id), creates=True)
            failure = self._try_remove(build_id) if self._confirm_removable(build_id) else None
        except (IndexStorageError, IndexStateError) as error:
            failure = error
        if failure is not None:
            self._report({build_id: failure})

    def _confirm_removable(self, build_id: str) -> bool:
        """Whether the confirmed catalog says that nobody needs the rows of a build that failed.

        Another process can have activated it already. What one undid can be seen now, and be lost later.
        """
        if not self.exists():
            return False
        build = self._rewrite_catalog().builds.get(build_id)
        return build is None or build.state in REMOVABLE


def _discard_unfinished(catalog: Catalog, build_id: str) -> Catalog:
    """Its builder may have completed it since the catalog was read."""
    build = catalog.builds.get(build_id)
    return discard(catalog, build_id) if build is not None and build.state == 'building' else catalog


def _discard_unserved(catalog: Catalog, build_id: str) -> Catalog:
    """Another process, or the last step of the build itself, can have made it active."""
    return discard(catalog, build_id) if build_id in catalog.builds and not is_kept(catalog, build_id) else catalog
