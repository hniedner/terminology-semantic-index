"""One collection: its catalog as this handle saw it last, the steps that change it, and the removal of builds."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC
from datetime import datetime
from functools import partial
from typing import TYPE_CHECKING
from typing import NamedTuple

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

# How often a step is repeated after another writer won the race.
_ATTEMPTS = 10


class _Held(NamedTuple):
    version: str
    catalog: Catalog


class Collection:
    """What the engine does with the catalog of a store. The rules of each step are in ``catalog``."""

    def __init__(self, store: Store, notify: Notify) -> None:
        self.store: Store = store
        self.notify: Notify = notify
        self._held: _Held | None = None

    def read(self) -> Catalog:
        """The latest catalog. It is parsed once for each version, so nobody may change it."""
        held = self._held
        if held is not None and held.version == self.store.catalog_version():
            return held.catalog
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
        """There is none at this place, such as before the first build. One that this handle has read is damage instead."""
        return IndexStorageError('The collection does not exist', location=self.store.location, code='no_collection')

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
            if after == before or self._is_replaced(after, stored):
                return before, after
        raise CatalogConflictError(f'Other writers changed the catalog {_ATTEMPTS} times meanwhile; try again')

    def _stored(self, may_be_missing: bool) -> StoredCatalog | None:
        stored = self.store.read_catalog()
        if self._is_missing(stored) and not may_be_missing:
            raise self._absent()
        return stored

    def _is_replaced(self, catalog: Catalog, stored: StoredCatalog | None) -> bool:
        """Whether nobody else was faster."""
        try:
            _ = self.store.replace_catalog(encode(catalog), None if stored is None else stored.version)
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
        failures = {build_id: error for build_id in removable(catalog) if (error := self._removal_error(build_id))}
        self._report(failures)
        return tuple(failures)

    def _removal_error(self, build_id: str) -> Exception | None:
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
        # Only the catalog says whether the rows may go: another process can have activated the build already.
        try:
            _, catalog = self.step(partial(_discard_unserved, build_id=build_id), creates=True)
            failure = self._removal_error(build_id) if self.exists() and not is_kept(catalog, build_id) else None
        except (IndexStorageError, IndexStateError) as error:
            failure = error
        if failure is not None:
            self._report({build_id: failure})


def _discard_unfinished(catalog: Catalog, build_id: str) -> Catalog:
    """Its builder may have completed it since the catalog was read."""
    build = catalog.builds.get(build_id)
    return discard(catalog, build_id) if build is not None and build.state == 'building' else catalog


def _discard_unserved(catalog: Catalog, build_id: str) -> Catalog:
    """Another process, or the last step of the build itself, can have made it active."""
    return discard(catalog, build_id) if build_id in catalog.builds and not is_kept(catalog, build_id) else catalog
