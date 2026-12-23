# Run a store safely

This page is for the operator of a service that builds or serves a store. The recommended setup has
two places: a store that is built on writable storage, and a copy that is served from read-only
storage. File names here are the ones of the NCIt profile.

## Publish a store

1. **Build:** run the build with `umask 077`. Build, evaluate and activate in the build store, and
   note the `build_id` that `activate` returns.
2. **Copy** the store into a new, empty directory with the Python that runs the package:

    ```bash
    umask 077
    mkdir /release/new
    python -m sqlite3 /build/nci_si.sqlite3 "VACUUM INTO '/release/new/nci_si.sqlite3'"
    ```

    If the command fails or is stopped, delete the new directory and start again. With an SQLite
    version that has the [WAL-reset bug](#sqlite-version), run no build during the copy.

3. **Check** that the copy holds the expected build: compare the printed `build_id` with the one of
   step 1. `provider` is the embedding provider of the service:

    ```python
    from pathlib import Path
    from terminology_semantic_index.index import LocalIndex
    from terminology_semantic_index.ncit import PROFILE

    print(LocalIndex(Path('/release/new'), profile=PROFILE).verify_active(provider).build_id)
    ```

    If this fails or prints another id, delete the new directory, correct the path and start again.

4. **Record** the SHA-256 of the copy (`sha256sum /release/new/nci_si.sqlite3`), and keep it where
   nobody who can change the copy can change it.
5. **Serve:** put the file into a new, empty directory on the server. The service account needs
   read permission on the file, and read and search permission (`r-x`) on the directory. It must
   own neither, because an owner can give itself write permission again. Compare the file's
   SHA-256 with the recorded one, then start the service on this directory. The directory and the
   file can be read-only, and so can the whole file system except a [temporary
   directory](#space-and-time).

**Replace a store:** publish it into another new directory and restart the service with that
directory. Never copy a file over a store that exists. Keep the old directory: to go back, restart
with it.

**Move a build store:** stop the builds, then copy and check the store with steps 2 and 3, using the
new build directory, here `/build2`, instead of `/release/new`. The engine needs write-ahead logging
to build and search at the same time, so switch the copy back to it. Run both commands in the new
directory:

```bash
cd /build2 &&
python -m sqlite3 nci_si.sqlite3 "PRAGMA journal_mode = WAL" &&
python -m sqlite3 nci_si.sqlite3 "PRAGMA journal_mode"
```

Both must print `('wal',)`, and the directory must hold no other database: with a wrong file name,
the commands create an empty database and report no error. Then check the store again as in step 3.

## Why this procedure

- **A store cannot be served from read-only storage as it is.** The engine creates it in SQLite's
  write-ahead log (WAL) mode, in which SQLite
  [needs its `-wal` and `-shm` files also for reading](https://sqlite.org/wal.html#read_only_databases).
  Without them, opening it raises `IndexStorageError` with `unable to open database file` or
  `attempt to write a readonly database`. The copy is not in WAL mode and needs no other file.
- **Why `VACUUM INTO`:** it is one command, it can run while the store is in use, and it writes
  [a consistent snapshot](https://sqlite.org/lang_vacuum.html#vacuum_with_an_into_clause) that
  includes what is still in the `-wal` file. `PRAGMA journal_mode = DELETE` needs a consistent copy
  first, and on a store in use it fails with `database is locked`.
- **A copy of the main file alone can be old.** While another connection reads, a new activation
  can exist only in the `-wal` file. In our test such a copy served the build before it, without an
  error.
- **An old `-wal` file hides a new main file.** A process that is killed leaves it behind. In our
  tests, a new store copied over the old one gave the old store's build and results, and
  `verify_active` and SQLite's `integrity_check` reported no problem. In another test the store
  could not be opened.
- **The check in step 3 is needed:** if the path of the build store is wrong, the copy command
  creates an empty file there, copies it and reports no error.
- **The copy is only for searches.** On read-only storage, `build`, `rebuild`, `upsert_records` and
  `activate` raise `IndexStorageError`. Change the build store and publish again.

## Who can change the results

Whoever can write the store file or its directory controls the search results and the evaluation
gate. In our test, a changed manifest let a build that was never evaluated be activated, and a
changed record was served. The [stored checks](index.md#stored-checks) find builds that were mixed
up and rows that were lost, not a deliberate change. For that, compare the SHA-256 before each
start, and give write permission to the build process only.

The files get their permissions from the umask of the process: with `077`, only the account that
builds can read them. The usual `022` lets every account on the host read them. The package does
not encrypt the store.

## Space and time

| Need | What to plan |
| --- | --- |
| Disk of the build store | More than four times the size of one build. The file grows to three builds (active, previous, new), plus one for each completed build that was not activated; the next activation removes those. It does not shrink, and during an activation the `-wal` file took the size of one more. This is a measurement with five builds of the same 5,000 records and no other reader, not a limit: while a search or another reader stays open, the `-wal` file keeps growing, in a test to many times the size of a build. Leave room, watch its size, and serve searches from the copy. |
| Disk for the copy | The size of all builds in the store, usually two. |
| Temporary space to serve | A search whose words match very many fields writes temporary files. Measured: up to 10 MB for one search that matched all 927,000 fields of a synthetic store. Searches that run at the same time add up. |
| Temporary space to build and copy | Creating a store, every build and sample update, and the copy command need a temporary directory; 1 MB was enough to copy a store of 280 MB. `rebuild` and `reconcile_pages` write all their records to a temporary file. |

**Temporary directory:** set `TMPDIR` to a writable directory before the process starts. SQLite and
Python both use it. On a read-only root file system, mount a small writable volume for it.

- [SQLite](https://sqlite.org/tempfiles.html#temporary_file_storage_locations) takes the first
  writable directory of `SQLITE_TMPDIR`, `TMPDIR`, `/var/tmp`, `/usr/tmp`, `/tmp` and the current
  directory. If there is none, large searches, every build and sample update, and the first opening
  of a new store raise `IndexStorageError` with `disk I/O error`, and the copy command fails with
  the same message. Small searches and activation still work.
- [Python](https://docs.python.org/3/library/tempfile.html#tempfile.gettempdir), for `rebuild` and
  `reconcile_pages`, takes `TMPDIR`, `TEMP`, `TMP`, `/tmp`, `/var/tmp`, `/usr/tmp` and the current
  directory. If there is none, they raise `FileNotFoundError`.

**Full disk:** a build stops with `IndexStorageError` and `database or disk is full`. The active
build is not lost, but searches in the build store can fail too until there is space, because SQLite
may have to create its `-shm` file. The unfinished build keeps its space until the next build or
`rebuild` removes it, which can itself fail while the disk is full. Add space and build again. Empty
files named `build-<id>.sqlite3` can stay; delete them when no build is running.

**Locks:** a write that finds the store locked by another connection waits 5 seconds, then raises
`IndexStorageError` with `database is locked`. Repeat it later. In WAL mode searches do not wait for
a writer.

## SQLite version

The version belongs to the Python that runs the package, not to the package:

```bash
python -c "import sqlite3; print(sqlite3.sqlite_version)"
```

- **Minimum:** 3.37.2. An older version is refused when a store is opened.
- **Tested:** the engine's tests pass with 3.37.2, 3.40.0 (Python 3.14 of Amazon Linux 2023), 3.46.1
  (the `python:3.14-slim` image), 3.53.1 and 3.55.0. The CI job `tests` prints its version.
- **WAL-reset bug:** SQLite describes [a rare bug](https://sqlite.org/wal.html#the_wal_reset_bug)
  that can damage a database in WAL mode when two connections write or run a checkpoint at the same
  instant. It affects 3.7.0 to 3.51.2. It is fixed in 3.51.3 and later, and in 3.44.6 and 3.50.7.
- **Amazon Linux 2023** ships 3.40.0, which is in the affected range. The change log of its package
  `3.40.0-1.amzn2023.0.10` names no fix for this bug.
- **With an affected version**, serve the published copy: it is not in WAL mode. Use the build store
  from one process and one thread at a time, and do not serve searches from it.

Not tested: network file systems, also for the read-only copy, and Windows.

## Limits on records

SQLite versions differ in how they read these values, so the package does not support them:

- **NUL characters** (`\0`) in a record key, a source or a version: a build refuses them with
  `IndexBuildError`.
- **Payloads nested deeper than 1,000 levels**, counting the payload itself as the first: the build
  accepts them, and activation can then refuse it with `IndexStateError`. Python 3.12 and 3.13 refuse
  much deeper ones, such as 20,000 levels, during the build with `RecursionError`. 3.40.0 accepts up to
  2,000 levels, the other three versions 1,000.
