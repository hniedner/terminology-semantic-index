# Run a store safely

This page is for the operator of a service that builds or serves a store in SQLite. The recommended setup has
two places: a store that is built on writable storage, and a copy that is served from read-only
storage. The file is called `index.sqlite3` here; the application chooses the name.

For PostgreSQL and OpenSearch, see [space and time](#space-and-time): a full disk, memory after an activation, and an activation that ends with an error.

## Publish a store

1. **Build:** run the build with `umask 077`. Build, evaluate and activate in the build store, and
   note the build id in the manifest that `activate` returns. **Activate no other build in between, also no sample:** an
   activation deletes every other finished build that was never active, whatever its kind and `keep`, and `upsert_records` and
   `tsi sample` activate too. Keep samples in a store of their own.
2. **Copy** the store into a new, empty directory with the Python that runs the package:

    ```bash
    umask 077
    mkdir /release/new
    python -m sqlite3 /build/index.sqlite3 "VACUUM INTO '/release/new/index.sqlite3'"
    ```

    If the command fails or is stopped, delete the new directory and start again. With an SQLite
    version that has the [WAL-reset bug](#sqlite-version), run no build during the copy.

3. **Check** that the copy holds the expected build: compare the printed `build_id` with the one of
   step 1. `provider` is the embedding provider of the service:

    ```python
    from pathlib import Path
    from terminology_semantic_index.engine import SemanticIndex
    from terminology_semantic_index.sqlite_store import SqliteStore

    index = SemanticIndex(SqliteStore(Path('/release/new/index.sqlite3')), provider)
    print(index.verify_active().manifest.build_id)
    ```

    If this fails or prints another id, delete the new directory, correct the path and start again.

4. **Record** the SHA-256 of the copy (`sha256sum /release/new/index.sqlite3`), and keep it where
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
python -m sqlite3 index.sqlite3 "PRAGMA journal_mode = WAL" &&
python -m sqlite3 index.sqlite3 "PRAGMA journal_mode"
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
- **Mount the directory of a store into a container, not only its file.** SQLite keeps the `-wal` and `-shm` files beside
  it, and two containers that do not share them can miss what the other one wrote, or damage the file. A published copy is not in WAL mode and can be mounted alone. Look at the [version of SQLite](#sqlite-version) in the image too: `python:3.14-slim` had 3.46.1, which has the WAL-reset bug.
- **A store file that was read-only for a while** can stay closed for builds, because the `-wal` and `-shm` files that a
  search made beside it are read-only too. Make all three writable again.
- **The name of a store file has at most 208 bytes,** where a file system takes 255: a build makes a lock file with a longer
  name beside it. With a longer name SQLite says only `unable to open database file`, and the build can leave
  an empty file that ends with `.lease`. Delete it.
- **The copy is only for searches.** On read-only storage, every change raises `IndexStorageError`. Change the
  build store and publish again.

## Who can change the results

Whoever can write the store file or its directory controls the search results and the evaluation
gate: a changed catalog can admit a build that was never evaluated, and a
changed record is served. The [checks](index.md#checks-and-errors) find rows that were lost, not a deliberate change. For that, compare the SHA-256 before each
start, and give write permission to the build process only.

The files get their permissions from the umask of the process: with `077`, only the account that
builds can read them. The usual `022` lets every account on the host read them. The package does
not encrypt the store.

## Space and time

| Need | What to plan |
| --- | --- |
| Disk of the build store | More than four times the size of one build. The file grows to three builds (active, previous, new), plus one for each completed build that was not activated, and one for each further build that `activate` is asked to keep. It does not shrink. While a build is removed, the `-wal` file can take the size of one more, and it keeps growing while a search or another reader stays open. Leave room, watch its size, and serve searches from the copy. One build of 214,000 records with 932,000 vectors of 768 numbers takes [3.9 GB](adopting.md#size-and-time). |
| Disk for the copy | The size of all builds in the store, usually two. |
| Temporary space to serve | SQLite may write temporary files for a search whose words match very many texts. Plan some 10 MB for each search that runs at the same time. |
| Temporary space to build and copy | Builds and the copy command need a temporary directory. `rebuild`, `upsert_records` and `reconcile_pages` write all their records with their texts to a temporary file. |

**Temporary directory:** set `TMPDIR` to a writable directory before the process starts. SQLite and
Python both use it. On a read-only root file system, mount a small writable volume for it.

- [SQLite](https://sqlite.org/tempfiles.html#temporary_file_storage_locations) takes the first
  writable directory of `SQLITE_TMPDIR`, `TMPDIR`, `/var/tmp`, `/usr/tmp`, `/tmp` and the current
  directory. If it needs one and there is none, the operation raises `IndexStorageError`, and the copy command
  fails.
- [Python](https://docs.python.org/3/library/tempfile.html#tempfile.gettempdir), for `rebuild`,
  `upsert_records` and `reconcile_pages`, takes `TMPDIR`, `TEMP`, `TMP`, `/tmp`, `/var/tmp`, `/usr/tmp` and the current
  directory. If there is none, they raise `FileNotFoundError`.

**Full disk:** a build stops with `IndexStorageError` and `database or disk is full`. The active
build is not lost, but searches in the build store can fail too until there is space, because SQLite
may have to create its `-shm` file. Such a search or activation says `disk I/O error: no room for the -shm file, so the disk is probably full`. On macOS it can also say only `disk I/O error`, or `unable to open database file` if nothing at all is free. The unfinished build is removed at once if that is possible, and otherwise by the next
build; an activation may leave it. The event `index_build_removal_pending` says so. Add space and build again.
On a server a full disk looks like this:

- **PostgreSQL:** `IndexStorageError` with `DiskFull`. If the message speaks of a shared memory segment, the shared memory of the server is full and not the disk; a container has 64 MB of it unless you give it more. See [many searches at once](adopting.md#many-searches-at-once). Searches usually go on, but now and then all of them fail with it until there is space, because the server can have to write a small file for a read.
- **OpenSearch with its usual limits for the disk:** a build or an activation is refused with `429 cluster_block_exception`, and searches go on. The server lifts this block by itself, in a trial about a minute after there was space. If nothing at all is left, an activation can fail after up to a minute with `503 cluster_manager_not_discovered_exception`. If the disk fills faster than the server looks, there is no block: in 3 of 4 trials an activation failed with `500 i_o_exception`, and then every search with `503`, until up to 57 seconds after there was space. Nothing was lost.
- **OpenSearch without these limits,** as in many test setups: a build fails with `500 i_o_exception`, and then every search with `503` until there is space. Leave the limits on.

**A large catalog and a small OpenSearch:** the catalog holds the manifests and the reports of evaluations, and every process that searches reads it whole after a change. In a trial with 512 MB of heap and a catalog of 33 MB (two builds, each with five evaluations of 60 long questions), one activation ended a server of version 2.19.0 in 2 of 3 tries while 8 threads searched; with 5.5 MB it lived, and some searches were refused for a moment. Threads that share one `SemanticIndex` now read it once together; in that trial each read it for itself. An activation that also removes a build writes the catalog three times, and with 33 MB and 512 MB of heap even a small build after it ended a server of version 2.19.0. So share one index in a process, keep the evaluations few and small, and give the server at least 1 GB of heap.

If the server cannot even note that a build failed, the build stays in the list as `building`, and its rows stay too. The events `index_build_removal_pending` and `index_build_unfinished` say so. When there is space, remove it with `discard_build`.

**After an activation on PostgreSQL,** each `SemanticIndex` counts the rows of the new build before its first search there. If several threads or processes search at that moment, each of them counts. Each count at the same moment took about 15 MB of the server's memory, measured with 20,000 records. So plan its memory for as many of them as can come at once.

**An activation on PostgreSQL that ends with an error or an interrupt** can have taken place all the same, if it was stopped just after the database had kept it. Look at `get_active_manifest()`, or `tsi list`, before you repeat it.

**An activation on OpenSearch that ends with an error** may have taken place all the same, or can be seen for a moment and then be gone: the server shows a change before it has written it to the disk. The rows of the builds before it are kept: a build is deleted only after one more write has confirmed the catalog. When the server is well again, repeat `activate`, and then look at `get_active_manifest()`. An activation that returned without an error stays, unless it only repeated one that had ended with an error: such a repetition can find itself done without a write.


**A build on OpenSearch that is interrupted,** such as with Ctrl-C, can leave an empty index that neither `list_builds()` nor `tsi list` shows and that no later build removes. It holds no data, but takes a shard. To find it, while no build is running:

1. Ask the server for the indexes: `GET /_cat/indices/<prefix>-*?h=index,docs.count`.
2. **Only after that,** ask for the builds with `list_builds()` or `tsi list`. If that fails or shows no build, delete nothing.
3. An index can be deleted if its name is `<prefix>-` and 32 hexadecimal digits, it has 0 documents, and the digits are the id of no build in the list. Delete it by its whole name, never with a `*`.

The order matters: a build that is running shows 0 documents too, but it is in the list before it has an index.

**A process that is killed** during a build leaves its unfinished build and a file named `index.sqlite3.<build id>.lease`,
sometimes with a second one that ends with `-journal`. The next build removes them. A process that is killed just before it lists its build can leave an empty file of this kind,
often with its `-journal` file; delete both when no build is running.

**Locks:** a write that finds the store locked by another connection waits 60 seconds, then raises
`StoreLockedError` with the code `store_locked`. A build can take some minutes until then, because its clean-up waits for the lock too. Repeat it later. In WAL mode searches do not wait for
a writer.

## Remove a collection

Stop everything that builds, activates or searches first. Then delete the file and those beside it with the same name and `-wal` or
`-shm` at the end, the schema in PostgreSQL, or in OpenSearch the indexes `<prefix>-catalog` and `<prefix>-<build id>`. A step that is
still running could otherwise write its list of builds into a collection that was created anew. Reads of such builds fail, because their rows are gone.

## SQLite version

The version belongs to the Python that runs the package, not to the package:

```bash
python -c "import sqlite3; print(sqlite3.sqlite_version)"
```

- **Minimum:** 3.37.2. An older version is refused when a store is opened. Before 3.38 the JSON functions are an option of the build of SQLite, and the store needs them.
- **Tested:** the tests of the store pass with 3.37.2, 3.40.0 and 3.45.1, each built from its source, and in CI with the
  version that the job `tests` prints.
- **WAL-reset bug:** SQLite describes [a rare bug](https://sqlite.org/wal.html#the_wal_reset_bug)
  that can damage a database in WAL mode when two connections write or run a checkpoint at the same
  instant. It affects 3.7.0 to 3.51.2. It is fixed in 3.51.3 and later, and in 3.44.6 and 3.50.7. With an affected
  version each build begins with the event `index_store_at_risk`. A system can have repaired its SQLite without another number; the event comes there too.
- **Amazon Linux 2023** ships 3.40.0, which is in the affected range. The change log of its package
  `3.40.0-1.amzn2023.0.10` names no fix for this bug.
- **With an affected version**, serve the published copy: it is not in WAL mode. Use the build store
  from one process and one thread at a time, and do not serve searches from it.

Not tested: network file systems, also for the read-only copy, and Windows.

## Probe a service

`verify_active()` says whether the active build can be searched now. It reads the catalog, searches for a word that no text should hold, and looks whether vectors can be compared. On OpenSearch it also looks whether the index is still [as the store made it](design.md#opensearch-format-1).

- **Use it for readiness, not for liveness.** It also fails while the store is slow, locked or overloaded. Whoever restarts all instances then makes that worse.
- **`store_timeout`, `store_locked`, `store_overloaded` and `build_state` mean "not now".** Ask again later. `build_state` from `verify_active` means that the build was replaced and removed during the call. If one of them stays, or another error comes, somebody has to look.
- **Do not ask every second, and use a pool.** On a laptop with 10,000 records one call took about 5 ms in SQLite, 95 ms in PostgreSQL with a new connection for each of 7 calls of `connect`, and 27 ms in OpenSearch, where it now takes 16 requests with a new handle.
- **On OpenSearch it does not see limits of the cluster that somebody lowers later,** such as `indices.query.bool.max_clause_count`, `search.default_search_timeout` or `search.cancel_after_time_interval`: its own question is too small to meet them. The error of a search then names the setting.
- **It does not notice everything:** the rows of a build are counted once while an index is open, so rows that are lost later show only when a search meets the gap. The same holds for a column, or an index of an SQLite file, that somebody drops by hand. Nor does it notice a value that somebody changed inside a row. In SQLite a search raises an error if the value cannot be right, such as a vector of another length, but a vector set to zeros is served without a warning.
