# Run a store safely

This page is for the operator of a service that builds or serves a store in SQLite. The recommended setup has
two places: a store that is built on writable storage, and a copy that is served from read-only
storage. The file is called `index.sqlite3` here; the application chooses the name.

For PostgreSQL and OpenSearch, see [space and time](#space-and-time): a full disk, memory after an activation, and an activation that ends with an error.

## Publish a store

**Python interface:** `publication.publish(source, folder, ranking=...)` copies committed data into a new
`folder/index.sqlite3`, verifies the active build with that ranking, and returns `PublishedSqlite(build_id, sha256)`.
It does not evaluate again. An active sample can be published too. A missing source is a storage error without creating
the source; a destination that exists raises `FileExistsError`. Source and destination must be local paths, not server
addresses. Use separate build and serving directories: SQLite can make `-wal` and `-shm` coordination files beside a WAL
source even when it opens it read-only. If those files are absent, the publishing process needs permission to write in
the source directory; otherwise publication fails with `storage` without making a destination. A WAL source with a hard
link is refused, because the second name can hide committed data in the log.

The copy and its inner directory are flushed before installation. If the parent flush fails after the rename, `publish`
raises `storage` without a receipt. The copy is complete, but it may not survive a power failure: delete the folder and
publish again. A crash between reserving the destination and renaming can leave an empty folder. Windows and file systems
that do not support directory flush are not an error by themselves.

Serve with `SqliteStore(folder / 'index.sqlite3', published=receipt.sha256)`. The first answer waits for the digest check;
later reads check the file's identity, size and change time. A mismatch or a sidecar raises `published_changed`, even if a
streaming read already yielded some rows. Set rights before starting. Do not hard-link or change attributes of the served
file while a handle reads it: these can change the fingerprint and stop it until restart. This is not a defense against
hostile writers. Protect the file, its directory and the expected digest with permissions. A write or lease through this
mode raises `missing_capability`; a locked published read waits at most five seconds and then raises `store_locked`.
Set permissions before opening the service. Do not use a backup of the served folder that creates hard links:
link and attribute changes can alter the file's change time and make the reader refuse it. The option is Python-only;
the current deployment file and `tsi` have no publication setting.

**Manual procedure:**

1. **Build:** run the build with `umask 077`. Build, evaluate and activate in the build store, and
   note the build id in the manifest that `activate` returns. **Activate no other production build in between:** that would
   delete this waiting build. `upsert_records` and `tsi sample` activate too, but keep finished production builds that were
   never active. A 1.0.x writer still deletes them. Keep samples in a store of their own.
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
directory. Never copy a file over a store that exists: a service that runs would answer from the new file at once, and only a search that names its build with `pin` would notice. Keep the old directory: to go back, restart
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
| Temporary space to build and copy | Builds and the copy command need a temporary directory. `rebuild` spools stored records, and `reconcile_pages` spools downloaded records. `upsert_records` spools the records kept from the old sample and holds the supplied records in memory, even when they came from spooled pages. For a large replacement sample, use `tsi build --sample`, then `tsi activate`. |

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

- **PostgreSQL:** `IndexStorageError` with `DiskFull`. If the message speaks of a shared memory segment, the shared memory of the server is full and not the disk; a container has 64 MB of it unless you give it more. See [many searches at once](adopting.md#many-searches-at-once). The store tries a search and the end of a build once more, without parallel workers. If that fails too, the error shows what the server said both times. A build that fails is removed and cannot be continued, and the active build goes on serving. Give the server more space or [more shared memory](adopting.md#many-searches-at-once), and then build again from the start. Searches usually go on, but now and then all of them fail with it until there is space, because the server can have to write a small file for a read.
- **OpenSearch with its usual limits for the disk:** a build or an activation is refused with `429 cluster_block_exception`, and searches go on. The server lifts this block by itself, in a trial about a minute after there was space. If nothing at all is left, an activation can fail after up to a minute with `503 cluster_manager_not_discovered_exception`. If the disk fills faster than the server looks, there is no block: in 3 of 4 trials an activation failed with `500 i_o_exception`, and then every search with `503`, until up to 57 seconds after there was space. Nothing was lost.
- **OpenSearch without these limits,** as in many test setups: a build fails with `500 i_o_exception`, and then every search with `503` until there is space. Leave the limits on.

**A large catalog and a small OpenSearch:** the catalog holds the manifests and the reports of evaluations, and every process that searches reads it whole after a change. In a trial with 512 MB of heap and a catalog of 33 MB (two builds, each with five evaluations of 60 long questions), one activation ended a server of version 2.19.0 in 2 of 3 tries while 8 threads searched; with 5.5 MB it lived, and some searches were refused for a moment. Threads that share one `SemanticIndex` now read it once together; in that trial each read it for itself. An activation that also removes a build writes the catalog three times, and with 33 MB and 512 MB of heap even a small build after it ended a server of version 2.19.0. So share one index in a process, keep the evaluations few and small, and give the server at least 1 GB of heap.

If the server cannot even note that a build failed, the build stays in the list as `building`, and its rows stay too. The events `index_build_removal_pending` and `index_build_unfinished` say so. When there is space, remove it with `discard_build`.

**After an activation on PostgreSQL,** each `SemanticIndex` counts the rows of the new build before its first search there. If several threads or processes search at that moment, each of them counts. Each count at the same moment took about 15 MB of the server's memory, measured with 20,000 records. So plan its memory for as many of them as can come at once.

<a id="many-users-on-postgresql"></a>**Several users at once on PostgreSQL:** these settings affect how searches use the server.

| Setting | What it does here |
| --- | --- |
| `max_parallel_workers_per_gather` | How many helpers one search by meaning or one hybrid search may take, 2 by default. Each is a process and takes a processor. |
| `max_parallel_workers` and `max_worker_processes` | How many helpers all searches together can have, 8 each by default. Who comes later gets fewer or none, and its search takes longer. So the same search can take very different times. |
| `work_mem` | How much memory a sort or a hash in a search may take before it writes to the disk, 4 MB by default. Each search, and each of its helpers, can take it more than once. |
| `jit` | PostgreSQL can spend time compiling each large search. Try turning this off for the application's login, for example with `ALTER ROLE app_login SET jit = off`. This applies to new connections. |

- **Helpers:** give every search the same small number, and let the server have enough for all of them. Otherwise whoever comes first takes them, and the same search takes very different times. `max_parallel_workers_per_gather` and `max_parallel_workers` can be set for the login of your application alone, with `ALTER ROLE ... SET ...`, and hold for its new connections. `max_worker_processes` needs a restart of the server. The store leaves these settings as they are, with one exception: it counts rows, and repeats a search for which the server had no shared memory, without helpers.
- **One measurement, on one machine:** a development version of 1.1.0 on 31 December 2026, 213,992 records and 931,725 texts of the NCI Thesaurus, PostgreSQL 18.7 with 12 virtual processors, `max_parallel_workers` 12 and `max_worker_processes` 20, four users at once, vectors computed before. With **2 helpers for each search and `work_mem` at 4 MB**, 95 of 100 hybrid searches took at most:

    | Questions | Time, three rounds |
    | --- | --- |
    | usual, a few words | 0.53 to 0.56 s |
    | longer, whole phrases | 0.80 to 0.91 s |
    | longer, with a filter that most records pass | 0.89 to 0.97 s |
    | longer, with a filter on one semantic type | 0.35 s |

    Of the longer questions, 99 of 100 or more were answered within one second. Without helpers it was 88 to 90 of 100, and with 4 helpers and `work_mem` at 64 MB 92 to 95. With 2 helpers, 64 MB were no better than 4 MB. This is no rule: another machine, such as one with fewer processors, can be fastest with fewer helpers. Measure with your own number of users.
- **Many very common words take longer:** in the same measurement, hybrid searches made of about nine or more of the most frequent words of the index, such as "of", "the" and "1", took longer than one second with four users, up to 1.5 s with 20 of them. With up to eight, all were answered within one second.
- **Memory of a search by words:** on a build made with 1.1, the largest process of the server took 22 MB of its own with `work_mem` at 4 MB, 37 MB at 16 MB and 88 MB at 64 MB, for up to 20 very common words. The searches were not faster with more, with one user or with four. So leave `work_mem` at 4 MB for them, and plan about 25 MB for each search at the same moment, beside `shared_buffers`. With too little memory, Linux can end the whole server. Measured on 30 December 2026 with 213,992 records and 931,725 texts of the NCI Thesaurus, PostgreSQL 18.7 in a virtual machine with 5 processors (Apple silicon) and 2 GB of memory, `shared_buffers` 384 MB and no JIT. The memory of other searches was not measured.
- **A build made with 1.0** answers searches by words as before: every text that holds a word goes to your application, which ranks them. Build again with 1.1 to have the server do that.
- **Shared memory of a container:** see [many searches at once](adopting.md#many-searches-at-once).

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
`StoreLockedError` with the code `store_locked`. Repeat the step later. In WAL mode a search does not wait for an ordinary writer, but an
exclusive lock held by another program can make a search wait a little over 60 seconds before it fails. A build can
take about two minutes if a writer never lets go, because clean-up also waits. A service that needs a shorter limit
must set its own deadline; the store's 60-second lock timeout does not change.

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

`verify_active()` says whether the active build can be searched now. It reads the catalog, looks whether the build has all its rows, searches for a word that no text should hold, and looks whether vectors can be compared. From 1.1.0 on, it looks for the rows each time, and not only once for each `SemanticIndex`: [how, and what it costs](#when-to-ask). On OpenSearch it also looks whether the index is still [as the store made it](design.md#opensearch-format-1), and whether the user of `send` finds records by what they hold. **Look at `modes` too:** if the vectors cannot be compared, `verify_active()` can raise nothing and name only `lexical`.

**When to call it:** at the start of a service, regularly while it runs, and after every change of the rights, roles, masks or rules of its user. **With OpenSearch, answers can be wrong without an error between such a change and the next call:** hits can be missing, or in another order. Only a rule that hides the attributes is noticed by each search with a filter. In PostgreSQL a policy of row-level security hides nothing in silence: a search that reads such a table raises an error. [What to do if the check fails](#rule-while-running).

<a id="masked-fields"></a>**Masked fields in OpenSearch:** a role with `masked_fields` on the indexes of the collection makes searches wrong. Version 1.0.0 does not tell you: with a masked `attributes`, a filter with `any_of` found nothing or too little, and a filter with `none_of` left out nothing, so records were shown that it should hide. There was no error, and `verify_active` named all modes. Field-level security that hides `attributes` did the same if it was switched on while a service ran. **To find out with 1.0.0,** ask the administrator whether a role of the user of `send` has `masked_fields` or field-level security, or search with `any_of` for an attribute value that you know some record has: a `total` of 0 is the sign. **The way out with 1.0.0** is a user without such a rule.

From 1.1.0 on, the store looks for some records by what they hold. Tried with one masked field at a time and a new `SemanticIndex`, 120 records and 18 searches for each:

| Masked field | OpenSearch 2.19.0 | OpenSearch 3.10.1 |
| --- | --- | --- |
| `attributes`, `name`, `all_names`, `words`, `all_words` | Refused, the error names the field | Refused, the error names the field |
| `record` | Refused | Refused, the error names the field |
| `vector` | Searches by meaning and hybrid ones are refused, and `verify_active` names only `lexical` | Refused, the error names the field |
| `role` | Refused | Refused |
| `position`, `kind`, `siblings`, `records`, `fields`, `bytes` | Not noticed; all answers were right | Refused |
| `stored` | Not noticed; all answers were right | Not noticed; all answers were right |

This notices a mask, but does not prove that there is none: the store looks only at one record with an attribute and at the first ten, and `words` and `all_words` are looked for only by words of the letters `a` to `z`. If the first records have no such word, as in a collection in Greek or Chinese, a mask on these two is not looked for. A mask on everything, or on several fields, can also look like damage and end in the code `storage`.

**If a rule of OpenSearch comes while your service runs,** a search with a filter notices it at once if it hides the attributes, and is refused. On a cluster a changed role needs a moment until every node has it, and a search in this moment can still go wrong. A rule on another field is noticed only by the next `verify_active`, `activate` or `rollback`, or by a new `SemanticIndex`. Until then hits can be missing or in another order.

<a id="rule-while-running"></a>**After a check has found that the build is not whole,** the same `SemanticIndex` refuses every search of this build too, until the cause is gone. This holds for `verify_active`, `activate` and `rollback`, and on every store: for rows that are lost, for row-level security in PostgreSQL, and for masked fields, field-level and document-level security in OpenSearch. The code is `missing_capability` if the store can name the cause, and otherwise `storage`. One case is different: if OpenSearch 2.19.0 masks only the vectors, `verify_active` names `lexical` alone, searches by words go on, and the others are refused.

**What to do:** take the service out of use. If a rule is the cause, give the store a user [without such rules](index.md#where-a-store-can-live), or let the administrator remove the rule. If rows are lost, build again or go back to another build. As soon as the cause is gone, the next search checks once more and answers, without a restart. Until then each refused search makes the whole check: in a trial with 100,000 records on OpenSearch that took 10 to 30 ms, less than a search that answers. In PostgreSQL and SQLite it takes as long as the full count [below](#when-to-ask). A time limit, a lock or a server with too much to do does not lead to this. After a connection that was lost while the rows were counted, the next search makes the check once and goes on if it passes. Other `SemanticIndex` objects, also in the same process, find out by a `verify_active` of their own.

- **Use it for readiness, not for liveness.** It also fails while the store is slow, locked or overloaded. Whoever restarts all instances then makes that worse.
- **`store_timeout`, `store_locked`, `store_overloaded` and `build_state` mean "not now".** Ask again later. `build_state` from `verify_active` means that the build was replaced and removed during the call. If one of them stays, or another error comes, somebody has to look.
- <a id="when-to-ask"></a>**Do not ask more often than every few seconds, and not for each request. Keep one `SemanticIndex`, and use a pool.** The first check of each `SemanticIndex` counts every row, and so do `activate`, `rollback` and each check after one that failed. That takes seconds in a large build. So allow for it when a service starts, and do not open a new `SemanticIndex` for each probe. Later checks are quicker:

  | Store | What a later check does | Trial with 214,000 records and 1 million texts |
  | --- | --- | --- |
  | SQLite | Counts the rows in the indexes only, each time | About 0.05 s, with vectors of 768 numbers. The first check took 3 s |
  | PostgreSQL | Looks each time whether it may read every table, and counts every row again about once a minute | About 0.1 s, with vectors of 64 numbers. In trials of the readiness repairs before stored parts, the full count took 0.9 to 2.6 s, depending on the machine and its load |
  | OpenSearch | The whole check each time, with 17 requests plus one if the build has name completion | About 0.1 s, with vectors of 64 numbers |

  On OpenSearch a new handle needs one more request.

  **So a probe on PostgreSQL has to allow for the full count about once a minute.** Many platforms give a probe only 1 second, and then this one check can miss it. Give the probe a longer limit, or let the service call `verify_active` by itself once a minute and answer the probe with the last result, as long as it is not older than two minutes. If several threads or processes check at that moment, each of them counts. If the store has a `statement_timeout`, it must be longer than the count: otherwise the call ends with `store_timeout`.
- **What a later check can miss:** in PostgreSQL, rows that somebody deleted by hand less than a minute ago. In SQLite, a damaged table whose indexes are whole, and a value that somebody changed by hand. The first check of a new `SemanticIndex` counts all rows again in both stores.
  After a PostgreSQL build is finished, the readiness check counts the stored word-score rows but does not check their values; if a manual change or disk damage leaves the count unchanged, a search can rank wrongly without an error, and the remedy is to build again.
- **On OpenSearch it does not see limits of the cluster that somebody lowers later,** such as `indices.query.bool.max_clause_count`, `search.default_search_timeout` or `search.cancel_after_time_interval`: its own question is too small to meet them. The error of a search then names the setting.
- **It does not notice everything:** a column that no count needs, or an index of an SQLite file, that somebody drops by hand, shows only when a search meets the gap. Nor does it notice a value that somebody changed inside a row while the numbers of rows stayed right. In SQLite a search raises an error if the value cannot be right, such as a vector of another length, but a vector set to zeros is served without a warning.
