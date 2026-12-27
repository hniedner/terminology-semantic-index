# Adopt this package

This page lists what an application must supply, what stays the same after version 1.0.0, and what the package does not do.

## What the application supplies

1. **Records:** `SourceRecord` values, the `SourceRelease` that they come from, and a
   [profile](index.md#profile-and-records) that says how their texts are used. A [source file](index.md#source-files)
   can supply all three.
2. **An embedding provider** that reports its identity as the
   [contract](index.md#embedding-provider) says. Set the model, its source and its parameters there:
    - Set pooling, normalisation, maximum length and any prefix for records or queries explicitly. A
      library default can change with an upgrade, and the vectors then change under the same revision.
    - Report the public name of the model, not a path.
    - Build the revision from the version of the weights and these settings.
    - A model loaded from a copy may report the revision of the original only after every file that the
      library loads was compared with a known hash: weights, configuration, vocabulary and tokenizer.
3. **An evaluation set** for this terminology, model and ranking. The package has none. If operators
   can choose the model, they must also be able to supply its set: without one, a production
   build cannot be activated.
4. **Error handling:** `IndexStorageError` means that the store cannot be used. If another connection locks it at
   the moment, it is a `StoreLockedError`, and the same call can succeed later. If a time limit or a person stopped it, it is a `StoreTimeoutError`. A search changed nothing, so it may be asked again, **once and after a pause.** If it is stopped again, the limit is too short or the server has too much to do: do not repeat it in a loop, because OpenSearch goes on working after `send` gave up. **After a step that writes, such as `build` or `activate`, look at the state first (`list_builds()`, and `get_active_manifest()` for the build that serves),** because nobody knows whether the step was done. Its `location` names the file or schema. Its message can hold a path;
   `public_message` does not.
5. **A limit of its own on the length of queries.** The [overview](index.md#search) gives measured
   times. In SQLite nothing stops a search that runs, so a timeout of the application does not end its work. For PostgreSQL, your
   function `connect` can set `statement_timeout`, which ends a statement that takes longer. It does not bound the whole search, which sends more than one statement and ranks in Python afterwards. The search then raises `StoreTimeoutError` with the code `store_timeout`. Use a `connect` without this limit to build, because it ends long statements of a build too.

   **`connect` returns a connection of the Python DB-API,** such as of psycopg 3, psycopg2 or pg8000, or `engine.raw_connection()` of SQLAlchemy. The connections of asyncpg and the asynchronous ones of psycopg do not fit.

   **The safest way is an option of the connection,** which no rollback undoes. pgvector often has a schema of its own, which the connection then has to name too, here `vectors`:

   - Not through PgBouncer, see below.
   - psycopg and psycopg2: `connect(address, options='-c statement_timeout=5s -c search_path=vectors')`
   - pg8000: `connect(..., startup_params={'statement_timeout': '5s', 'search_path': 'vectors'})`

   **If you use `SET`, commit it.** The store refuses a connection in the middle of a transaction, because it would have to undo what was set there. Every query in `connect` opens a transaction, also a check whether the connection is alive, or `register_vector` of pgvector with psycopg2.

   **No policy of row-level security may apply to the role of the index,** neither on the tables of a build nor on `catalog` and `builds`. The store sets `row_security = off` in each transaction, so PostgreSQL raises instead of hiding a row: `IndexStorageError` with the code `storage`, and the message names the table. This also hits a policy that hides nothing, and a table with row-level security and no policy. It does not hit
   the owner of the tables, unless the table says `FORCE ROW LEVEL SECURITY`, a role with `BYPASSRLS` or a superuser. So remove the policy from these tables, or use one of these roles. Who may see what
   belongs in your service, as a [filter](index.md#search) that it sets itself, or in one collection for each group.

   **Rights: a role that `connect` sets can still be lost without a sign, and the search then runs with more rights than you meant.** The safest way is a login of its own that has only these rights. Otherwise:

   - **Commit in the same function that sets,** also if a pool calls it: the `creator` of `create_engine`, a listener for the event `connect` of SQLAlchemy, or `configure` of psycopg_pool. SQLAlchemy uses the first connection of a `creator` itself and rolls back, so what was not committed there is gone before the store sees the connection, **and nothing is refused.** A listener is refused each time, unless something else has used the connection before; and psycopg_pool never lends a connection that `configure` left open, so the store waits for one in vain.
   - **A wrapper of your own around a connection must show its state:** pass on `info` of psycopg and psycopg2, or `_in_transaction` of pg8000. Otherwise the store cannot see an open transaction, and undoes it.
   - **Use `SET` and not `SET LOCAL`,** and `set_config(..., false)` and not `set_config(..., true)`. The local ones end with the commit, and the store cannot see that they were there.
   - **Do not rely on `SET` behind a pooler that lends a server connection for one transaction,** such as PgBouncer in transaction mode. There a committed `SET` can be missing in the next transaction, or stay for somebody else. With psycopg 3 also give `prepare_threshold=None` to `connect`: it prepares statements on one server connection and would use them on another. PgBouncer refuses a connection with options such as `statement_timeout`, **in session mode too.** Do not allow them with its setting `ignore_startup_parameters`: the connection then works, and the limit is dropped without a sign. Set them for the role: `ALTER ROLE reader IN DATABASE terms SET statement_timeout = '5s'`. It holds only for new connections to the server, so let PgBouncer make new ones after that (`RECONNECT`). Tried with PgBouncer 1.26.2 in transaction mode and psycopg, psycopg2 and pg8000.
   - **Do not `SET` a role or a tenant on a connection of a pool that others use too.** What was committed stays on the connection for its next user, who then has these rights and limits. Give the store a pool of its own, with the options of the connection or a login of its own.

   **Check it once with the finished `connect`,** as the store would find it: call `connect()`, then `rollback()`, and ask `SHOW statement_timeout` and `SHOW role`. Do this on a second connection of a pool too. **Behind a pooler for transactions this check proves nothing about a `SET`:** it can say that all is well while other clients already have your role and your limit.

   An example with a time limit, for connections that nobody else uses:

   ```python
   import psycopg


   def connect():
       connection = psycopg.connect('postgresql://reader@db.example.org/terms')
       try:
           cursor = connection.cursor()
           cursor.execute("SET statement_timeout = '5s'")
           cursor.execute('SET search_path = vectors')  # the schema that holds pgvector
           connection.commit()
       except BaseException:
           connection.close()
           raise
       return connection
   ```

   **Pools:** `close()` has to give the connection back, as in SQLAlchemy, or in `ConnectionPool` of psycopg_pool with `close_returns=True`. The pools of psycopg2 and `NullConnectionPool` of psycopg_pool do not fit. **If the server closes connections,** as in a restart or by a time limit, a search on a lost one fails with the code `storage` or `store_timeout`, and the pool makes a new one after that. So a few searches can fail, at most one for each connection of the pool. **Behind PgBouncer it can be hundreds:** after a failed login it waits 15 seconds before it tries again, and refuses every connection meanwhile. In a trial with a restart of 3 seconds and 4 threads, about 350 searches failed in 12 seconds, and 27 at most in 1 second with `server_login_retry = 1`, a setting of PgBouncer. **Do not give psycopg_pool its own `check`:** it finds lost connections, but the pool then waits 1, 2, 4 and more seconds after each. After a restart of the server the first search took 7 seconds with a pool of 4 connections and 15 with 5, and with 8 it failed after the 30 seconds of the pool. If no search may fail because its connection was lost before it began, look at it in `connect`, as in the example below, or use `pool_pre_ping=True` of SQLAlchemy. Tried with psycopg 3.3.11 and psycopg_pool 3.3.4. SQLAlchemy and psycopg_pool lend connections without a transaction, with one exception: **SQLAlchemy with pg8000 and `pool_pre_ping=True`** leaves one open after its check. Call `rollback()` on that connection
   in `connect`, as in the second example below, and only after you have committed what you set. **If `connect`, or a `creator`, fails after it took a connection, it must give it back or close it itself:** the store never saw it, and its place in the pool stays taken as long as a log or an error tracker keeps the error. If the store refuses a connection, it tells SQLAlchemy to forget it (`invalidate`), so the next one is refused too until `connect` is right. A pool of another kind may lend the refused connection again, without the settings. A driver other than psycopg, psycopg2 and pg8000 may not show its state. Then the store undoes an open transaction without a sign, so commit there with special care.

   ```python
   import psycopg
   from psycopg_pool import ConnectionPool

   pool = ConnectionPool('postgresql://reader@db.example.org/terms', close_returns=True, open=True)


   def connect():
       while True:
           connection = pool.getconn()
           try:
               ConnectionPool.check_connection(connection)
               return connection
           except psycopg.OperationalError:
               pool.putconn(connection)  # it is lost, and the pool makes a new one
           except BaseException:  # such as Ctrl-C
               pool.putconn(connection)
               raise
   ```

   ```python
   import sqlalchemy

   engine = sqlalchemy.create_engine('postgresql+pg8000://reader@db.example.org/terms', pool_pre_ping=True)


   def connect():
       connection = engine.raw_connection()
       try:
           connection.rollback()  # pg8000 is in a transaction after the check of the pool
       except BaseException:
           connection.invalidate()  # it is lost, and the pool makes a new one
           connection.close()
           raise
       return connection
   ```

   For OpenSearch, a time limit in `send` ends the wait of the application, not the work of the server. Let `send` raise a `TimeoutError` then, so that the error is a `StoreTimeoutError`. `http.client` does so; some other clients have an error of their own for it. **A page with more than 5 MiB of payloads takes several requests,** and waits for up to 7 seconds before a request if the memory of the server is full. If the server is still full, the page ends with `store_overloaded`, also after most of it was read. The same call can succeed later. If a page must not take longer than a certain time, keep the time of its end in `send` and raise the `TimeoutError` for every request after it. **Set this end 4 seconds earlier than you need it:** the store does not call `send` while it waits, so a waiting page can end up to 4 seconds late. Also give each request no more than the time that is left.

   **Which limits are a `StoreTimeoutError`:** `statement_timeout`; the limits of a search that OpenSearch has itself; a status 408 or 504, such as of a proxy; and the time to wait for a connection, or for one of a pool, with psycopg, psycopg_pool, SQLAlchemy and pg8000.
   A limit after which PostgreSQL closes the connection, such as `transaction_timeout` or `idle_session_timeout`, is one only with psycopg. psycopg2 and pg8000 say no more than that the connection was lost, and so does psycopg2 if it cannot connect in time. That is an `IndexStorageError` with the code `storage`.
6. **A test that guards the vectors:** embed a fixed text and compare it with a recorded vector within
   a tolerance, so that a dependency upgrade that changes vectors fails a test. If the provider overrides
   `embed_query`, do the same for a query.
7. **Operation:** the command [`tsi`](command.md) builds, evaluates and activates. Publish and replace stores as in [Run a store safely](operations.md), with the
   SHA-256 checked before each start. Keep samples in a collection of their own: [an activation deletes](index.md#builds) every
   other finished build that was never active, also if a sample is activated.

## Keep the coupling loose

An application that may later use a remote service, or no index at all, should depend on this package in few
places:

- **Its own interface** with the read operations it needs, in its own types.
- **One module** that implements it with this package, and no other import of the package outside the module for
  operators. Results leave it as the application's own types. It also creates the embedding provider, so
  removing the index removes the model as well.
- **One table** that translates the errors of the package into those of the application.
- **An implementation that is switched off**, chosen by a setting, which answers "not available" instead of failing to
  start.

Who can send what to the package, and what must never happen, is on a [page of its own](trust.md).

## What stays the same after 1.0.0

Version numbers follow [semantic versioning](https://semver.org). From 1.0.0 on, only a new major version may break what is listed here. Two things can break a promise in a minor version:
the repair of a security fault, if there is no other way, and the repair of a wrong ranking, see below. The notes of the version say first what breaks and what to do. Even then nothing changes silently: what is no longer allowed is refused with an error. One exception: what needs no evaluation, which is a sample, and `search_build` and `compare` for any build, uses the repaired rules at once and without an error.

**Modules that you can import,** all below `terminology_semantic_index`. Public are the names in the `__all__` of each, or only the ones that the table names, and `__version__` of the package itself:

| Module | For |
| --- | --- |
| `engine` | `SemanticIndex`, and `IndexReader`, the protocol of the read operations. A minor version can add optional arguments to these. A client or a stub of yours then still works for calls without them, but a type checker can ask you to add them. A new operation comes as a protocol of its own |
| `results` | What the operations return: `Page`, `Hit`, `Record`, `RecordSnapshot`, `Readiness`, `Activation`, `BuildStatus` |
| `catalog` | Only `Manifest`, `Embedding`, `Counts`, `Shortened` and `Pin` |
| `ingest`, `sources` | Records, releases, source files |
| `profile` | Only `Profile`, `TextKind` and `TextPolicy` |
| `embeddings` | Only `EmbeddingProvider` and `HashingEmbeddingProvider` |
| `fusion` | Only `Ranking` and `Mode`, the type of a search mode |
| `evaluation_sets` | Evaluation sets and files of questions |
| `comparison`, `exporting` | Only `difference` and `EmbeddedText` |
| `sqlite_store`, `postgres_store`, `opensearch_store` | The stores |
| `store` | Only `Store` and its optional abilities `Compacting`, `VectorSearch`, `Checking`, `Endangered` and `Waiting`, `Filter`, what a store takes and gives (`RecordId`, `RecordRow`, `FieldRow`, `Layout`, `Candidates`, `StoredCatalog`), and the errors `BuildGoneError` and `CatalogConflictError` |
| `errors` | All other errors. `IngestError` and `DuplicateKeyError` are in `ingest`; `OperatorFunctionError` appears only in the output of `tsi` |

Everything else is internal and can change with each version, also without an underscore in its name. So are the attributes `layout`, `releases` and `pages` of a `Source`: get one from `read_source` or `load_source`, not from its constructor.
A store has one of the optional abilities if it has the method of it: `compact`, `danger`, `require_vectors`, `require_as_made` or `waiting`. Do not use these names for anything else in a store of your own.
What a [candidate](https://pypi.org/project/terminology-semantic-index/#history) such as 1.0.0rc1 wrote is not covered: build it again with 1.0.0.

**What a reader can rely on.** These are the [promises to the caller](design.md#promises-to-the-caller): a build is complete or invisible, one read uses one build, a result names its
releases, and a failure that is noticed is an error and never another result. Two more things about the Python objects:

- **One index can serve several threads at once.** It then calls your functions and your provider from several threads at once. How often and from which thread they are called can change. The exception is a build store in SQLite with a version that has the [WAL-reset bug](operations.md#sqlite-version): use that from one thread at a time.
- **What the package returns can get more fields.** Read them by name, and do not unpack them. Only `RecordId` stays key and source.

**What the package never does in 1.x:** it needs no other package to be installed, except NumPy for vectors: search by meaning, evaluation, comparison and export. The driver for PostgreSQL is yours to choose. It reads no credential and opens no network
connection of its own. It runs no Python and no program out of records, stores, evaluation sets or source files; triggers and functions that somebody put into a database run there. Only a deployment file of `tsi` names functions to run, which are yours.

- **Deprecation:** a public name that is to go is first marked in a minor version, with a `DeprecationWarning` that names the new way. It goes in the next major version
  and not before.
- **JSON:** what `to_dict` gives, the reports of `evaluate` and `compare`, and the output and events of `tsi` only get more fields, and `from_dict` ignores fields that it does not
  know. A minor version can also add a value, such as a search mode, a state of a build or an event, so your code needs a case for one that it does not know.
  `from_dict` of an older version refuses a value that it does not know, with the code `unreadable_answer`. Only a search mode that it does not know is left out of a `Readiness`. `from_dict` of a later 1.x also reads what an earlier 1.x gave: a field that was added later then has a default. **So upgrade the clients first, then the service that gives the answers.**
- **`total`** of a page keeps its name and meaning: in `lexical` mode the records that pass the filter and hold one of the searched words or have the query as their exact name, in `vector` and `hybrid` mode all records that pass the filter. This holds for a call without an argument that a later version adds, such as a smallest similarity.
- **Errors:** a cause keeps its `code` and the names in its `details`, which can get more. A class can get another parent, but keeps those that it has. A new cause can have a new code. So can a part of `storage` that is told apart later, such as a full disk, with a subclass of
  `IndexStorageError`. So your code needs a case for a code that it does not know. Messages can change.
- **Events** that `on_event` gets keep their names and the names in their details. Both can get more.
- **`tsi`:** steps, arguments and [exit codes](command.md#output-and-exit-codes) keep their meaning. A new error code can appear in a class of exit codes; an existing one does not move.
- **Files** with `format = 1`, which are source files, deployment files, evaluation sets and files of questions, are read by every later 1.x. A later version can allow more keys. An older
  one refuses a file with a key that it does not know. An evaluation set stays valid: the digest of an unchanged profile and the identity of an unchanged ranking stay the same.
- **Exports** keep their three files and what they mean. `manifest.json` and the lines of `texts.jsonl` only get more fields.
- **Stored collections:** a later 1.x reads what an earlier one wrote, with the one exception under "Ranking". It can write new builds in a newer format. An older version that meets a newer format refuses it with the code
  `unsupported_format` and never misreads it. The format belongs to the whole collection: after the first build in a newer one, an older version refuses the old builds too. **So upgrade the readers first, then what builds.** A new major version can refuse the format of the one before it. Nothing is ever converted silently:
  builds are made again from the source, so keep the source.
- **Ranking:** a ranking that you use keeps its rules in all of 1.x. A better rule comes as another ranking with an [identity](design.md#identity-of-a-ranking) of its own, which you choose. So an upgrade
  does not make an admitted build need a new evaluation. For the same reason the [default weights](index.md#default-weights) of `Ranking()` change only in a major version. The exception is the repair of a wrong result, which the notes of the version announce. A result is wrong only if it does not follow the [rules](design.md#rules-for-every-store) that the documentation of that version states. A rule that could be better is not wrong. Such a repair
  changes the identity: an upgraded application refuses its production builds until they are evaluated again, with a set for the new identity. So evaluate with the new version before you upgrade what serves.
  If such a repair changes the rule for words, the builds have to be made again too: until then every search, evaluation and activation of them, also of a sample, ends with `rebuild_required`. Each manifest names its rule in `words`.
- **Scores:** the same build, query and vector of the query give the same scores and pages in one installation, that is with the same versions of everything on the same kind of processor. If your model does not give the same vector each time, records can repeat or be missing
  between two pages. With another version of this package, of NumPy, SQLite or pgvector, or another minor version of PostgreSQL or OpenSearch, the similarities and the scores by words are equal within rounding, so records
  that are that close can change places. If all similarities of a search are close together, the scaling to 0 to 1 enlarges the rounding, and scores and order can change more. A new major version of PostgreSQL or OpenSearch needs a new evaluation. Another version of Python can know more letters, so words in scripts that are
  new in Unicode can be found differently.
- **Your functions:** `connect`, `send`, `fetch`, `on_event` and the methods of your `EmbeddingProvider` are called with the same arguments in all of 1.x, and what they have to give back stays the
  same. A method that is added to `EmbeddingProvider` has a default. Names without a leading underscore are reserved for it: begin the names of your own methods and attributes with one, because a later version can give any other name a meaning.
- **Your own store:** you may [implement `Store`](#write-a-store). The interface grows only by optional abilities. A new kind of search is a protocol of its own. For a new condition of a filter, a new similarity or a new field of a row, the index asks the store whether it has that ability, and
  refuses with `missing_capability` if not. An ability is recognised by the name of its method, so the names without a leading underscore are reserved here too. Whoever writes a store supports it.
- **Versions of others:** a minor version can drop a version of Python, NumPy, PostgreSQL, pgvector or OpenSearch that its makers no longer support, and one of SQLite with a fault that can damage a store.

### Codes of errors

| Code | Class | Cause |
| --- | --- | --- |
| `invalid_query` | `IndexQueryError` | The search cannot be answered as it is asked |
| `missing_capability` | `IndexCapabilityError` | No provider, no NumPy, or a database that is too old or lacks something that the store needs |
| `no_active_build` | `NoActiveIndexError` | No build is active |
| `other_release` | `IndexReleaseError` | The pinned release is not kept |
| `build_replaced` | `IndexCursorError` | The pinned build is not served: it was removed, was never activated, or never existed. The error does not tell these apart; `list_builds()` shows a build that was never activated |
| `incompatible` | `IndexCompatibilityError` | Another model than that of the build, another profile for a sample that is to grow, or a provider whose answers do not fit |
| `unreadable_answer` | `IndexCompatibilityError` | `from_dict` cannot read the document |
| `unsupported_format` | `IndexCompatibilityError` | The collection has another format |
| `rebuild_required` | `IndexCompatibilityError` | The build holds its words by another [rule](design.md#rules-for-every-store) than that by which this version searches. Build it again, from the source or with `rebuild`. The version that made it can use it only if this version has not changed the collection yet, and the start of a build is already a change |
| `unknown_similarity` | `IndexCompatibilityError` | The similarity of the provider is neither `cosine` nor `dot` |
| `model_revision_mismatch` | `IndexModelRevisionError` | Another revision of the same model |
| `invalid_build` | `IndexBuildError` | A record or a release that cannot be built |
| `build_state` | `IndexStateError` | The build does not allow the step, or no build has this id. From `search_page`, `get_record_snapshot` or `verify_active`, which name no build: it was replaced and removed during the call, so repeat the call |
| `build_gone` | `BuildGoneError` | The build was removed meanwhile |
| `catalog_conflict` | `CatalogConflictError` | Others kept changing the collection meanwhile |
| `evaluation_required` | `IndexEvaluationError` | The build is not admitted, or a sample would replace a production build |
| `calibration_mismatch` | `IndexEvaluationError` | The evaluation set was measured for something else |
| `too_few_questions`, `not_scored`, `reports_differ` | `IndexEvaluationError` | A comparison without enough questions, or two reports that do not fit together |
| `invalid_evaluation_set` | `EvaluationSetError` | The file of a set or of questions is wrong. `tsi` says `invalid_configuration` instead |
| `invalid_configuration` | `ConfigurationError` | A source file or deployment file is wrong or lacks something; in `tsi` also an evaluation set or a file of questions |
| `invalid_record` | `IngestError` | A record of the source is refused as it is, also because an object has a key twice. Reading it again does not help |
| `invalid_page` | `IngestError` | An answer of the source is not what the source file says, or `read_page` returned no `SourcePage` |
| `invalid_release` | `IngestError` | The release that was asked for is blank, of another source, or no `SourceRelease` |
| `duplicate_key` | `DuplicateKeyError` | The pages of a source have two records with one key. `build` says `invalid_build` for a record that it gets twice |
| `incomplete_release` | `IngestError` | The pages do not add up to one release. Read it again |
| `storage` | `IndexStorageError` | The store cannot be read or written |
| `no_collection` | `IndexStorageError` | There is no collection at this place, such as before the first build. With OpenSearch it can also mean that the role may not read the statistics of the index, and so cannot tell a lost catalog |
| `store_locked` | `StoreLockedError` | Another connection locks the store. The same call can succeed when the lock is gone |
| `store_timeout` | `StoreTimeoutError` | A time limit or a person stopped the store before its end. A search may be repeated once, after a pause; after a step that writes, look at the builds first |
| `store_overloaded` | `IndexStorageError` | OpenSearch had too much to do: while a build is made also after several pauses, between the parts of a large page or an export after shorter ones, and for every other search at once. The same call can succeed later |
| `operator_function` | `OperatorFunctionError` | `tsi`: a function of yours failed |
| `invalid_call` | | `tsi`: wrong arguments, or a folder for an export that cannot be written |
| `interrupted` | | `tsi`: an interrupt from the keyboard |
| `unexpected` | | `tsi`: a failure that the package does not know, or a result that could not be written |
| `index_failure` | `SemanticIndexError` | The class of all others; not raised by the package itself |

## Write a store

What a store must do is in the docstrings of the module `store`. The conformance suite proves most of it:
[`tests/store_contract.py`](../tests/store_contract.py) in the repository, at the tag of the version that you installed. That one file is enough; it needs pytest and
NumPy. It holds the checks and no tests, so run them like this:

```python
import pytest
from store_contract import CHECKS, Subject

from my_package import MyStore


@pytest.mark.parametrize('check', CHECKS)
def test_my_store_keeps_its_promise(tmp_path, check):
    one, two = tmp_path / 'one', tmp_path / 'two'
    CHECKS[check](Subject(open=lambda: MyStore(one), other=lambda: MyStore(two), tells_abandoned=True))
```

- **`open` and `other`** give a handle on one of two collections that are empty at the start of a check. **`tells_abandoned`** says whether `is_abandoned` can answer. The other arguments of `Subject` let a check lose a record, make a write fail or act in the middle of a read. Give them if you can: without them the
  suite skips what it cannot see.
- **The suite does not prove everything.** It does not check that a version of the catalog never comes back after an old copy was restored (so do not count versions: use a random id), that another process sees a lease, or what `compact` keeps. A later suite
  can be stricter where it missed a promise.
- **Do not inherit from `Store`.** A method that you forget would then exist and return `None`.
- **`tsi` knows only the three stores** of the package. Build, evaluate and activate with a program of your own.

## What fits, and what does not

Check this list before you choose the package or a store. "Later" says what lifting a limit would take.

**What it is**

| Limit of 1.0.0 | Reason | Later |
| --- | --- | --- |
| It is a library with a command. It has no HTTP service, no sign-in and no access control of its own | Who may ask belongs to your application, who may write to the rights in the database | |
| The interface is synchronous. An asynchronous application calls it in a thread, such as with `asyncio.to_thread`. With SQLite the searches of one process share one processor: several at once take about as long as one after the other, and none has to wait until another one has ended | One interface for every store | A second interface |
| A search that runs cannot be cancelled by a call. In SQLite nothing stops it. For PostgreSQL and OpenSearch your functions `connect` and `send` can set a time limit | | |
| A build is made whole, from complete releases. No record of it can be added, changed or removed. Only a sample can grow, and it is written anew for that | One read must never see half of a change | |
| One collection has one set of sources. Other sources need another collection | A build is one release of each source | |

**Search**

| Limit of 1.0.0 | Reason | Later |
| --- | --- | --- |
| No approximate vector search. Every vector that passes the filter is compared, so time and memory grow with the build. [Measured times](#size-and-time) are below | Results are exact and repeatable | Possible inside a store, as another ranking |
| Similarity by `cosine` or `dot` only | Most text models use one of them | An optional ability of a store |
| One dense vector for each text; no sparse vectors and no several vectors for one text | The rows of a store have one place for a vector | An optional ability of a store and a new kind of ranking |
| One rule to rank: words and vector, each with a weight that you choose, or one of them alone | A rule must be measured before it serves | Another rule after it won a [comparison](index.md#comparing-rankings) |
| One way to split words, which does not split scripts without spaces, such as Chinese. **Vowel signs separate words,** as in Hindi, Thai, and Hebrew or Arabic with points: such a word falls into pieces, often single letters, and a search by words can find another word with the same score. For these scripts search in `vector` mode, or for the exact name | All stores must find the same words | Another analyser with its own name in the identity |
| A filter names values that a record must have one of, or must not have. It has no ranges | | An optional ability of a store |
| An evaluation set is valid for one store and ranking. A new major version of PostgreSQL or OpenSearch needs a new one | Each gives other scores | |

**Data**

| Limit of 1.0.0 | Reason | Later |
| --- | --- | --- |
| A text comes from one path of the source. Joined fields or a template need records that you make in Python, or a file that was prepared before | The package invents no text | A template in the source file |
| A text that is longer than the model takes is shortened by the provider | The package does not know the model. The manifest [counts such texts](index.md#embedding-provider) if the provider can tell | |
| Key and source of a record have at most 2,048 bytes together. A longer one is refused | What all stores can index | |
| The name of an attribute has 1 to 64 ASCII letters, digits, `-` and `_`, so no blank | It stands as it is in every store | |
| A profile has at most 127 kinds of text | A store keeps the kind in a small number | |
| A word of more than 255 characters is not found by words. The manifest counts them | As above | |
| No text holds a NUL character or half of a surrogate pair. A record with one is refused | PostgreSQL cannot store them | |
| The different words of one text have about 1 MB together in PostgreSQL, such as 100,000 words. A build with more in one text is refused there | PostgreSQL's type for words (`tsvector`) has this limit | |
| One write to PostgreSQL holds the vectors of 64 records, and a message to PostgreSQL has at most 1 GB. About 1,500 embedded texts in each of 64 records in a row, with 768 numbers in a vector, would be more, and so would payloads above about 16 MB in each of 64 records in a row. This is calculated and not measured | The records are written in groups | Smaller groups |
| The texts of one record are not limited, and a search reads all texts of a candidate. The window of OpenSearch bounds the records (1,000 by words and 1,000 by vector), not their texts. **What counts is the number of texts of all candidates together,** also for a page of one. Measured on OpenSearch 3.10.1, for a search by words and a hybrid one: 20,000 texts (1,000 records with 20 each) 0.3 s and 0.5 s, 40,000 texts 0.4 s and 0.8 s, and, on another machine, 400,000 texts (200 records with 2,000 each) 6 s and 14 s, with answers of 71 MB and 142 MB | A record has the score of its best text, and the scale of the scores comes from all of them | |
| The payloads of a page are not limited. On OpenSearch **the payload times the `limit` must be small against the heap of the server,** or the page ends with `store_overloaded`. Measured on 3.10.1 with 512 MB of heap, payloads of 1 MB and 5 seconds between two searches, five pages of each size: pages of 25, 50 and 100 took about 1 second, and pages of 250 took 6 to 21 seconds, because the search waited until the server had freed its memory. In other runs that was also so for some pages of 100, which then took up to 16 seconds. On 2.19.0 with the same heap 16 of 38 pages of 100 waited, and pages of 250 took up to 25 seconds. **So keep a page below about a fortieth of the heap:** with 512 MB that is 12 records of 1 MB. Take still smaller pages where other searches read large payloads at the same time. **While a page of 50 or more runs and right after it, the server sometimes refuses every other request too, also small ones, for up to 5 seconds at a time, and on a long page several times** | One request reads at most 5 MiB, but the server frees the memory of it later | |
| A query has at most 10,000 characters, and its first 64 words are searched | Bounds the work of a search | |
| A filter has at most 65,536 values, all attributes together, also on a store that could take more | So many more can end a small OpenSearch, and every store answers the same searches | An attribute of the records in place of a long list |
| A filter has at most 500 attributes | SQLite and OpenSearch cannot take a condition of about 1,000 parts | |
| Stores that an earlier engine wrote, before 1.0.0rc1, are refused. Build again from the source | | |

**Stores**

| Limit of 1.0.0 | Reason | Later |
| --- | --- | --- |
| SQLite: a local disk, no network file system | Its write-ahead log needs shared memory | |
| PostgreSQL: the primary server, no replica | A replica can lag behind | |
| OpenSearch: tested with the security plugin and two nodes, not on Amazon OpenSearch Service. Ties between two copies follow the rule of the query; this was not tested with copies that number their documents differently | | A test there |
| OpenSearch: only the first 1,000 records of a search by words and by vector compete, and only the first 1,000 results can be read. [Measured](#size-and-time): searches by meaning lose nothing by it, the others 2 to 5 of 100 records | Bounds the work of a request | A larger window, as another ranking |
| OpenSearch: one primary shard for each build | The weight of a word is counted for each shard | Counting over all shards inside the store |
| OpenSearch: no instances with segment replication (OR1, OR2, OM2, OI2) | A copy can lag behind | Wait until every copy has caught up |
| OpenSearch: no compatibility mode | The server then does not say that it is OpenSearch | |
| OpenSearch: no Serverless | It has no refresh, and takes no ids of our own | Another store |
| OpenSearch: inline scripts must be allowed | With the function of the plugin, scores on 3.10.1 moved a little after the server started; the cause is not known | That function, or approximate search |

## Size and time

Measured once on 23 December 2026 with a whole release of the NCI Thesaurus (26.11e): 213,992 records and 931,725 texts, each with a vector of 768 numbers; 879,553 of the texts are different. The
application and the server ran on one Linux machine with 4 processors (Intel Xeon 6975P-C) and 16 GB of memory: first SQLite, then PostgreSQL 19 with pgvector 1.0, 4 GB of `shared_buffers`, its default of 2 parallel workers for a query and the driver pg8000, then OpenSearch 3.10.1 with a
heap of 4 GB. The server and the files of one store were removed before the next one began; the page cache was not emptied apart from that. Times are the median of 20 different
phrases, in brackets the middle half of them. They grow with the number of texts, and searches that run at the same time share the processors. Another machine can need twice as long: the
same build in SQLite took between 1.6 and 3.2 minutes on three of them.

| | SQLite | PostgreSQL | OpenSearch |
| --- | --- | --- | --- |
| Build, without the time of the model | 3 minutes | 8 minutes | 10 minutes, 3 of them to free space |
| Size of one build | 3.9 GB | 4.5 GB | 3.1 GB |
| Space on the disk at most during the build | 4.3 GB | 6.0 GB | 13 GB, on another machine 14 GB |
| Search by words | 0.4 s (0.03 to 0.5) | 2.1 s (0.2 to 2.6) | 0.1 s (0.1 to 0.1) |
| Search by meaning | 2.3 s (2.3 to 2.3) | 1.4 s (1.4 to 1.5) | 1.3 s (1.3 to 1.3) |
| Hybrid search | 2.6 s (2.3 to 2.6) | 2.9 s (1.5 to 3.3) | 1.4 s (1.4 to 1.4) |
| Hybrid search with a filter that keeps 55 % of the records | 2.0 s (1.9 to 2.1) | 1.8 s (1.1 to 2.0) | 0.9 s (0.9 to 0.9) |
| Hybrid search with a filter that keeps 11 % | 0.5 s (0.5 to 0.6) | 0.8 s (0.6 to 0.8) | 0.3 s (0.2 to 0.3) |
| Export of all vectors | 16 s | 2 minutes | 3 minutes |
| Memory of the application at most, before and after a hybrid search | 59 and 148 MB | 63 and 207 MB | 59 and 68 MB |

- **SQLite is fastest when the operating system can hold the file in memory**, beside the memory of the application. Without a filter, a search by meaning and a hybrid search read all vectors of the build,
  from the disk if they are not in memory any more. On another computer with 16 GB, where other programs left too little room for the file of 7.7 GB, searches by meaning of the same records took 7.2 to 7.4 s and hybrid searches 7.6 to 7.7 s
  on 27 December 2026 (medians of 30 questions in two rounds). That includes about 0.23 s for the vector of the question, but not the loading of the model; about 3 s were time of the processor.
- **The driver for PostgreSQL seems to matter more than parallel workers for a search by meaning.** pg8000 is written in Python. In two other runs of 100 searches, half of the searches by meaning took less than 1.1 s with the
  compiled driver of psycopg, against 1.5 s with pg8000. The two ran on different machines, so a part of the difference can be theirs. 4 workers in place of 2 saved less than 0.1 s. One hybrid search in twenty
  took 3.4 s or more with either driver, because very many texts hold one of its words.
- **PostgreSQL takes longer for several clients at once, and for very common words.** OncoSpec, an application, [measured](https://github.com/hniedner/oncospec/blob/b2c4156ea7c6a969b2efdc9a5cb9e648a7d290ae/docs/evidence/s1-tsi-speed-26.11e.json) the same release on 24 December 2026, with the search code of 1.0.0rc1, PostgreSQL 18.7 and pgvector 1.0.0
  in a virtual machine with 8 processors and 24 GB of memory, and every table in memory. The settings: `shared_buffers` 8 GB, `effective_cache_size` 16 GB, `work_mem` 64 MB, 4 parallel workers for a query and no JIT. Every run made 12 searches 20 times each, three of them with a filter that few records pass,
  without the time of the model. 95 of 100 took at most:

    | | pg8000 | psycopg |
    | --- | --- | --- |
    | By meaning, one client | 0.66 s | 0.42 s |
    | Hybrid, one client | 1.30 s | 1.08 s |
    | By meaning, four clients at once | 2.25 s | 1.26 s |
    | Hybrid, four clients at once | 3.22 s | 2.04 s |

    With one client, the hybrid searches above 1 s were those for the single letter "a", which 142,113 of the texts hold ([their notes](https://github.com/hniedner/oncospec/blob/b2c4156ea7c6a969b2efdc9a5cb9e648a7d290ae/docs/DECISIONS.md)). Of each of the others, 95 of 100 took at most 0.67 s with pg8000. With the default settings of PostgreSQL, one client
    needed 0.78 s by meaning and 1.46 s in hybrid search with pg8000. So measure with your own queries and with as many clients
    as you expect.

- **The model comes on top.** On such machines, without a graphics processor, SapBERT needed about 11 minutes for a twentieth of these texts, so nearly 4 hours for all.
- **All three find the same records by meaning:** of the first ten in 800 searches, OpenSearch had 1 of 8,000 records that SQLite does not have, and PostgreSQL in 160 searches none of 1,600. By words PostgreSQL
  gives the same too. OpenSearch has 2.1 % other records by words and 4.7 % in hybrid search with the default weights, because only its best 1,000 candidates compete, the scores are scaled over them alone, and it weighs words a little differently. Records whose scores are equal up to rounding can stand in another order in another store.

The repository is in a personal account. If it moves, the name on PyPI stays, and nothing changes for you.
