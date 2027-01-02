# Changelog

Notable changes are recorded here in the [Keep a Changelog](https://keepachangelog.com/) format.

Each release section uses `## [X.Y.Z] - YYYY-MM-DD`, with a short summary followed by
`**Upgrade impact:**` and `**Security:**` lines before the grouped changes.

## [Unreleased]

## [1.2.0] - 2027-01-02

Sample updates can keep more rollback builds, and build and ranking reports give more detail.

**Upgrade impact:** existing 1.0.0 and 1.1.0 builds do not need a format migration. Upgrade processes that run
`rebuild`, `upsert_records` or `compare` before writing 1.2.0 builds that keep a copy with both name and word-search
uses; older versions can reject that field when scanning stored records. Until those processes are upgraded, keep
them on builds written before 1.2.0. Rebuild from the original input if an older build dropped the copy and you need
it for names-only word search: `rebuild` reads only the stored records and cannot recover the missing text.

**Security:** no security fix in this release. The
[1.1.0 OpenSearch access guidance](https://github.com/hniedner/terminology-semantic-index/blob/v1.1.0/CHANGELOG.md#110---2027-01-01)
still applies.

**What behaves differently without changing a call:**

| Where | What changes |
| --- | --- |
| `tsi sample` | Uses the deployment's `keep` for rollback. Refuses an active production build before release discovery. For matching releases, refuses an incompatible profile or embedding provider before fetching record pages. Different releases still start a fresh sample. |
| `upsert_records` | Checks for an active production build or incompatible same-release sample before consuming the supplied records. A same-release update preserves a known release date when the update omits it. |
| New builds | Keep a repeated text when that copy is needed for names-only word search. |
| OpenSearch | `search_page` and `search_build` no longer inherit a build's overload delays. Completion is unchanged. Hybrid ranking was already windowed; the package description now says so. |
| PostgreSQL | Orphan cleanup removes only marked word-parts tables. Unmarked tables left by earlier versions are not removed automatically. |

### Added

- `upsert_records(..., keep=...)` sets how many earlier active builds to keep for rollback; the default remains one.
- Builds emit `index_sources_without_records` when declared sources supply no records, without rejecting the build.
- Evaluation and comparison reports include `searched_query` when it differs from the original question.

### Fixed

- Conflicting pins show the pinned build's versions.
- After a late failure in `verify_active`, the next search checks the build again instead of trusting the earlier check.
- `rebuild` and `upsert_records` close the database scan if writing the temporary file fails, even if you keep the error.
- An interrupt while SQLite takes a build lease no longer leaves the stopped build looking live.
- OpenSearch compaction keeps the `store_overloaded` code and recovery instructions when the server is busy.
- Source release discovery ignores blank version or date entries but still rejects malformed or multiple nonblank entries.
- SQLite search by meaning keeps the same results when NumPy is set to raise on underflow, without changing those settings.
- Vector exports accept folder names up to the filesystem's limit without using a longer name for the temporary folder.

## [1.1.0] - 2027-01-01

1.1 adds more ways to search by words, suggestions while typing, the matched text of a hit and a safe way to publish a
SQLite index. Searches on PostgreSQL are faster, above all with several users.

**Upgrade impact:** existing supported builds keep serving ordinary searches without a format migration. To use English plurals
on a production build, evaluate and admit it under that ranking. Name completion needs a new build on PostgreSQL and
OpenSearch if the existing build lacks completion data.

**What behaves differently without a change of yours, and which errors are new:**

| Where | What is new | What to do |
| --- | --- | --- |
| OpenSearch | A user of `send` for whom a field is masked or hidden is refused, usually with `missing_capability`. Before, answers could be wrong | Give the store a user without such rules, see below |
| Every store | `verify_active` looks for lost rows each time. If some are missing, the same `SemanticIndex` refuses its searches until the cause is gone | Give a health probe more than one second, see below |
| PostgreSQL | On a build made with 1.1, a search by words fails with `IndexStorageError` if a hit on the page has lost a text, if its best score is not that of its texts, or if stored word scores are missing. Before, the hit was left out. The best score and the texts of a hit whose exact name was asked for are not checked, but a missing word score of it can also fail the search. A search does not notice every change by hand; `verify_active` counts the rows | Build again, or go back to another build |
| PostgreSQL | A reader whose right to the table `parts_<build>` is taken away gets errors for hybrid search and search by words, until a new store handle is opened | Open a new handle after a change of rights |
| Input | Refused now: a required label with nothing visible in it, a record that names another source than its page, a page without records that has a continuation, a blank release version in `read_lines` | Correct the input |
| Embedding | A dot-product provider is refused if a vector changes in length by more than 1 percent between a batch and a single text | Use a provider that gives the same vector |
| Paths and roles | A name that looks like the address of a server, now also with `passwd=`, is refused, and for a new export folder before it is created | Choose another name |
| Error codes | `store_overloaded` stays that code, and a document read that OpenSearch stops is `store_timeout` and no longer `storage` | Look at code that compares them |
| Builds | Activating a sample no longer removes finished production builds that were never active | They take space until you discard them or activate a production build |
| Your own store | The names of its [optional abilities](https://github.com/hniedner/terminology-semantic-index/blob/main/docs/adopting.md#write-a-store) have a meaning, such as `mark` or `words_page` | Rename a method that means something else |

On PostgreSQL, search by meaning can send less data for every build. Hybrid search gets the same improvement on builds
made with 1.1 if the reader can read the extra table, and so does search by words. Older builds still answer both as
before: build again to make them faster. In a prototype with 213,992 records and vectors of 768 numbers, the extra table
and its index took 460 MB, which is 11 percent more, and 12 to 16 seconds to make.
New OpenSearch builds also store `name_prefix` for each named field. In a sample of 20,000 records with 65,347 names
and vectors of 768 numbers, a build took 2.2 MB more than with 1.0.0, which is 0.8 percent.

**Going back:** 1.0.0 can read and serve a collection containing builds written by 1.1. To go back, remove `plurals`
from the deployment and use an admission for the old ranking, or evaluate with 1.0.0. Remove 1.1-only call arguments
such as `word_match`, `include_matched_text`, and the SQLite `published` option.

**Changed input checks:** source files now treat invisible blanks as missing texts, just like builds do. A required
label containing only invisible text is refused at the source reader; a real label beside an invisible blank is kept.
A dot-product embedding provider can now be refused if a shared batch vector changes in length by more than 1 percent when the
same text is embedded alone. Cosine providers still allow positive rescaling in this check.

Exporting to a new folder whose name looks like a server address (including `password=`, `passwd=` or `pwd=`) now fails
before creating the folder. Choose a local folder name instead. The rule now also refuses `passwd=` in prospective
SQLite file paths, paths set in the deployment file, and PostgreSQL role names.

**If you use version 1.0.0 with OpenSearch and its security plugin, please read this now:** if a role masks or hides the attributes of the records from the user of `send`, a filter does not work, and there is no error. A filter with `none_of` then shows records that it should leave out. Other masked fields can give wrong answers too. **Until you have upgraded, give `send` a user without `masked_fields`, field-level security and document-level security on the indexes of the collection.** SQLite and PostgreSQL do not have this fault.

**OpenSearch upgrade:** the store now refuses a user of `send` for whom a field of the collection is masked. The error is an `IndexCapabilityError` with the code `missing_capability` that names the field, or for a few fields another refusal, see the page below. A search with a filter also gets this error if a rule that masks or hides the attributes is switched on while your service runs. This setup never gave reliable answers. **Give the store a user without `masked_fields` on its indexes.**

**If you call `verify_active` in a health probe, above all with PostgreSQL:** it now looks for lost rows each time, and not only at the first call. In a trial with 214,000 records and 1 million texts a later call took about 0.05 s in SQLite and 0.1 s in PostgreSQL. **With PostgreSQL, about one call in each minute counts all rows and takes longer:** 0.9 to 2.6 s in trials with about 214,000 records. A health probe with a limit of 1 second can miss that one call. Give it a longer limit, or let your service call `verify_active` by itself once a minute and answer the probe with the last result, as long as it is not older than two minutes. A `statement_timeout` that is shorter than the count ends that call with `store_timeout`. The first call of each `SemanticIndex` counts all rows on every store, as before. If the check finds that rows are lost or hidden, the same `SemanticIndex` now refuses its searches too, until the cause is gone. [When to call it, and what to do if it fails](https://github.com/hniedner/terminology-semantic-index/blob/main/docs/operations.md#probe-a-service).

**Security:** two repairs. With OpenSearch, a filter did not work for a user from whom a rule of the security plugin hides the attributes, and with `none_of` it then showed what it should leave out. This is the first point below. And errors leave out the usual forms of the address of a server with its password, if it was given by mistake as an argument of `tsi` or as a path, see below. Do not pass passwords as arguments. No other vulnerability is known.

### Added

- `Ranking(plurals='english_v1')` adds English singular alternatives to lexical queries. The default is off.
- `Ranking(preferred_name_first=True)` orders equal-name hits by the matching kind in the profile before key and source.
- `word_match='all'` requires each typed word group in one searchable text. Exact names still qualify and the total
  counts distinct records. OpenSearch reports `exact_total_limit` above 100,000 distinct records for a multi-group total;
  narrow the query or filter.
- `word_match='phrase'` finds the typed words next to each other in one text, and `word_match='exact'` only whole names.
  `names_only=True` leaves out texts such as definitions. Existing builds need no new stored data. OpenSearch can do only
  `exact`.
- `include_matched_text=True` returns the winning original text without changing the ranking.
- `SemanticIndex.complete` suggests starts of exact-enabled names from the serving build, without an embedding provider.
- On SQLite and PostgreSQL, `complete(..., match='word_starts')` suggests one original name per record from word
  beginnings in any order, and reports whether more matched. Existing builds need no new stored data.
- `publication.publish` makes a verified SQLite snapshot. `SqliteStore(..., published=...)` serves it read-only and
  checks it against its receipt.
- **Only for a store of your own:** it can have the optional method `mark(build_id)`, a quick look at a build. If it gives the same value as before the last full count, `verify_active` does not count the rows again. Without it each `verify_active` counts every row. If your store has a method with this name for something else, please rename it. [The optional abilities of a store](https://github.com/hniedner/terminology-semantic-index/blob/main/docs/adopting.md#what-stays-the-same-after-100).

### Changed

- **PostgreSQL: a connection that has made a search by meaning with parallel workers keeps about 1 MB more of the
  server's shared memory** until it is closed, also while it waits in a pool. In a trial with 64 connections that only
  searched by meaning, 61 MB stayed in use, and 13 MB without this change. A container has 64 MB unless you give it more, so 119 of
  576 searches there were done a second time without parallel workers, and all of them together took 5.7 s instead of
  5.0 s. None failed, and with 32 and 48 connections none was repeated. **If PostgreSQL runs in a container and you have
  more than about 40 connections, give it more shared memory:** `--shm-size=256m`, or `shm_size: 256m` in a Compose file.
  The 1 MB is the price for a repair: without it, a later search by words on such a connection could fail.
  [How much you need, and what to do if you cannot change the container](https://github.com/hniedner/terminology-semantic-index/blob/main/docs/adopting.md#many-searches-at-once).
- Search by meaning and hybrid search on PostgreSQL can send only the fields that can decide the page. The answers
  stay the same. Hybrid search on a build made with 1.1 scores the words and checks them in one statement. If the words
  have 1,000 entries or more, that statement looks them up once, and its parallel workers no longer repeat it for each
  part of the vectors. It is faster above all for common words, with a filter and with several users. A single search for common words can take a little longer. [How to set PostgreSQL for several users](https://github.com/hniedner/terminology-semantic-index/blob/main/docs/operations.md#many-users-on-postgresql).
- On PostgreSQL, a hybrid search with `include_matched_text=True` can fail with `IndexStorageError` if the stored word scores were changed by hand; build the index again.
- Search by words on PostgreSQL, with `word_match='any'` or `'all'`, is ranked in the server, which sends only the page.
  The answers stay the same. It needs a build made with 1.1 and the right to read its parts table. Builds made with
  1.0 answer as before; build again to make them faster. If a hit without an exact name has lost a
  text, the search now fails with `IndexStorageError` instead of leaving the hit out.

### Fixed

- SQLite without FTS5 now reports `missing_capability` and names the missing module.
- A deployment with `store.path = "/"` now reports `invalid_configuration` and names `store.path`.
- A read that fails with `store_overloaded` keeps that code, without a second check of the catalog.
- A production build that reached its evaluation floor exactly could be refused because the score rounded down. A
  report made again can show a score that differs in the last digit.
- **OpenSearch: with hidden attributes a filter did not work, and nothing said so.** If a role of the user of `send` masks the field `attributes`, the server finds no record by an attribute. With `any_of` a search then found nothing or too little. With `none_of` it left out nothing, so it showed and counted the records that the filter should hide, and `verify_active` named all modes. Field-level security that is switched on while a service runs did the same. The server itself gives this user no more than before. The harm is in a service that uses `none_of` to hide records from its own users. Now every search with a filter also asks for one record by an attribute that it has, and raises an `IndexCapabilityError` if the server does not find it. That takes at most two small requests more for each search with a filter. In a trial with 100,000 records on one computer the difference was too small to measure: 43 to 87 ms for a search before, and 44 to 87 ms after with `any_of`. If your server is far away, count the way there and back twice. **If you stay on 1.0.0 for now, give `send` a user without `masked_fields` and without field-level security on these indexes.**
- **OpenSearch: other masked fields made searches wrong as well.** On OpenSearch 2.19.0 a masked `words` or `vector` gave wrong answers. The store now looks for some records by what they hold: `verify_active`, `activate` and `rollback` each time, and a search once for each `SemanticIndex`. That takes four small requests, and one more before the first search by meaning. [What is noticed, and how to find out with 1.0.0](https://github.com/hniedner/terminology-semantic-index/blob/main/docs/operations.md#masked-fields).
- **A running service did not notice that rows were hidden or lost,** on every store. If an administrator changed the rights while the service ran, for example with a mask or document-level security in OpenSearch, searches could miss hits or put them in another order without an error, and `verify_active` could still name all modes. The same holds for rows that somebody deleted by hand in any store. It counted the rows only once for each `SemanticIndex`. Now it looks again each time, and on PostgreSQL counts about once a minute. In our trials no record that a filter should hide was shown for this reason, except with hidden `attributes`, as described above. **Call `verify_active` after every change of rights, and regularly in a service that runs for long:** between the change and the next check answers can still be wrong.
- **PostgreSQL: many searches at once could fail with `DiskFull`,** "could not resize shared memory segment", if the server has little shared memory, such as the 64 MB of a container. The store now does such a search once more without parallel workers, which need most of that memory, so it takes longer instead of failing. In trials with PostgreSQL 18 and 19, 64 MB, 60,000 records and 64 or 90 connections at once, the server refused memory 997 times, and none of 10,620 searches failed. More shared memory is still better, see the point about it under "Changed".
- **PostgreSQL: a build could be lost at its very end** for the same reason, after everything was embedded. Its last step is now repeated in the same way. **With almost no shared memory left it can still fail,** as in a trial with 3.5 MB left and 8 clients that searched meanwhile, because the server needs some for itself. The active build goes on serving, but the new one has to be built again from the start. The error shows what the server said both times, so a disk that is really full stays visible. [How much shared memory to give the server](https://github.com/hniedner/terminology-semantic-index/blob/main/docs/adopting.md#many-searches-at-once).
- **Errors leave out the usual forms of an address with its password** if somebody gives it by mistake as an argument of `tsi`, or as the path for `load_deployment`, `load_set`, `load_questions`, `load_source` or `export_vectors`. An error of `tsi` [quotes only what looks like an ordinary name, number or path](https://github.com/hniedner/terminology-semantic-index/blob/main/docs/command.md#output-and-exit-codes), and names any other argument by its option or its place. The class and the code of the errors stay, and `--show-errors` still prints everything.
- **The clean-up after a failed build could delete the sample that serves,** if several things came together: the server had kept the activation by `upsert_records` but its answer was lost, another process undid the activation at that moment, and the server showed this change but did not keep it, such as with a full disk. The rows are now deleted only after one more write has confirmed the catalog, as in every other removal. This was found by reading the code and shown with a store in memory, not on a real server.
- The error `no_collection` speaks of a right of OpenSearch only there.
- Paged input now refuses a record that names another source than its page (`invalid_record`). Previously the build
  stored it under the source it named.
- A page with a continuation but no records is refused even when the records come from an iterator.
- `read_lines` refuses a blank release version with `invalid_release` when called, before it yields any records.
- A document read that OpenSearch stops now reports `store_timeout` instead of `storage`.
- Activating a sample no longer supersedes finished production builds that have never been active.
  `index_activated.details['superseded_build_ids']` identifies the builds superseded by that activation, before removal.

### Documentation

- An example of a `send` for OpenSearch that keeps one connection for each thread.
- The path of a `SqliteStore` is a plain path and no `file:` address. A file that is replaced under a running service is served at once.

### Tested

- NumPy 2.6.0, on x86-64 and on ARM.

## [1.0.0] - 2026-12-29

The first release: a search index for versioned records of any terminology, ontology or registry, with any embedding model. It
finds records by words, by meaning or by both, and every answer names the release that it comes from.

**If you use PostgreSQL, add one argument to each store: the role with whose rights it works.** With one login, name this login:

```python
PostgresStore(connect, 'terms', role='reader')
```

In a deployment file of `tsi`, add this line to `[store]`:

```toml
role = "reader"
```

Without it, making the store raises a `TypeError`, and `tsi` refuses the file. The store sets this role itself in each transaction, and checks it before it gives an answer or keeps a change. Otherwise it raises `StoreRoleError`.

**Upgrade impact:** nothing for a new user. What changes for you depends on where you come from:

| You come from | What changes for you | What to do |
| --- | --- | --- |
| **Nothing,** this is your first version | | Read [before you rely on it](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/README.md#before-you-rely-on-it) and the page [for adopters](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/adopting.md) |
| **1.0.0rc3** | More is refused, above all every build of a candidate, also a sample: see [the list below](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/CHANGELOG.md#refused-or-changed-since-100rc3). A candidate stops with `unsupported_format` at the first change by this version, also at the start of a build | Build your indexes again, so plan the time to embed, and evaluate them again: in an evaluation set, change `words` to `words-2` after you have measured it again. If a candidate must go on serving meanwhile, build into another file, schema or prefix. Pin 1.0.0. With PostgreSQL and a pool, compare your `connect` with the examples for [your pool](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/adopting.md#what-the-application-supplies) |
| **1.0.0rc2** | More is refused, such as a blank query in the default mode | Read the table of [1.0.0rc3](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/CHANGELOG.md#100rc3---2026-12-26) too, and build your indexes again |
| **1.0.0rc1** | More is refused, and some searches give other results | Read the tables of 1.0.0rc3 and of [1.0.0rc2](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/CHANGELOG.md#100rc2---2026-12-25), and build your indexes again |
| **The repository,** before there was a version | Most calls have other names. SQLite files of schema 6 and lower, and those with a number above 1000, are refused. The default weights are 0.3 for words and 0.7 for the vector, where they were 0.55 and 0.45 | Follow the comments on [issue 53](https://github.com/hniedner/terminology-semantic-index/issues/53), and build again from the source |

**Known limits:**

- **PostgreSQL: which connections the store takes.** Works, and is tested: a connection of the driver itself (psycopg, psycopg2, pg8000), and `ConnectionPool` of psycopg_pool with `close_returns=True`. Does not work, and is refused: every connection that SQLAlchemy or DBUtils lends. **An application with an engine keeps it as it is, and gives the store connections of its own with a few lines:** [how](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/adopting.md#an-engine-of-sqlalchemy).
- **PostgreSQL with `ConnectionPool` of psycopg_pool, after an interrupt,** such as Ctrl-C or the time limit of a worker: it can cost the pool a place, or in rare cases leave a lock of psycopg taken, so that the next use waits without end. **If your program goes on after interrupts, close the pool and make a new one. If something waits without end, restart the program.**
- **PostgreSQL: a wrapper of your own around the connection is not supported.** The store cannot recognise each of them, nor see whether it keeps the connection open after `close()`, repeats a statement or lends one connection twice, and statements can then run with another role. **Give the store the connection as the driver or psycopg_pool gives it.**
- **A time limit that raises an `Exception` in your process,** such as the soft time limit of Celery, can be lost if it comes just while a search in SQLite or PostgreSQL compares its lists. The search then ends with the code `storage` and the words "do not match", although the index is sound. **Search again before you build anew.**
- **An address with a password in the wrong place can still be shown.** The stores refuse it without showing it. But if you give the address of a server as an argument of `tsi`, or as the path for `load_deployment`, `load_set`, `load_questions`, `load_source` or `export_vectors`, the error shows it as it was given, and an export can make a file with this name. **Do not write such errors to a log that others read.**
- The package knows no users. A filter is a condition of a search and no protection, and a pin reaches every older build that is kept. [Who can send what](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/trust.md) says what your service has to do.
- Each search compares every vector that passes the filter, so its time grows with the index. See [size and time](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/adopting.md#size-and-time).
- A build is made whole. A record cannot be added, changed or removed later, except in a sample, which is written anew for that.
- A value that somebody changed in the database while the rows stayed is not noticed. **Let only the login that builds write there, and build again if in doubt.**
- The size of a page and the number of searches at once are not limited. Your service limits them. A filter has at most 65,536 values.
- PostgreSQL in a container: with a large index, many searches at the same moment can fill the usual 64 MB of shared memory. With 213,992 records 48 just fitted, and of 64 some failed with `DiskFull`. No answer is wrong. **Give the container more shared memory:** [what to do](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/adopting.md#many-searches-at-once).
- OpenSearch: only the first 1,000 records of a search compete and can be paged.
- PostgreSQL: the store cannot tell whether `role` has more rights than you think, nor stop a function in the database that takes back the rights of the login. **Use a login that has only the rights it needs.**
- PostgreSQL: what `connect` sets other than the role and the time limit, such as the search path, can be lost without a sign. **Give it as an option of the connection.**
- OpenSearch: document-level or field-level security that is switched on for the user of `send` after the store was opened is not always noticed. A masked field is not noticed reliably, whichever it is and whenever it is switched on, also not by `verify_active`. Hits can then be missing, wrong or in another order, or a record seems not to be there. **Give the package one user that sees every document whole.**
- In `vector` and `hybrid` mode `total` is the number of records that pass the filter, not of relevant ones.
- These are the limits that can give wrong answers or concern rights, and the most common others. All of them are on the page for adopters: [what fits, and what does not](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/adopting.md#what-fits-and-what-does-not).

**What you can count on:** [what stays the same in 1.x](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/adopting.md#what-stays-the-same-after-100) names the public calls, codes, formats and rules that stay in 1.x, and the one exception, the repair of a wrong result. A later 1.x can write a newer format, so upgrade first what reads, then what builds.

**Security:** 1.0.0rc1 and 1.0.0rc2 are withdrawn (yanked) on PyPI. With PostgreSQL they lose a role or a time limit that `connect` set and did not commit: see the advisory [GHSA-p3h8-vwmx-wrx5](https://github.com/hniedner/terminology-semantic-index/security/advisories/GHSA-p3h8-vwmx-wrx5). All three candidates also accept NumPy 2.5.0 and 2.5.1, with which SQLite can give wrong hits on Linux with an ARM processor. **If you use a candidate with PostgreSQL, or with SQLite on such a machine, upgrade,** and read the [security advisories](https://github.com/hniedner/terminology-semantic-index/security/advisories). The [design](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/design.md) names the rights that each store needs, and what belongs on the search path of PostgreSQL.

### Added

- **Three stores:** one SQLite file, a schema in PostgreSQL 15 or later with pgvector 0.8 or later, or indexes in OpenSearch 2.19.0 or later. One conformance suite holds all of them.
- **Your model:** a provider of yours turns texts into vectors. A build stores the identity of the model, and a search with another one is refused.
- **Safe releases:** a build is complete or not visible. A production build is served only after an evaluation, and `rollback` goes back to the build before.
- **Search** by words, by meaning or both, with filters, pages and pins to a build or release. All vectors are compared, and the same query on the same build gives the same page.
- **Evaluation and comparison:** floors that a build has to reach, and `compare` for other weights with questions of your own.
- **Source files and the command `tsi`,** which read, build, evaluate, activate, compare and export without a program of your own.
- **Export** of the vectors for NumPy.

### Refused or changed since 1.0.0rc3

- **PostgreSQL: connections that SQLAlchemy or DBUtils lends are refused** with the code `storage`, before the store sends anything. After an interrupted call, such a pool could lend the connection again in the transaction of the store, with its role. **Give the store a connection of the driver itself (psycopg, psycopg2, pg8000), or `ConnectionPool` of psycopg_pool with `close_returns=True`. An application with an engine leaves the engine and everything that uses it as it is, and takes from it where the database is:**

  ```python
  fields = {**engine.url.translate_connect_args(username='user', database='dbname'), **engine.url.query}
  pool = ConnectionPool(kwargs=fields, close_returns=True, open=True)  # call pool.close() when your program ends
  connect = pool.getconn
  ```

  What the engine got by `connect_args`, such as `sslmode`, a certificate or the search path, is not in its address: give it here too, as another field.

- **PostgreSQL: `PostgresStore` needs `role`,** and so does `[store]` in a deployment file. The store sets this role in each transaction and checks it before it gives an answer and before it keeps a change. So no answer is given and no change is kept under another role: the call ends with the new `StoreRoleError`, code `store_role`, an `IndexStorageError`. The exceptions are on the page [who can send what, and what must never happen](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/trust.md). **Name the login of the connection, or a role that was granted to it.** A role that `connect` sets has no effect any more.
- **The address of a server as the path of a `SqliteStore` or as `role` is refused** with a `ValueError` that does not show it, because it can hold a password. Before, errors showed it, and a build in SQLite made a file with this name. **If this can have happened to you, look for a file or folder whose name begins like an address, such as `postgresql:`, rename it, and change the password.** A file that is there still opens, and errors still show its name. Refused with it: a new file whose name has a colon and later an `@`, or `password=`, such as `a:b@c.sqlite3`, and such a role, such as `svc:team@corp`. **Take another name.** The names of folders that are there do not matter.
- **PostgreSQL: a wrapper around the connection must never repeat a statement by itself, nor change the connection inside of a transaction.** The store cannot prevent that in a wrapper that it does not know. The repeated statement then runs with the rights of the login and without the time limit of the store, and the store refuses the answer and the change. Only if the other connection commits by itself, the change stays there. **Switch such repeating off.**
- **PostgreSQL: a connection that another call uses is refused,** also if two stores share it. **Let `connect` open a new connection, or lend one from a pool.**
- **PostgreSQL with psycopg and `prepare_threshold=0`** is refused, because the store sends several statements in one message. **Leave this setting out, or give None.**
- **OpenSearch: a reader needs the right `indices:monitor/settings/get`,** or every search raises an `IndexCapabilityError` that names it. The store checks the rights it needs. **Give the role this right** before you upgrade.
- **OpenSearch with document-level security** for the user of `send` is refused also if its rule hides no document: a reader gets an `IndexCapabilityError`. A builder with such a rule is refused with another error: `build_state`, "was discarded while it began", or `storage`, "has lost its catalog". The unfinished build stays in the list until a user without the rule discards it. Such a rule changes the scores, so hits could be wrong or in another order without a sign. **Give the package one user that sees every document whole.**
- **A build of a candidate:** every search, evaluation and activation of it, also of a sample, ends with an `IndexCompatibilityError`, code `rebuild_required`, because its words were made by an older rule. Before, nothing told such a build apart, and a search in it could miss records without a sign. **Build it again, from the source or with `rebuild`.** The manifest of a build now names its rule, in `words`.
- **One array for several texts:** if `embed` returns an array that it filled again for another text, the build now ends with an `IndexCompatibilityError` in most cases, also if it takes a batch in parts and fills one array or one matrix again for each. Before, such a text got the vector of another one, and a search by meaning found wrong records. **Return a copy for each text.** To tell this from a model that gives several texts the same vector, the build asks for one of them alone if different texts of a batch have the same vector: at most one more call of `embed` for each batch.
- **A JSON key twice:** a record or a page of a source in which an object has a key twice is refused: `IngestError` with the code `invalid_record` or `invalid_page`, which names the key, and for a page also the place. Before, the last value counted, and the first was lost without a sign. **Correct the source, or make the records in Python.** An evaluation set was refused already.
- **PostgreSQL with row-level security:** if a policy applies to the role of the index, every call that reads such a table raises an `IndexStorageError` that names the table. Before, a policy that came after an index had counted the rows of a build made hits go missing without a sign. This also hits a policy that hides nothing. **Remove the policy from the tables of the index, or use a role to which none applies:** the owner of the tables without `FORCE ROW LEVEL SECURITY`, or one with `BYPASSRLS`. Who may see what belongs in a filter of your service.
- **At most 65,536 values in a filter,** all attributes of `any_of` and `none_of` together, repeated ones counted once. More are refused with an `IndexQueryError`, code `invalid_query`, on every store and before anything is sent. Before, several times as many could end a small OpenSearch. **If you need more, give the records an attribute for it when you build, or use `none_of`.**
- **Words:** a soft hyphen, a zero-width joiner or non-joiner, a word joiner and a byte order mark (U+00AD, U+200D, U+200C, U+2060, U+FEFF) inside a word count as not there, in a search by words and for an exact name. Before, they split the word, and the plain word did not find it. A zero-width space (U+200B) still separates words. The identity of a ranking now says `words-2`.
- **A store of your own:** a word can hold marks, such as accents and vowel signs, beside letters and digits. The engine gives none yet.

- **NumPy 2.5.2 or later is needed** for the extra `index`; before, it was 2.5. With 2.5.0 and 2.5.1 from PyPI, on Linux with an ARM processor, a search by meaning or hybrid in SQLite can give wrong scores and wrong hits without an error, and so can an evaluation or a comparison. The cause is outside this package: `numpy.vecdot` gave wrong numbers there, and right ones with 2.5.2. A NumPy from elsewhere, such as conda, can bring the same fault with a newer version. So the package now looks once in each process, before SQLite compares vectors, and raises an `IndexCapabilityError` instead of a wrong answer. PostgreSQL and OpenSearch compute the similarities themselves. **If you used a candidate with SQLite on such a machine, look at the version of NumPy. If it was one of these two, install a newer one (`pip install 'numpy>=2.5.2'`) and evaluate your builds again,** also those that were admitted. The stored vectors are not touched, so for this reason alone no build has to be made again.
- **PostgreSQL: the first searches after an activation could fail** with `DiskFull`, "could not resize shared memory segment", if several came at once and the server was a container with the usual 64 MB of shared memory. Each of them counts the rows of the new build, and now does so without parallel workers, which need that memory. Tried on such a server: with 20,000 records none of 744 first searches failed, with 32, 64 and 90 at once, and with 1 million short made-up texts none of 456, with up to 32 at once.
- **A page that has fewer hits than its own `total` promises** is an `IndexStorageError` and no longer an answer. Something then hides or cuts records, such as the rights of the user of the store.

### Added since 1.0.0rc3

- `Page.words_not_searched`: how many words of the query a search by words left out, because only the first 64 are searched, or because a word is too long. Before, nothing said so.
- PostgreSQL: `statement_timeout` of a store, in seconds, ends each statement that takes longer. The store sets it in each transaction.
- SQLite: the event `index_store_at_risk` at the start of each build, if the version of SQLite has the WAL-reset bug, which can damage the file when two connections write at once.

### Fixed since 1.0.0rc3

- **SQLite with cosine similarity:** a process no longer keeps memory for each search. Before, in all three candidates, each search by meaning and each hybrid search left about 130 bytes, so about 130 MB after a million of them. No answer was wrong, and a restart of the process frees the memory.
- SQLite: several searches at once in the threads of one process take about as long as one after the other. Before, 8 of them took more than ten times as long. For this speed you no longer need a lock of your own.
- An activation, a rollback or a build confirms the catalog with one more write before it deletes the rows of a superseded build. If that write fails, nothing is deleted, and the event `index_build_removal_pending` names the builds. Before, OpenSearch with a full disk could show a change and lose it later, and the build that served after that could be deleted. This was only simulated, never seen on a server.
- The threads that share an index read a changed catalog once and no longer each for itself, which spares the memory of a small server. Before, one change of a catalog of 33 MB could end an OpenSearch with 512 MB of heap.
- SQLite: a build is found by its row and not through an index. Before, a damaged index on the names of the builds could make a search by words come back empty, or a removal take another build.
- OpenSearch: the page on rights names `indices:monitor/stats*` for a reader too. Without it a lost catalog has the code `no_collection`, and the message now says so.
- SQLite: if there is no room for the `-shm` file, the error says that the disk is probably full. Before, it said only `disk I/O error`.
- PostgreSQL: `rebuild` and `upsert_records` read 64 records at once and no longer 2,048, so large payloads need far less memory.
- SQLite: the rows of `read_vectors` can be taken in several threads, one after the other, such as with `asyncio.to_thread`. Before, that raised an error of SQLite.
- A path, a schema or a prefix of a store that is None or of another wrong type raises a `ValueError`. So does a path without the name of a file, and a `connect` or `send` that is no function. `export_vectors`, `load_source`, `load_set` and `load_questions` take a path as text too, as `SqliteStore` does. A type checker still asks for a `Path`.
- OpenSearch: a large page is no longer lost if the server refuses only its last look into the catalog. Each request of that look is sent again like the ones before it.
- PostgreSQL with psycopg_pool: a connection that the server closed goes back to its pool, which replaces it. Before, its place stayed taken, and after some losses, such as in a restart of the server, every call ended with `store_timeout` until the application was started again.
- PostgreSQL: of two first builds at the same time, the later one no longer fails with `relation "catalog" already exists` if its connection comes from a pool.
- OpenSearch: if `index.max_script_fields` of an index was lowered, an export of its vectors names this setting, with the code `missing_capability`, as a search does. `tsi export` then ends with 5 and no longer with 3.
- OpenSearch: a search reads only the version of the catalog, and the whole catalog only after a change. So a large evaluation set does not fill the memory of the server with each search. Before, each search loaded all reports of the evaluations: with 512 MB of heap and about 100 questions, the server refused many searches.
- OpenSearch: a build that is discarded while its index is being made ends with the code `build_gone` or `build_state`, as at every other moment. Before, it could be `storage`.
- Type checkers see the types of the package: it holds `py.typed`.
- OpenSearch 3.10.1: a search that `search.cancel_after_time_interval` ends is a `StoreTimeoutError` that names the setting, also while the documents of a page are read.

### Documentation since 1.0.0rc3

- Words of scripts that write vowels as signs, such as Hindi and Thai, are split at these signs: use `vector` mode or the exact name.
- What an installation without NumPy can do, what `embed` returns, how a container mounts a SQLite store, and what happens if a server closes the connections of a pool.
- What a full disk looks like in each store, what PgBouncer does after a restart of the server and with options of the connection, and what an activation on OpenSearch that ended with an error can have done.
- `connect` with psycopg_pool: an example that looks at a connection before it is lent, and which pool and option do not fit.

## [1.0.0rc3] - 2026-12-26

A third candidate for 1.0.0. An application tried 1.0.0rc2, and what it found is settled here. 1.x may not refuse what worked before, or give another code to an error that the guide names with its code.

**Upgrade impact:** an index of 1.0.0rc1 or 1.0.0rc2 stays readable in this version. **For 1.0.0 build your indexes again.** If you come from 1.0.0rc2, read this table first. If you come from 1.0.0rc1, read that of 1.0.0rc2 too. The [pages of this version](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc3/docs/index.md) are in the repository until the documentation site comes with 1.0.0.

| | Before, in 1.0.0rc2 | Now | What to do |
| --- | --- | --- | --- |
| **Blank query** in `vector` or `hybrid` mode | Any records came, as if they fitted | `IndexQueryError`, code `invalid_query` | **`hybrid` is the default mode.** So do not search while the field is empty, such as in a search that runs with each key. In `lexical` mode a blank query finds nothing. In 1.0.0rc2 some signs that do not show, such as U+3164, could find a record with that name |
| **Dictionary as values** of a filter or of an attribute of a record | Its keys counted. The notes of 1.0.0rc2 said so, which holds no more | Refused: `IndexQueryError` in a search, `IndexBuildError` in a build, `IngestError` in the pages of a source | Give the texts in a tuple, a list or a set. `values.keys()` works too. **Everything that has a method `keys` is refused,** also a `Series` of pandas and a `sqlite3.Row`, which passed before: use `list(values)` |
| **PostgreSQL: `connect` returns a connection in the middle of a transaction** | The store undid the transaction. A `SET statement_timeout` or a `SET ROLE` that was not committed was lost without a sign, so a search could run without its time limit, or with more rights | `IndexStorageError` | **If `connect` set something, commit it. Roll back only if it set nothing,** because a rollback loses the setting without a sign. Every query opens a transaction, also a check whether the connection is alive, or `register_vector` of pgvector with psycopg2. **Commit also in a function that a pool calls,** such as the `creator` of SQLAlchemy: it uses its first connection itself and rolls back, so the setting is lost before the store sees the connection, and nothing is refused. Use `SET` and not `SET LOCAL`, which ends with the commit, and do neither on a connection of a pool that others use too, because the setting stays there. **This also hits SQLAlchemy with pg8000 and `pool_pre_ping=True`,** which lends such connections: call `rollback()` on the connection before you return it |
| **Time limit** that ends a statement in PostgreSQL, a request in your `send`, or a search in OpenSearch itself | `IndexStorageError` with the code `storage` | `StoreTimeoutError` with the code `store_timeout`, also for a `TimeoutError` while `connect` runs. It is an `IndexStorageError` too | If you compare the code with `storage`, add this one. `except IndexStorageError` still works |
| **Text of a record with nothing but white space, control and format characters** (Unicode Cc and Cf), such as a zero-width space | Stored | Dropped, like a blank text. The few signs of this kind that do show, such as U+06DD, are kept. A record without another text that is embedded is refused | An index of a candidate that holds such a text can be searched, but `rebuild`, `upsert_records` and `compare` refuse it as damaged: build it again from the source |
| **`verify_active()`** and `tsi check` | Said ready after the tables or the index of a build were gone, if this index had counted the build before, or without a provider on OpenSearch | Search the build each time, and raise what is wrong. `build_state` can come if the build is replaced during the call: ask again | Use it for readiness and not for liveness, and [do not ask every second](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc3/docs/operations.md#probe-a-service): a call takes a few more requests to the database |
| **OpenSearch: an index that a template or a person changed** | A setting or a parameter of a field from a legacy template could stay in force. A filter could then find the wrong records without an error | `IndexCapabilityError` that names the difference: when a build begins, before the first search of a `SemanticIndex`, and from `activate`, `rollback` and `verify_active()` | **If the message says that answers could be wrong, do not use those that the index gave before:** correct the template. If somebody changed a setting later, set it back. If that is not possible, build again, or call `rebuild`, which reads the stored records and is refused if it cannot read them all. **If it says that the store needs at least a value, a limit is too low:** no answer was wrong, and setting it back is enough. A limit such as `index.max_result_window` can be higher. [What a template may set](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc3/docs/design.md#opensearch-format-1), and what to do if you may not change it, is in the documentation. Give a reader `indices:monitor/settings/get`, or settings are not compared |
| **SQLite: a file that was made before the index, with another text encoding** (UTF-16) | Taken. Pages could repeat some records and leave out others | `IndexStorageError`, also for an index that is in such a file | Take another path, or delete the file and build again. A file that the index made itself is always right |
| **SQLite: a file with a second name by a hard link** | Taken. Each name had a log of its own, so an activation could be lost | `IndexStorageError` for every write, and for a read unless it is a published copy | Remove the other name, or make a copy. Symbolic links are fine |
| **SQLite: `sqlite3.register_adapter` for `str`, `int`, `float`, `bytes`, `bool` or `None`** in the process of the index | The adapter changed keys and vectors on their way into the file | `IndexCapabilityError` | Convert the values in your own code instead |
| **PostgreSQL: `array_nulls=off` or `gin_fuzzy_search_limit`**, set for the database, the role or the connection | The first stored wrong numbers of words, so the order of a search by words was wrong. The second left out hits | Both have no effect on the index | **If `array_nulls` was off while you built, build again** |
| **PostgreSQL: a search path with a schema before `pg_catalog`**, or another type `vector` before that of pgvector | Taken. Errors came later, without the reason | `IndexCapabilityError` | Leave `pg_catalog` out of the path, and put the schema of pgvector first |
| **A store of your own** | `exact(build_id, name, condition)` gave every record with the name | `exact(build_id, name, condition, limit)` gives the first `limit` in the order of `RecordId` | Add the argument, and order before you cut |
| **OpenSearch without the document of its catalog** | `no_collection`, and the next build left the indexes of the others behind | `IndexStorageError`: the collection has lost its catalog. A role that may not read the statistics of the index (`indices:monitor/stats*`) still gets `no_collection` | Restore the index `<prefix>-catalog` from a snapshot, or delete the indexes of the collection and build again |
| **Pin of a build that is not served** | The message said that the active build changed | The same code `build_replaced`. The message says that the build was removed, was never activated, or never existed | Nothing, unless you compare the message |

**Known limits**, which stay in 1.0.0, beside those of 1.0.0rc2:

- In `vector` and `hybrid` mode `total` is the number of records that pass the filter, not of relevant ones. **Do not show it as a number of hits.** Its name and meaning now belong to the promises for 1.x.
- **A search reads all texts of a candidate, and their number is not limited.** 200 records with 2,000 texts each took 6 to 14 seconds for one word on OpenSearch, and 1,000 records with 20 texts each 0.3 to 0.5 seconds. Check a source that you do not control for records with very many texts.
- A soft hyphen or a zero-width space inside a word splits it, so a search by words does not find it. Remove these two before you build. [The guide](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc3/docs/index.md#search) says which others to leave.
- A query only of signs, such as `+++`, is not blank, because a record can have that name. Its hits by meaning can be without sense.
- The store can only refuse an unfinished transaction if the driver shows it, as psycopg, psycopg2 and pg8000 do, also through SQLAlchemy. With another driver it is undone, as before.

**Security:** see the row on PostgreSQL above. If your `connect` sets a role, check that it uses `SET` and commits it. **What was set with `SET LOCAL` or `set_config(..., true)` ends with the commit, and the store cannot notice that:** the search then runs with the rights of the login. The same can happen behind a pooler that lends a server connection for one transaction. The safest way is a login of its own that has only these rights: see [what the application supplies](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc3/docs/adopting.md#what-the-application-supplies).

**Row-level security of PostgreSQL must not hide rows of a build:** the build then looks damaged. That was so before, and the documentation says it now. Let your service set a filter, or give each group a collection of its own.

### Added

- `StoreTimeoutError`, with the code `store_timeout`.
- `Checking` and `Waiting`, two optional abilities of a store. If a store of your own has a method `require_as_made` or `waiting`, the index calls it.
- The source distribution holds this changelog.

### Fixed

- A query that equals the name of very many records gets only as many of them from the store as the page needs. Before, it got all of them, also for a page of one.
- OpenSearch: an index template with smaller limits, such as `max_result_window`, no longer makes a build that cannot be searched. The store sets every limit that it needs.
- OpenSearch: a page or a `rebuild` with large payloads no longer asks for all of them in one request, which could stop a small server. One request reads at most 5 MiB, unless one record is larger. If the memory of the server is full in between, the page or the export waits for up to 7 seconds before a request and goes on. If the server is still full, the call is refused with `store_overloaded`, also after most of the answer was read, and the same call can succeed later. **So a large page can take longer than before.** While it runs and right after it the server can refuse other searches, for up to 5 seconds at a time, and on a long page several times. Ask for smaller pages if the payloads are large, above all where other searches read large payloads at the same time.
- OpenSearch: a server that has too much to do for a moment no longer ends a build. Every request of a build is sent again after a pause, and not only the documents.
- OpenSearch: if a template sets `index.append_only.enabled`, a new collection is refused before anything is embedded, and works once the template is gone.
- OpenSearch: an error names the setting if `cluster.max_shards_per_node`, `index.max_result_window`, `index.max_terms_count`, `indices.query.bool.max_clause_count`, `search.default_search_timeout` or `search.cancel_after_time_interval` is the reason. Before, it only gave the status.
- PostgreSQL: if `connect` returns something else than a connection of the Python DB-API, such as one of asyncpg, the error says what is needed. Before, it was an `AttributeError`.
- `reconcile_pages` takes the values of an attribute as a build does, also in a set, and refuses a page, a record or a field of another type by name, also a payload that is no dictionary and a source that is no text. Before, a set was called a payload that is no JSON, some other types ended with an error of Python, and some passed: a key, a text or a value that is no text, and objects that only look like a page or a record. `build` refused those later. If you use `reconcile_pages` without `build`, clean such values before.
- `reconcile_pages` refuses a name of an attribute that is no text. Before, `1` became `'1'`, and one of two such names was lost. It also names a release, a continuation or records of a wrong type, which ended with an error of Python.
- `get_record_snapshot` does not send a key of more than 2,048 characters to the store, which no record can have.
- A character that no database can hold in the value of a filter is told of the attribute, and no longer of the query.

### Changed

- An evaluation set refuses a query in which nothing shows, such as a zero-width space.
- After a time limit the store asks the server nothing more, so the error stays a `StoreTimeoutError` also if the server is gone meanwhile.
- An array of NumPy without a length, given as the values of a filter or an attribute, is refused like every other wrong value. Before, it ended with a `TypeError`.
- The documentation says how to set a time limit that cannot be lost, what to do after a time limit, and what `total` counts.

## [1.0.0rc2] - 2026-12-25

A second candidate for 1.0.0, with repairs of what the tests of 1.0.0rc1 found. **Do not stay on 1.0.0rc1:** it can give wrong answers in the cases below. Pin 1.0.0 in an application as soon as it is there. The documentation site comes with 1.0.0; until then the
[overview](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc2/docs/index.md) is in the repository.

**Upgrade impact:** an index of 1.0.0rc1 stays readable in this version. **For 1.0.0 build your indexes again:** what a candidate wrote is not covered by the promises for 1.x, so plan the time to embed. More is refused than before, and some searches give other results. If you come from 1.0.0rc1, read this table first:

| | Before, in 1.0.0rc1 | Now | What to do |
| --- | --- | --- | --- |
| **Damaged store** | `rebuild`, `upsert_records` and `compare` could take over a record that no build writes, such as one with a blank text, a NUL character or no embedded text | `IndexStorageError` with the `location` | Restore the store from a copy, or build again from the source |
| **Model that changes** | A provider that learns its `revision` only while it embeds could change it within a batch, and the build named the last one | `IndexCompatibilityError`: the model changed while it was used | Load the model before the first call, and keep one model for a build. Then repeat the call. `name`, `model` and `revision` are read for every text now, so compute them once and keep them |
| **Encoding of PostgreSQL** | A connection with any `client_encoding` was accepted | Only UTF8 is accepted | Set `client_encoding` to UTF8 in `connect`, and commit it |
| **Limits of size** | No limit of its own | At most 500 attributes in a filter, 65,536 numbers in a vector, and 1,000,000 for `pages.size`. The length of a vector is 0 or from 1e-15 to 1e+15 | Put a combination of many attributes into one attribute of the records, and build again. Do not split the filter: each part finds more records. Bring the vectors to the length 1 |
| **Values that can be read once** | Accepted in some places | A generator as values of a filter or a record is refused | Give a list, a tuple or a set |
| **Dictionary as values in a filter** | `any_of` found nothing, and `none_of` let the records through that it names | Its keys count | Check the filters that you give this way: their results change |
| **Texts of a class, such as `(str, Enum)`** | Could be stored under another text than their content | Their content counts | If you gave such keys or values to 1.0.0rc1, build the index again |
| **`dot` on OpenSearch** | Records with vectors much shorter than 1 could come in a wrong order | The right order. Other scores change by rounding only | Expect another order for short vectors |

**Known limits**, which stay in 1.0.0:

- The package knows no users. A filter is a condition of a search and no protection, and a pin reaches every older build that is kept. [Who can send what](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc2/docs/trust.md) says what your service has to do.
- A value that somebody changed in the database while the rows stayed is not noticed.
- Each search compares every vector that passes the filter, so its time grows with the store. See [size and time](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc2/docs/adopting.md#size-and-time).
- The size of a page, the number of values in a filter and the number of searches at once are not limited. Your service limits them.
- More is on the page for adopters: [what fits, and what does not](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc2/docs/adopting.md#what-fits-and-what-does-not).

Everything that is refused now, where it passed before or failed later with an unclear error:

- **A search:** a `limit` or `offset` that is no whole number, a query that is no text, a condition that is no `Filter` or has values that are no texts, a pin that is no `Pin` or has no mapping of `releases`, a key that is no text, and a filter with more than 500 attributes, with values that can be read only once, such as a generator, or that names an attribute twice.
- **A build:** a payload that is no dictionary, a value of an attribute that is no text, values that can be read only once, an attribute that is named twice, `fields` that are no pairs of a kind and a text, attributes that are no mapping, what is no `SourceRecord` or `SourceRelease`, a release that is no text, a `kind` that does not exist, and kinds, policies or attributes of a `Profile` of a wrong type.
- **A model:** a `name` or `model` that is no text, and a `revision` or `longest_input` that is neither a text nor `None`, before the first `embed`, an array from `embed_query` that is not one row, such as one of shape `(1, n)`, a vector of complex numbers, dates or bytes, or given as a dictionary or a set, and a vector whose length is neither 0 nor from 1e-15 to 1e+15 or that has more than 65,536 numbers.
- **Files of `tsi`:** a `pages.size` above 1,000,000, a source address with a blank, a line break or a placeholder in its host, and an address in place of a path (`store.path`, `sources`, `evaluation`), unless a file of this name is there.
- **PostgreSQL:** a connection that does not give its rows as sequences, and one whose `client_encoding` is not UTF8.
- **Pages of a source:** a release with the name `.` or `..`, which would change the address.
- **Wrong types, now refused where they are given:** a single `TextKind` as `kinds`, such as with a forgotten comma, a flag of a `TextKind` that is not `True` or `False`, a digest of a `TextPolicy` that is neither a text nor `None`, records that are no collection, a `profile` that is no `Profile`, a `ranking` that is no `Ranking`, and a pin whose sources or versions are no texts.
- **Others:** releases that are no list, a `keep` that is no whole number, weights of a `Ranking` that are no numbers, and a `fetch` that returns no bytes.
- **Damage:** `rebuild`, `upsert_records` and `compare` refuse a build that loses records or texts while it is read, that holds a record twice, or one that no build writes. An emptied vector in SQLite and a kind that is no number are damage too.

A program that handles errors by their code: vectors that the server cannot compare now have the code `missing_capability` and no longer `storage`, and a search that OpenSearch refuses because it has too much to do has `store_overloaded`.

**Security:** a filter or an attribute that the calling program changes during a call is copied before it is checked, so the answer always belongs to the filter that was given. The same holds for a text whose class shows itself as another one, such as a member of `class Status(str, Enum)`: its content counts now in every store. A model that changes while it embeds a query or a build, also between two vectors of one batch, ends that call with an error. If its `revision` is unknown at first, the first one that it states counts, because the package cannot tell a change from a late answer, and a provider that fills one array again for each text gives each text its own vector. Texts with very many accents in disorder no longer take a time that grows with the square of their length on Python 3.12.

### Fixed

- `verify_active()` and `tsi check` name a search mode only if the store can do it now. They named search by meaning although PostgreSQL did not find the type `vector`, or OpenSearch refused scripts.
- Damage in a store is an `IndexStorageError` in every case that the tests found, takes no memory beyond the size of the store, and says in `location` which store it is. A time limit while the driver connects is one too.
- OpenSearch: with `dot`, records whose vectors are much shorter than 1 are ranked in the right order. Before, small products became equal or lost their last digits. Scores of longer vectors change by rounding only.
- In mode `vector`, records whose similarities differ but give the same score are ordered by their similarity in every store. Before, they were ordered by key. It takes similarities of very different sizes to see it.
- PostgreSQL: a search works, and gives the same scores, whatever `bytea_output` and `extra_float_digits` of the connection are.
- OpenSearch: an answer in another form, such as that of a proxy, is always an `IndexStorageError`, and so are a `send` that returns no status and bytes, and an answer for fewer documents than were asked for.
- SQLite: a read or a change of the catalog no longer fails when many processes open and close the file at the same moment.
- A dictionary as the values of an attribute in a filter counts with its keys. Before, `any_of` found nothing with it, and `none_of` let the records through that it names.
- A provider may change the list of texts that it gets. The count of shortened texts stays right.
- An error about a refused record shows at most 200 characters of a name or key.
- `tsi`: a provider that fills one row again for each text gives each text its own vector.
- `tsi` keeps its result and its exit code if nobody reads standard error, and does not end with 0 if standard output is closed.
- A readiness that a newer version wrote, with a search mode that this one does not know, can be read.

### Changed

- The documentation says that `connect` has to commit what it sets, such as `statement_timeout` or `search_path`, with an example. The store rolls back first, so a `SET` that is not committed has no effect. **Check your `connect`.**
- The [promises for 1.x](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc2/docs/adopting.md#what-stays-the-same-after-100) say more exactly what can change, and when.
- New in the documentation: how to write a store of your own, and [who can send what, and what must never happen](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc2/docs/trust.md).

## [1.0.0rc1] - 2026-12-24

A candidate for 1.0.0, for tests before the first release: a search index for versioned records of any terminology, ontology or registry, with any embedding model. Pin 1.0.0 in an application,
not this version. The documentation site comes with 1.0.0; until then the [overview](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc1/docs/index.md) is in the repository.

**Upgrade impact:** none from PyPI, where no version was before. The interface and the stored formats are those planned for 1.0.0. If the tests find a fault in them, they can still change, and an index
is then built again.

**Security:** none; this version fixes no known vulnerability.
