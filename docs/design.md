# Design for 1.0.0

This page fixes the design of version 1.0.0 before the code is written. It describes what will be
built, not what the current release does. [Issue 41](https://github.com/hniedner/terminology-semantic-index/issues/41)
tracks it.

The goal: any embedding model, any store and any terminology, ontology or registry, with the same
rules for identity, evaluation and activation everywhere.

## Parts

| Part | Task | Exists |
| --- | --- | --- |
| Engine | Lifecycle of builds, identity, admission, calibration, embedding, fusion of scores | Once |
| Store | Holds the rows of builds that never change, one small catalog, and finds candidates for a query | Once per database |
| Source configuration | What is specific to one terminology: which paths of a raw record are the key, the texts and the attributes | A file outside the package for each source |
| Caller | Embedding provider, connection to the database, credentials, evaluation sets, and records if no configuration fits | Outside this package |

The engine imports no database module, and the package names no terminology and no model. An import rule and
a test check that.

The API is synchronous in 1.0.0. An asynchronous caller runs a call in a thread.

## Collection, build and catalog

- **Collection:** what one store handle opens. It is a file in SQLite, a schema in PostgreSQL and an
  index prefix in OpenSearch. All builds of a collection hold the same set of
  sources. Another source needs a new collection.
- **Build:** the records of one release of each source, with their texts and vectors. Its rows never
  change after completion.
- **Catalog:** one small document for each collection. It lists every build with its state, manifest and
  evaluation reports, and names the active build.

The catalog is the only thing that changes in place, and it has one write operation: replace it if
nobody else replaced it since it was read. Every step of a build's life is one such replacement:

| Step | Change in the catalog | Refused if |
| --- | --- | --- |
| Start | Adds the build as `building` | The build would hold other sources than the collection |
| Complete | `building` becomes `complete`, with the counts | The build was discarded meanwhile |
| Record an evaluation | Stores the report | The build is gone, or the report names another build |
| Activate | Names the active build and marks older ones `superseded` | The build is not complete or not admitted |
| Remove | Drops a `superseded` or discarded build after its rows are deleted | |

If another process was faster, the engine reads the catalog again and repeats the step with all its
checks, at most ten times; then it raises. So a store needs no transaction over several documents, and the lifecycle rules exist once.

## Promises to the caller

1. **A build is complete or not visible.** Before completion, the store makes all rows visible to
   every reader and counts them. The engine compares the counts with what it wrote.
2. **An activation counts at once.** After `activate` returns, every later read in any process uses the
   new build. With PostgreSQL this holds for connections to the primary server.
3. **One read uses one build, and a removed build raises.** Rows are deleted only after the catalog says
   `superseded`. A read takes its build from the catalog, reads the rows, and then checks the catalog again: if
   the build is no longer kept, the read raises instead of returning a part. This replaces the single
   read transaction that SQLite has today. The predecessor is kept, so a search loses its build only if two
   activations happen during it.
4. **Only one of two competing changes wins.** The other one is checked again or raises.
5. **Pages are stable.** The same query on the same build with the same ranking gives the same pages.

**Cost for each search:** two reads of the catalog's version, a single number. The parsed catalog is kept in
memory for each version, so manifests and reports are read only after a change.

### How each store keeps them

Based on the official documentation, read on 22 December 2026. "Test" marks what the documentation
does not settle; the conformance suite must show it on a running service.

| Needs | SQLite | PostgreSQL | OpenSearch |
| --- | --- | --- | --- |
| Replace the catalog on a condition | One row in a write transaction | One row, `UPDATE ... WHERE version = ?` | One document with [`if_seq_no` and `if_primary_term`](https://docs.opensearch.org/latest/api-reference/document-apis/index-document/) |
| Read the latest catalog | New transaction | New transaction on the primary server | [Get by id](https://docs.opensearch.org/latest/api-reference/document-apis/get-documents/), which does not wait for a refresh. Test: from every node |
| Make rows visible and final | Commit | Commit | [Refresh](https://docs.opensearch.org/latest/api-reference/index-apis/refresh/), then count. With [segment replication](https://docs.opensearch.org/latest/tuning-your-cluster/availability-and-recovery/segment-replication/index/) replicas can lag, so 1.0.0 supports document replication only. Then merge each index into one segment. Test |
| Remove a build | Delete in one transaction | Drop the tables of the build | Delete the indexes of the build |
| Stable pages | Unique order | [Unique `ORDER BY`](https://www.postgresql.org/docs/current/queries-limit.html) | One primary shard for each build and the build id as `preference`. Test: same scores from every copy, also with an approximate index |

- An OpenSearch alias switch is [atomic](https://docs.opensearch.org/latest/api-reference/alias/aliases-api/),
  but no condition on the current target is documented. So the catalog names the active build, not an alias.
- Amazon OpenSearch Serverless is not a target of 1.0.0. It has
  [no refresh operation](https://docs.aws.amazon.com/opensearch-service/latest/developerguide/serverless-genref.html),
  and the documents disagree about own document ids.

## Interrupted builds

- **An error or an interrupt from the keyboard:** the builder discards its own build, on every store.
- **A killed process** leaves a build marked `building`. It is never served.
- **SQLite** can tell whether the builder still runs, by the lock file it uses today. The next build then
  removes what a dead builder left, as today. This is an optional ability of a store.
- **PostgreSQL and OpenSearch** answer "unknown", because the builder can run on another host. Nothing is
  removed on a guess. Every start of a build reports the builds that are still marked `building`, with their
  age, as an event. An operator removes one with `discard_build`.
- If a build is discarded that still runs, its next write or its completion raises. The loss is one build,
  never a wrong result.

## The store interface

A store implements these operations and nothing else:

| Operation | Contract |
| --- | --- |
| `catalog_version`, `read_catalog`, `replace_catalog` | As above; a lost race raises `CatalogConflict` |
| `create(build, layout)` | Prepares a build for its text kinds, attributes, vector width and similarity |
| `write(build, rows)` | Adds records with their fields and vectors; raises if the build is gone |
| `finish(build)` | Makes everything visible and creates search structures |
| `counts(build)` | Records, fields and vectors as a search would find them |
| `read(build, ids)` | The stored records, without the missing ones |
| `scan(build)` | Every record with its fields, for a rebuild |
| `exact(build, name, filter)` | Records with a field that equals the name |
| `candidates(build, query, filter)` | Arrays, not objects: record, kind, lexical score and similarity of each candidate field |
| `remove(build)` | Deletes the rows; may be repeated |
| `is_abandoned(build)` | Optional: whether the builder is known to be dead |

It also states its `ranking` identity and its `window`: the number of records that can be paged. A window of
"all" means exact search. The best 1,000 vectors can belong to far fewer records, so a store with a window of
N must return the best fields of at least N different records, or of all that match. How it does that, by
grouping in the database or by asking for more, is its own matter. Test for OpenSearch.

**The field is the unit of storage.** One row or document holds one text of one record, its kind and its
vector, and repeats the record's attributes where a filter needs them. This fits today's scoring, where each
field competes and the best one represents the record. In OpenSearch it avoids nested documents, which
average scores by default and do not report the field that matched.

**Remote stores** use a narrow driver, not a client library: for PostgreSQL a function that returns a DB-API
connection, for OpenSearch a function that sends one HTTP request. The caller supplies it with its credentials,
TLS and AWS signing. So `psycopg` (LGPL-3.0) and `opensearch-py` (which brings `grpcio` and `protobuf`) are
not dependencies of the package. The pull request of each store measures what this costs for bulk writes.
The package never reads a credential, and no error or manifest contains one. PostgreSQL and OpenSearch names are made from the validated prefix and the
hexadecimal build id only. Values of filters are always bound, and attribute names must be declared.

## Ranking

### Where scores are fused

In the engine, once. A store returns candidate fields with their raw scores. The engine normalises,
weighs, chooses the best field of each record, puts exact matches first and cuts the page.

The reason: OpenSearch's own hybrid search takes minimum and maximum
[only from the hits that each clause returned](https://docs.opensearch.org/latest/search-plugins/search-pipelines/normalization-processor/),
so its scores depend on the page size, and it ranks documents, not fields. PostgreSQL has no hybrid search.
Three implementations of the same rules would drift apart. The cost is that candidates travel to the
application: all fields for an exact scan, as today with SQLite, and a fixed number for a remote store.
Issue 42 measures search time and memory at NCIt size before and after the change.

### Rules for every store

1. A record whose exact field equals the query, ignoring case and repeated spaces, ranks first with score 1.
2. A record's score is that of its best field. The kind of that field is reported; on equal scores the kind
   that comes first in the profile wins.
3. Records with equal scores are ordered by exact match, key and source.
4. A filter removes records before candidates are chosen.
5. The total is the number of records that match the filter, or in lexical mode the words and the filter.
6. Every candidate has both scores. A remote store therefore asks for the best fields by words and the best by
   vector, and then for the missing score of each. A missing lexical score means that the field holds no word
   of the query, never that it was not computed.
7. Scores are scaled to the range from 0 to 1 over the candidates that the store returned. For an exact store
   these are all matching fields, so today's scores do not change.
8. The number of candidates does not depend on the page. A page beyond the window is refused.
9. A word is a run of letters and digits, compared without case and without stemming. The engine splits the
   query and limits its length, as today. Each store sets its own analyser or text configuration to match and
   limits the number of words it searches. Databases disagree about single characters, so the conformance suite
   asks the running store which characters split a word, as the SQLite tests do today.

### What belongs to a store

- **Lexical scores:** SQLite and OpenSearch have BM25. PostgreSQL's
  [ranking functions](https://www.postgresql.org/docs/current/textsearch-controls.html) use no information about
  the whole collection, so a common word counts as much as a rare one. The PostgreSQL store decides its formula
  by measurement.
- **Approximate search:** optional, never the default. It changes results and needs its own evaluation.

So scores of two stores are not comparable, and evaluation floors are not portable.

### Identity of a ranking

The identity holds the ranking version of the store, the analyser or text configuration, the weights, the number
of candidates, the parameters of an approximate index and, for a remote store, the major version of the
service. An upgrade to another major version can change scores: OpenSearch 3.0
[changed the scale of BM25](https://docs.opensearch.org/latest/search-plugins/keyword-search/). It therefore
needs a new evaluation. Minor versions are not included, because each of them would stop production builds from
being served; the conformance suite runs on the lowest and the newest supported version instead. The SQLite
version is not included for the same reason.

The ranking version is a number of the store, not the version of the package. It is raised only by a change
that alters scores or their order. A test compares recorded scores under that number, so a change without a
new number fails. The caller sets the weights and parameters on the handle. An evaluation
report stores the identity, and a production build is served only with a ranking that it was admitted with.
The similarity, cosine or dot product, belongs to the model: the provider states it and the manifest stores it.

## Records

### Text

A profile lists the kinds of text in order of priority. For each kind it says whether a record can have
only one, and whether the text is embedded, searched by words and used for exact matches. The caller builds
joined texts or templates and passes them as a kind. A policy also has a name chosen by the caller, because
the engine cannot see how the texts were selected. A build that comes from a source configuration also stores a
SHA-256 digest of the text and attribute sections, and a calibration is bound to both: a changed path under the
same name does not pass. For records from the caller's own code there is only the name, so that binding rests on
what the caller declares. The manifest stores the name and the kinds; a search uses
the stored kinds, so a changed profile affects only new builds.

### Attributes

A record has named attributes, each with one or more texts; `status` is one of them. The profile declares the
names. A filter lists for each attribute the values of which one must be present, and values that must not be.
All conditions must hold.

### Sources

- `build` takes one release for each source, and every record names its source. With one source the name can
  be left out.
- A new release of one source needs a new build of all sources in the collection. Vectors are not reused.
- A record is identified by source and key. A lookup by key alone raises if the build has several sources.
- A pin can name the release of each source. The build that serves must hold all of them.
- An evaluation set names its sources. If there are several, each expected record is a source and a key.
- A set of sources cannot contain the same source twice. Two releases of one source are two builds.

### Payload

The payload is stored as the caller supplied it, and the engine never reads an identity from it: source,
release and key are stored beside it. The engine no longer adds `code`, `terminology` and `release_version`.
The repeated check of all stored payloads ends. It was made for stores whose writer mixed releases, and no such
writer can produce schema 7. A payload that cannot be decoded still raises `IndexStorageError`, and the counts
are still compared before a build is first served.

## Source configuration

What is specific to a terminology is data that an operator supplies. The package contains no such data. The
repository holds an NCIt configuration in `examples/`, which is not part of the wheel.

A configuration is a TOML file, which Python reads without a dependency:

```toml
format = 1
source = "ncit"
key = "code"
key_pattern = "C[1-9][0-9]*"
text_policy = "ncit-fields-1"

[[text]]                      # in order of priority
kind = "name"
path = "name"
required = true
single = true
exact = true

[[text]]
kind = "synonym"
path = "synonyms[].name"

[[text]]
kind = "definition"
path = "definitions[].definition"

[attributes]
status = "conceptStatus"
semantic_type = "properties[type=Semantic_Type].value"

[must_equal]                  # refused if a record holds another value
source = "terminology"
release = "version"
```

- **Paths** name keys, with at most one step into a list. `[]` takes every entry; `[type=Semantic_Type]` takes
  the entries whose `type` is that text. There are no other expressions, conditions or templates. A caller who
  needs more, such as joined texts, creates `SourceRecord` values in their own code.
- **Grammar:** a path is one or more steps joined by dots. A step is a key, and one step of the path may be followed
  by `[]` or by `[key=text]`. A key holds ASCII letters, digits, `_` and `-`. The text holds any printable ASCII
  characters except brackets and must match exactly; there are no quotes and no escapes. A record key with any
  other character, such as a dot, cannot be named, and such a path is refused.
- **Validation is strict.** Unknown keys, a wrong type at a path and a missing required text are refused, and the
  error names the path and the record. An optional path that is absent gives no text.
- **Reading:** records come from JSON Lines files or from pages of JSON over HTTP. For pages, the
  configuration also gives the addresses for the release and for the pages, the page size, and the paths of the
  release, total and records. An address can contain the release, offset and size, and nothing else. The
  existing page reconciliation checks the pages. Other formats are the caller's code.
- **Requests:** the caller passes a function that takes an address and returns the bytes. So licence keys, proxies,
  trusted certificates, time limits and retries stay with the caller; the example script shows such a function with
  the standard library. The package accepts only `https` addresses in a configuration and checks the size of each
  page and the number of records against the total.
- **Trust:** a configuration names addresses and paths. It is as trusted as code and must come from the
  operator, never from a user of the search.
- **Evaluation sets** are files as well. Each names what it was measured with, so the table of bindings in
  the code disappears.

An index is opened without a configuration. A build stores its text kinds and attribute names, and searches use
these. This replaces `SourceProfile`, its projection function and the `ncit` module. An application that wants
typed concepts converts `StoredRecord` itself. It must take key, source and release from the record, not from the
payload.

## Several releases

`activate(build, keep=1)` says how many earlier builds stay. A search without a pin uses the active build. A
search with a pin uses the latest activated build that holds the named releases and is still kept. If there is
none, it raises. A build that was never activated is reachable only through `search_build`.

## Calibration

A set binds the sources, provider, model, revision, width, similarity, text policy with its digest, and ranking
identity. For
releases it either lists them or accepts any. In both cases every production build is evaluated against
the floors and needs all expected records before it can be activated.

## Public types

- `SemanticIndex(store, ranking=..., on_event=...)` replaces `LocalIndex`. `SqliteStore(path)` opens a file.
- `build` takes the records, their releases, a `Profile` with the text kinds and attribute names, and the provider.
  `load_source(path)` reads a configuration, which contains a profile.
- `IndexReader` is a protocol with the four read operations, so that a client of a remote service can take the
  place of a local index.
- `search_page` and `get_record_snapshot` return objects with named fields instead of tuples, so that a field can
  be added later.
- `IndexStorageError.index_file` becomes `location`: a path, or a description without credentials.
- `concept_count`, `terminology` and `index_path` in the manifest become `record_count`, `releases` and nothing;
  the handle knows its location.

## SQLite schema 7

| Table | Columns |
| --- | --- |
| `catalog` | `version`, `document`; one row |
| `records` | `id`, `build`, `source`, `key`, `payload`; unique by build, source and key |
| `fields` | `id`, `record`, `kind`, `position`, `text`, `name`; `name` is the normalised text of an exact kind |
| `vectors` | `record`, `build`, `kinds`, `vector`; all vectors of a record in one value, as today |
| `attributes` | `build`, `name`, `value`, `record` |
| `fts_<build>` | One full-text table for each build, as today |

**During development** a store carries a schema number above 1000. Version 1.0.0 supports 7 and refuses higher
numbers, as every version does today, so no development store is ever read as schema 7.

A store with schema 6 or lower is not migrated. It is refused with its schema number and the advice to build
again from the source, and it is never opened for writing. The recorded scores of the original code stay as
expected values: the same records, built with schema 7, must give them to the last bit.

## Outside 1.0.0

- **Amazon OpenSearch Serverless**, for the reasons above.
- **Migration** of stores from earlier versions.
- **Reuse of vectors** between builds.
- **Text units longer than the model's input.** The provider decides how it shortens a text.

## Decisions left to later pull requests

| Question | Recommendation | Where |
| --- | --- | --- |
| Lexical formula for PostgreSQL | Measure a built-in function and BM25 computed in SQL | Issue of that store |
| Lowest versions | PostgreSQL 15, pgvector 0.8, OpenSearch 2.19 | Issues of those stores |
| Lowest Python version | 3.12, with 3.12, 3.13 and 3.14 in CI | Before 1.0.0 |
