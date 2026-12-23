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
| Caller | Records, embedding provider, connection to the database, credentials, evaluation sets | Outside this package |

The engine imports no database module. An import rule checks that.

The API is synchronous in 1.0.0. An asynchronous caller runs a call in a thread.

## Collection, build and catalog

- **Collection:** what one store handle opens. It is a file in SQLite, a schema in PostgreSQL and an
  index prefix in OpenSearch. All builds of a collection hold the same set of sources.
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
checks. So a store needs no transaction over several documents, and the lifecycle rules exist once.

## Promises to the caller

1. **A build is complete or not visible.** Before completion, the store makes all rows visible to
   every reader and counts them. The engine compares the counts with what it wrote.
2. **An activation counts at once.** After `activate` returns, every later read in any process uses the
   new build.
3. **One read uses one build.** A search or lookup reads the catalog once and then only that build.
4. **A removed build raises.** A read never returns a part of a build. The predecessor is kept, so a
   search in progress loses its build only if two activations happen during it.
5. **Only one of two competing changes wins.** The other one is checked again or raises.
6. **Pages are stable.** The same query on the same build with the same ranking gives the same pages.

### How each store keeps them

Based on the official documentation, read on 22 December 2026. "Test" marks what the documentation
does not settle; the conformance suite must show it on a running service.

| Needs | SQLite | PostgreSQL | OpenSearch |
| --- | --- | --- | --- |
| Conditional replacement of the catalog | One row in a write transaction | One row, `UPDATE ... WHERE version = ?` | One document with [`if_seq_no` and `if_primary_term`](https://docs.opensearch.org/latest/api-reference/document-apis/index-document/) |
| Read the latest catalog | Any new transaction | Any new transaction on the primary server | [Get by id](https://docs.opensearch.org/latest/api-reference/document-apis/get-documents/), which does not wait for a refresh. Test: from every node |
| Make rows visible | Commit | Commit | [Refresh](https://docs.opensearch.org/latest/api-reference/index-apis/refresh/), then count. With [segment replication](https://docs.opensearch.org/latest/tuning-your-cluster/availability-and-recovery/segment-replication/index/) replicas can lag. Test |
| Remove a build | Delete in one transaction | Drop the tables of the build | Delete the indexes of the build |
| Stable pages | Unique order | [Unique `ORDER BY`](https://www.postgresql.org/docs/current/queries-limit.html) | One primary shard for each build and the build id as `preference`. Test: same scores from every copy |

- An OpenSearch alias switch is [atomic](https://docs.opensearch.org/latest/api-reference/alias/aliases-api/),
  but no condition on the current target is documented. So the catalog names the active build, not an alias.
- Amazon OpenSearch Serverless is not a target of 1.0.0. It has
  [no refresh operation](https://docs.aws.amazon.com/opensearch-service/latest/developerguide/serverless-genref.html),
  and the documents disagree about own document ids.

## Builders on different hosts

Today a lock file shows whether a builder still runs. That works on one host only. For 1.0.0:

- An interrupted build stays in the catalog as `building` and is never served.
- `list_builds` shows it with its start time, and the new `discard_build` removes it. Nothing removes
  it automatically, because no store can tell a dead builder from a slow one without relying on clocks.
- If an operator discards a build that still runs, its next write or its completion raises. The loss is
  one build, never a wrong result.

This replaces the automatic cleanup at the start of the next build, also for SQLite.

## The store interface

A store implements these operations and nothing else:

| Operation | Contract |
| --- | --- |
| `read_catalog`, `replace_catalog` | As above; a lost race raises `CatalogConflict` |
| `create(build, layout)` | Prepares a build for its text kinds, attributes, vector width and similarity |
| `write(build, rows)` | Adds records with their fields and vectors; raises if the build is gone |
| `finish(build)` | Makes everything visible and creates search structures |
| `counts(build)` | Records, fields and vectors as a search would find them |
| `read(build, ids)` | The stored records, without the missing ones |
| `scan(build)` | Every record with its fields, for a rebuild |
| `exact(build, name, filter)` | Records with a field that equals the name |
| `candidates(build, query, filter)` | Fields with a lexical score, a similarity or both |
| `remove(build)` | Deletes the rows; may be repeated |

It also states its `ranking` identity and its `window`, the number of ranks that can be paged. A window of
"all" means exact search.

**The field is the unit of storage.** One row or document holds one text of one record, its kind and its
vector, and repeats the record's attributes where a filter needs them. This fits today's scoring, where each
field competes and the best one represents the record. In OpenSearch it avoids nested documents, which
average scores by default and do not report the field that matched.

**Remote stores** get a client, connection or pool from the caller. The package never reads a credential, and no
error or manifest contains one. PostgreSQL and OpenSearch names are made from the validated prefix and the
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

### Rules for every store

1. A record whose exact field equals the query, ignoring case and repeated spaces, ranks first with score 1.
2. A record's score is that of its best field. The kind of that field is reported; on equal scores the kind
   that comes first in the profile wins.
3. Records with equal scores are ordered by exact match, key and source.
4. A filter removes records before candidates are chosen.
5. The total is the number of records that match the filter, or in lexical mode the words and the filter.
6. A returned field has both scores computed. It has no lexical score only if it holds no word of the query.
7. The number of candidates does not depend on the page. A page beyond the window is refused.

### What belongs to a store

- **Lexical scores:** SQLite and OpenSearch have BM25. PostgreSQL's
  [ranking functions](https://www.postgresql.org/docs/current/textsearch-controls.html) use no information about
  the whole collection, so a common word counts as much as a rare one. The PostgreSQL store decides its formula
  by measurement.
- **Approximate search:** optional, never the default. It changes results and needs its own evaluation.

So scores of two stores are not comparable, and evaluation floors are not portable.

### Identity of a ranking

The identity holds the store's implementation and version, the weights, the number of candidates and the
parameters of an approximate index. The caller sets the weights and parameters on the handle. An evaluation
report stores the identity, and a production build is served only with a ranking that it was admitted with.
The similarity, cosine or dot product, belongs to the model: the provider states it and the manifest stores it.

## Records

### Text

The profile lists the kinds of text in order of priority. For each kind it says whether a record can have
only one, and whether the text is embedded, searched by words and used for exact matches. The caller builds
joined texts or templates and passes them as a kind. A policy also has a name chosen by the caller, because
the engine cannot see how the texts were selected. The manifest stores the name and the kinds; a search uses
the stored kinds, so a changed profile affects only new builds.

### Attributes

A record has named attributes, each with one or more texts; `status` is one of them. The profile declares the
names. A filter lists for each attribute the values of which one must be present, and values that must not be.
All conditions must hold.

### Sources

- `build` takes one release for each source, and every record names its source. With one source the name can
  be left out.
- A record is identified by source and key. A lookup by key alone raises if the build has several sources.
- A pin can name the release of each source. The build that serves must hold all of them.
- An evaluation set names its sources. If there are several, each expected record is a source and a key.
- A set of sources cannot contain the same source twice. Two releases of one source are two builds.

### Payload

The payload is stored as the caller supplied it. The engine no longer adds `code`, `terminology` and
`release_version`, because source, release and key are stored beside it. The identity paths of the profile are
checked when a build is written. The repeated check of all stored payloads ends: it was made for stores
whose writer did not check. The counts are still compared before a build is first served.

## Several releases

`activate(build, keep=1)` says how many earlier builds stay. A search without a pin uses the active build. A
search with a pin uses the latest activated build that holds the named releases and is still kept. If there is
none, it raises. A build that was never activated is reachable only through `search_build`.

## Calibration

A set binds the sources, provider, model, revision, width, similarity, text policy and ranking identity. For
releases it either lists them or accepts any. In both cases every production build is evaluated against
the floors and needs all expected records before it can be activated.

## Public types

- `SemanticIndex(store, profile=..., ranking=..., on_event=...)` replaces `LocalIndex`. `SqliteStore(path)` opens
  a file.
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

## Decisions still open

| Question | Recommendation | Decided by |
| --- | --- | --- |
| Is a schema-6 store migrated? | No. It is refused with the advice to build again. A copy without a new embedding is possible, but it needs the space of the store twice and code that serves no known deployment | Owner |
| Which stores beside SQLite are in 1.0.0? | PostgreSQL with pgvector, and OpenSearch | Owner |
| Lexical formula for PostgreSQL | Measure both a built-in function and BM25 computed in SQL | The pull request of that store |
| Lowest versions | PostgreSQL 15, pgvector 0.8, OpenSearch 2.19 | The pull request of that store |
