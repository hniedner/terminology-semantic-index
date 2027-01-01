# Design for 1.1

This page describes the 1.1 design and retains earlier measurements where noted.
"Today" and "as today" mean the first engine, an earlier one that this package no longer contains.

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
- **Catalog:** one small document for each collection. It lists every build with its state, manifest,
  evaluation reports, the number of its last activation and a mark if a rollback withdrew it, and names the active
  build.
- **Record:** a source and a key. A record has several **fields**; each is one text of one kind.
- **Admitted:** a production build that passed an evaluation with the ranking in use. The catalog keeps
  for each ranking the latest report and, once the build has been activated, one passing report. That passing report
  admits the build under its ranking; a later failed one is stored and announced, but does not withdraw it. Before
  the first activation the latest report decides. So handles with an old and a new ranking can serve the same build
  for a while. The reports go when the build is removed. Sample builds need no admission.

The first build creates the collection. Opening a collection creates nothing, and a read from one that does not
exist raises `IndexStorageError`. So does a build if the collection was there when the same index read it before.

The catalog is the only thing that changes in place, and it has one write operation: replace it if
nobody else replaced it since it was read. Every step of a build's life is one such replacement:

| Step | Change in the catalog | Refused if |
| --- | --- | --- |
| Start | Adds the build as `building` | The build would hold other sources than the builds in the list, not counting `superseded` and `discarded` ones. A collection without builds has no sources yet |
| Complete | `building` becomes `complete`, with the counts and the model | The build was discarded meanwhile, or anything else in its manifest changed |
| Record an evaluation | Stores the report as the latest one for its ranking | The build is gone, or the report names another build |
| Activate | Names the active build and keeps the requested number of earlier active builds, at least one. Other complete builds become `superseded`, except that a sample activation keeps production builds that have never been active. | The build is not complete or not admitted, or it is a sample and a production build is active |
| Roll back | Marks the active build as withdrawn and names the build activated last among those that are complete and not withdrawn | The build to leave is neither active nor already withdrawn, there is no such build, or that build is not admitted |
| Discard | A build that is `building`, withdrawn, or complete and not kept, becomes `discarded` | The build is active or kept for rollback |
| Remove | Drops a `superseded` or `discarded` build from the list | Its rows are not deleted yet |

- **A lost race:** the engine reads the catalog again and repeats the step with all its checks, at most ten times;
  then it raises.
- **A lost answer:** a step whose result is already in the catalog counts as done.
- **A sample update** (`upsert_records`) builds as usual. Its last replacement completes and activates the build
  in one step, and is refused if another build is active then.
- **An activation event** lists only builds made `superseded` by that catalog replacement, in catalog order.
  `index_activated.details["superseded_build_ids"]` is empty if the replacement superseded nothing. The event precedes
  row deletion; it does not say that the rows are gone.

So a store needs no transaction over several documents, and the lifecycle rules exist once.

## Promises to the caller

1. **A build is complete or not visible.** Before completion, the store makes all rows visible to
   every reader and counts them. The engine compares the counts with what it wrote.
2. **An activation counts at once.** After `activate` returns, every later read in any process uses the
   new build. With PostgreSQL this holds for connections to the primary server.
3. **One read uses one build, and a removed build raises.** Rows are deleted only after the catalog says
   `superseded` or `discarded`. A read takes its build from the catalog, reads the rows, and then checks the catalog again: if
   the build is no longer `complete`, the read raises instead of returning a part. This replaces the single
   read transaction of the first engine. A search of the active build is safe from one activation, because the
   predecessor stays.
4. **Only one of two competing changes wins.** The other one is checked again or raises.
5. **What is active after a production build has passed an evaluation too.** An activation refuses a sample while a production
   build is active, and a rollback from a production build does not go to a sample. The sample that was active before the first
   production build is no longer kept from then on; the next activation removes it. Pages that were begun on it can be finished.
6. **Pages are stable.** In one installation, the same query on the same build with the same ranking gives the same pages.
   With other versions, scores can differ [by rounding](adopting.md#what-stays-the-same-after-100). A pin with the
   build id keeps the following pages on that build, or raises.
7. **A result names its releases.** The manifest comes with every page and every record.
8. **A failure that is noticed is an error,** never a shorter or another result. What is not noticed is under
   [checks and errors](index.md#checks-and-errors).

**Cost for each search:** two reads of the catalog's version, a few bytes. The parsed catalog is kept in
memory for each version, so manifests and reports are read only after a change. No store loads the document to give
its version, so the size of an evaluation set does not slow a search. After a change, one thread of an index reads it and the
others wait for that, at most 4 seconds.

### How each store keeps them

The document of the catalog has a format of its own, now 2, which is the same in every store. The tables or indexes
around it have another one, with a number for each store. Either of them, if this version does not know it, is refused with `unsupported_format`.

Based on the official documentation, read on 22 December 2026, and for OpenSearch on
[measurements](https://github.com/hniedner/terminology-semantic-index/issues/56) on 2.19.0, 2.19.9 and 3.10.1.

| Needs | SQLite | PostgreSQL | OpenSearch |
| --- | --- | --- | --- |
| Replace the catalog on a condition | One row in a write transaction | One row, `UPDATE ... WHERE version = %s`; the first one under an advisory lock on the name of the schema | One document with [`if_seq_no` and `if_primary_term`](https://docs.opensearch.org/latest/api-reference/document-apis/index-document/); the first one with `op_type=create` |
| Read the latest catalog | New transaction | New transaction; a server in recovery is refused, because a replica can lag | [Get by id](https://docs.opensearch.org/latest/api-reference/document-apis/get-documents/), which does not wait for a refresh, from the primary shard. Shown between two nodes |
| Make rows visible and final | Commit | Commit | [Refresh](https://docs.opensearch.org/latest/api-reference/index-apis/refresh/). With [segment replication](https://docs.opensearch.org/latest/tuning-your-cluster/availability-and-recovery/segment-replication/index/) replicas can lag, so 1.0.0 supports document replication only. Order: refresh, count, store the totals, block writes, refresh |
| Remove a build | Delete in one transaction | Drop the tables of the build. This waits for the reads that already began | Delete the index of the build |
| Refuse a write to a removed build | The row of the build is gone; read in the transaction of the write | The row of the build is gone; read and locked in the transaction of the write | Write through an alias of the build with [`require_alias`](https://docs.opensearch.org/latest/api-reference/document-apis/index-document/); without it, OpenSearch creates a missing index |
| Stable pages | Unique order | [Unique `ORDER BY`](https://www.postgresql.org/docs/current/queries-limit.html) | One primary shard for each build, documents that never change, and the name of the index as `preference`. The scores of two copies were equal to the last bit |

- An OpenSearch alias switch is [atomic](https://docs.opensearch.org/latest/api-reference/alias/aliases-api/),
  but an alias cannot hold states, reports and kept builds. So the catalog names the active build.
- Amazon OpenSearch Serverless is not a target of 1.0.0. Its
  [list of supported operations](https://docs.aws.amazon.com/opensearch-service/latest/developerguide/serverless-genref.html)
  has no refresh, and support for own document ids depends on the type and generation of a collection.

## Interrupted builds

- **Before completion:** on an error or keyboard interrupt, the builder tries to discard the build. A killed process can leave it marked `building`; it is never served in that state.
- **After completion:** an interruption during compaction leaves the build complete. Check `tsi list` before rebuilding and discard an unwanted complete build explicitly. Sample activation keeps production builds that have never been active.
- **SQLite** can tell whether the builder still runs, by the lock file it uses today. The next build then
  removes what a dead builder left, as today. This is an optional ability of a store. The builder holds the lock
  around all other steps: lock, Start, `create`, `write`, `finish`, `counts`, Complete, unlock. So a build is never
  listed without its lock.
- **PostgreSQL and OpenSearch** answer "unknown", because the builder can run on another host. Nothing is
  removed on a guess. Every start of a build reports the builds that are still marked `building`, with their
  age, as an event. An operator removes one with `discard_build`.
- If a build is discarded that still runs, its next write or its completion raises. The loss is one build,
  never a wrong result. After `create` the engine reads the catalog again and stops if the build is no longer
  `building`. A builder that stops first discards its build in the catalog. It calls `remove` only if the catalog
  then says `discarded` or `superseded`, or no longer lists the build. If the catalog cannot be read, or the build
  is active or kept, it deletes nothing. One gap remains: a process that is killed between `create` and that check, after a discard,
  leaves empty tables or an empty index that the catalog does not name.
- **Interrupted removal:** every start of a build, before it checks the sources, and every activation also remove the
  builds that are `superseded` or `discarded`. A failure there is reported as an event and does not undo the step, as today.
- **Before a removal** the catalog is written once more as it is, and the builds to delete are taken from that catalog. A server can show
  a change that it then loses, such as OpenSearch on a full disk. Without this write, the build that serves after the loss could have no rows.

## The store interface

A store implements these required operations:

| Operation | Contract |
| --- | --- |
| `catalog_version`, `read_catalog`, `replace_catalog` | As above; a lost race raises `CatalogConflictError`. Reading a missing collection gives nothing, and replacing "nothing" creates it |
| `create(build, layout)` | Prepares a build for its attributes, vector width and similarity |
| `write(build, rows)` | Adds records with their fields, words and vectors; raises if the build is gone or a row was not stored. After an error the build cannot be finished |
| `finish(build)` | Makes everything visible and creates search structures |
| `lease(build)` | Held while a build runs; does nothing in a store that cannot tell a dead builder |
| `is_abandoned(build)` | Yes, no or unknown |
| `counts(build)` | Records, fields and vectors as a search would find them |
| `read(build, ids)` | The stored records, without the missing ones |
| `scan(build)` | Every record with its fields in the order of key and source, without words and vectors, for a rebuild |
| `embedded(build)` | Every field that has a vector, with it, in the same order, for other programs |
| `exact(build, name, filter, limit)` | The first records, in the order of key and source, with a field that equals the name, and the kind of that field |
| `words(build, words, filter)` | For lexical mode, which needs no NumPy: record, kind and lexical score of the fields that hold a word |
| `candidates(build, words, vector, filter)` | For vector and hybrid mode, as arrays, not objects: record, kind, lexical score and similarity of every field of the candidate records |
| `total(build, words, name, filter)` | The exact number of records after rule 5 below; without words and name, of those that match the filter |
| `remove(build)` | Deletes the rows; may be repeated |

Optional read paths use the same build and filter:

| Operation | Flow |
| --- | --- |
| `words_all` and `total_all` | Typed word groups → eligible fields and distinct-record total → lexical ranking and page. The flat query still scores each eligible field |
| `page_fields` | Ranked page → one read of its records' stored fields and raw scores → winning text. No lookup when the caller does not ask for it |
| `complete_names` | Normalized prefix and filter → ordered exact-enabled names → suggestions with no vector, ranking, or evaluation |
| `narrow` | Vector or hybrid query → candidate fields and whole-query bounds → page if those fields suffice; otherwise ask for more |

The engine refuses a key, source, text or attribute value with a NUL character: PostgreSQL cannot store it, and
older versions of SQLite cut a value there. It also refuses a key and a source with more than 2,048 bytes together,
because a B-tree index of PostgreSQL takes no entry above 2,704 bytes, and what one store takes every store has to
take.
The engine prepares what it writes: it normalises exact names, splits texts and queries into words and packs vectors.
A store indexes exactly the words it gets (rule 10 below).

It also states its `ranking` identity and its `window`: the number of records that can be paged. A window of
"all" means exact search. A store with a window of N takes the N best records by words and the N best by vector,
and returns all fields of these records with both scores. The best 1,000 vectors can belong to far fewer records, so
it must group in the database or ask for more. Records with equal scores at the edge of the window are taken in
their order, so that pages stay the same.

A filter costs a window nothing. It is applied before the best records are chosen, and every vector that passes is
compared, so the best N by vector are exact however far the filter's records are from the query. An approximate index that
is walked before the filter is applied loses records there. What a window can miss is only a record that is among the best N
neither by words nor by vector.

**The total is exact.** OpenSearch counts distinct values only
[approximately](https://docs.opensearch.org/latest/aggregations/metric/cardinality/). Its store therefore also
keeps one document for each record, with the payload, the texts that are searched by words
and the exact names, and counts those. `total` and `candidates` use the same words of the query, cut at the same
limit. With multiple word groups, the record document cannot tell which words occurred together. `total_all` then
queries the union of eligible field documents and exact-name record documents. A composite aggregation pages distinct
record keys. The store reconciles the bucket document counts with the exact hit count before returning the total.

**The field is the unit of a remote store.** One row or document holds one text of one record, its kind and its
vector, and repeats the record's attributes where a filter needs them. This fits today's scoring, where each
field competes and the best one represents the record. In OpenSearch it avoids nested documents, which
average scores by default and report the matching field only through `inner_hits`. SQLite keeps all vectors of a
record in one value, as today, because it reads them all.

**Remote stores** use a narrow driver, not a client library: for PostgreSQL a function that returns a DB-API
connection whose driver takes `%s` parameters, for OpenSearch a function that sends one HTTP request. The store
ends the transaction of a connection before each read of the catalog, so that it sees changes. The caller supplies it with its credentials,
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
so its scores depend on how many hits a request asks for. PostgreSQL has no hybrid search.
Three implementations of the same rules would drift apart. The cost is that candidates travel to the
application. SQLite supplies all fields in an exact scan, and OpenSearch supplies the fields of the records in its
window. PostgreSQL can supply fewer fields without changing the exact page: it keeps fields with word scores for
hybrid search, bounds the contribution of the omitted similarities, and increases the cut until the page is decided
or no relevant field is left out. It still uses the similarity bounds over all fields that pass the filter.
The times at the size of NCIt are on the page [Adopt this package](adopting.md#size-and-time).

### Rules for every store

1. A record with an exact field that equals the query, ignoring case and repeated spaces, ranks first with score 1, also
   if a store with a window does not have it among its candidates.
2. A record's score is that of its best field. A store with a window can miss a record that is among the best neither
   by words nor by vector; the pull request of each store measures how much that matters. The kind of the best field
   is reported; on equal scores the kind that comes first in the profile wins.
3. Records with equal scores are ordered by exact match, key and source. In vector mode the similarity decides before
   that, because two similarities can be so close that they get one score.
4. A filter removes records before candidates are chosen.
5. The total is the number of records that match the filter. In lexical mode the record must also have the query as
   its exact name, or have one eligible text. With `word_match='any'`, one searched word suffices in that text. With
   `word_match='all'`, that same text must contain an alternative from every typed word group. With `'phrase'`, it must
   hold the typed words next to each other in their order, and with `'exact'` only the exact name counts. `names_only`
   leaves out the texts of kinds without `exact`. Group membership
   restricts eligibility, not the raw disjunction score. In a store whose window is "all", the total equals the records
   that can be paged. A blank query in lexical mode has the total 0. In the other modes it is refused.
6. **Similarity** is the plain cosine or dot product, larger for closer texts. A store converts what its database
   returns. In OpenSearch the formula depends on the engine and the kind of query, and pgvector returns a distance or a
   negative product. The conformance suite checks the conversion with known vectors. A
   zero vector has the similarity 0, as today; a store that cannot hold one keeps the field without a vector, but
   still counts it. For a zero query vector every embedded field has the
   similarity 0. A store whose database refuses such a vector does not send it, and returns the first records by key
   and source as the candidates by vector.
7. In hybrid mode every field has both scores. A remote store therefore asks for the best records by words and by
   vector, and then for all scores of their fields. A missing lexical score means that the field holds no word
   of the query or that its kind is not searched by words, never that it was not computed. A kind that is not
   embedded has no similarity: it adds nothing to the vector part and does not compete in vector mode. Every
   record needs at least one embedded text.
8. Scores are scaled to the range from 0 to 1 over the fields used for ranking. For an exact store the bounds cover
   all matching fields, including fields omitted by PostgreSQL's narrowing. Without a filter and with the same weights,
   the scores of the original code do not change for ordinary text; rule 10 names the exceptions.
    Rounding can affect similarities and ties. In trials with vectors of up to 768 numbers, the difference from the
    original calculation was at most 0.000001. With several thousand numbers it can be larger in SQLite, where cosine
    products and norms are accumulated in float32, and can change the order of nearly tied records. Scaling can magnify
    a difference when all similarities are close together. Equal vectors now have equal
    similarities, so such records can change places, and if all vectors found are equal, their scaled scores are all 1
    and no longer 0 to 1. With a filter, lexical scores
   and possibly ranks differ from the original code, which scaled them over the whole build, although it scaled the vector scores after the filter.
9. A store's window does not depend on the page. A page that ends beyond it is refused. Each page names the window
   beside the total, so that a caller can stop in time. An exact store may fetch a larger subset for a deeper page without
   changing its score bounds or ordering.
10. **Words are made by the engine, not by the database.** Databases disagree about single characters: the word index of
    SQLite, for example, splits at letters that are newer than Unicode 6.1. So the engine splits texts and queries with
    one analyser, and a store compares the words it gets by code point. It splits nothing, folds nothing, and knows no
    stems and no stop words. The conformance suite checks this for every character that a word can hold, and that a word with a mark, such as
    a vowel sign, is kept whole, which a later analyser may need.
    - A word is a run of letters and digits, compared without case and without stemming, as today. Two forms of one
      letter are the same: the two small sigmas, or the micro sign and the Greek mu.
    - Five signs that do not show are left out first: U+00AD, U+200C, U+200D, U+2060 and U+FEFF. In the
      [rules of Unicode](https://www.unicode.org/reports/tr29/) they end no word. U+200B, the zero-width space, does.
    - Text and query are then brought to composed characters (NFC). The stored and the embedded text stay as supplied.
    - A single accent on a Latin letter is ignored. So is an accent that is a character of its own and has no composed
      letter. Other accents, and letters such as `ø` and `ł`, count. `ß` and `ss` count as different in a word, so `GROSSE` does not find `Große` by words. Two whole names are equal in spite of it: the query `GROSSE EICHE` finds the name `Große Eiche`.
    - Compared with today, no two characters that are equal in a search become different. More are equal, for example
      Georgian letters with and without case. Texts change only if they hold accents typed as characters of their own,
      private characters, characters newer than Unicode 6.1, or one of the few letters that NFC takes apart, for example
      in Bengali and Hebrew.
    - A run of more than 255 characters is left out, because PostgreSQL refuses a word of more than 2,046 bytes and
      OpenSearch one of more than 32,766. The build report counts what was left out. The text is still stored and embedded.
    - The engine limits the length of a query and passes at most 64 words, all of which are searched.
    - Which characters are letters depends on the Unicode version of Python. A letter that is newer than that version
      separates words. This is not part of the ranking identity, because every new Python version would then stop a
      production build from being served. Whoever has texts in such new scripts builds and serves with one Python version.
    - Each build keeps the name of the analyser that made its words and its exact names, in `words` of its manifest. A build of another
      one is refused with the code `rebuild_required` in every mode, before it is searched, evaluated or activated. A search by
      vector alone would be right, but a build is admitted for the whole ranking. It can still be listed, exported, discarded and
      built again, and a sample can be extended, which makes all its words again.
     - 1.0.0 has this one analyser. It has a name and a version in the ranking identity, so that another one, for example for
       scripts without spaces, can be added without a change in any store.

### Matched text and completion

Matched text is an opt-in lookup after ranking and counting. The store rereads the fields of the page records, with
positions and raw scores from the same score source. The engine reuses the ranking's bounds, not bounds computed over
that page. For an exact match it uses the first stored exact-name field of the winning kind. For other hits it compares
the scaled scores of fields of that kind; when these tie, lexical and vector mode use the higher raw score, then the
earlier position. Hybrid mode breaks a tie by position. A missing winner raises rather than substituting another text.

Completion instead queries the start of normalized exact names. SQLite reads them in its existing name-index order.
PostgreSQL and OpenSearch order by bounded prefix keys, then compare whole names where those keys tie. Each store
returns the original texts in normalized-name, key and source order, with one entry per name and record. The first
kind, then the first field of that kind, wins. Filters apply before the limit. The engine attaches the serving manifest.
Builds on PostgreSQL or OpenSearch without the completion structures can still serve ordinary searches.

### What belongs to a store

- **Lexical scores:** SQLite and OpenSearch have BM25. PostgreSQL's
  [ranking functions](https://www.postgresql.org/docs/current/textsearch-controls.html) use no information about
  the whole collection, so a common word counts as much as a rare one. So the PostgreSQL store computes BM25 in SQL,
  with the constants of SQLite, from the number of fields that hold a word and the length of each field. Its scores are
  those of SQLite except for rounding. Measured on made-up texts, 900,000 fields and 60 queries: the ten best fields by
  `ts_rank` share 0.2 to 1.6 fields with the ten best by SQLite. The price is time for very common words, see
  [PostgreSQL format 1](#postgresql-format-1).
- **Approximate search:** optional, never the default. It changes results and needs its own evaluation. An
  index of [pgvector](https://github.com/pgvector/pgvector) takes at most 2,000 dimensions for `vector` and 4,000 for
  `halfvec`; exact search takes up to 16,000.

So scores of two stores are not comparable, and evaluation floors are not portable.

### Identity of a ranking

The identity is one line of JSON with sorted keys: the ranking of the store, the version of the fusion, the version of
the analyser and both weights. With `Ranking(plurals='english_v1')` it also holds `"plurals":"english_v1"`; the default identity is unchanged. The plural rule adds words to lexical queries only. It does not change `words` in a stored manifest. The ranking of the store holds its own version, the number of
candidates (its window), the parameters of an approximate index and, for a remote store, the major version of the service. An
upgrade to another major version can change scores, so it needs a new evaluation. Minor versions are not included, because each of them would stop production builds from
being served; the conformance suite runs on the lowest and the newest supported version instead. The SQLite
version is not included for the same reason, and neither is the version of pgvector: the search is exact, so pgvector
only multiplies vectors.

The ranking version is a number of the store, not the version of the package. It is raised only by a change
that alters scores or their order by more than rounding. A test compares recorded scores under that number, so a change without a
new number fails. The engine has such a number for the fusion and one for the analyser. The caller sets the weights and
parameters on the handle. Both weights are stored as given, because 1 - 0.55 is not 0.45 for a computer. An evaluation
report stores the identity, and a production build is served only with a ranking that it was admitted with.
The similarity, cosine or dot product, belongs to the model: the provider states it, the manifest stores it, and a search
compares them. The engine changes no vector: a model that needs vectors of the length 1 has to give such vectors.

## Records

### Text

A profile lists the kinds of text in order of priority. For each kind it says whether a record can have
only one, and whether the text is embedded, searched by words and used for exact matches. The caller builds
joined texts or templates and passes them as a kind. A policy also has a name chosen by the caller, because
the engine cannot see how the texts were selected. A build that comes from a source configuration also stores a
SHA-256 digest of the text and attribute sections, taken from their parsed values in sorted JSON, and a
calibration is bound to both: a changed path under the same name does not pass. For records from the caller's own code there is only the name, so that binding rests on
what the caller declares. The manifest stores the name and the kinds; a search uses
the stored kinds, so a changed profile affects only new builds. A digest of the whole profile, with the order of the
kinds, is its identity. A calibration is bound to it, because the order decides between equal scores.

**Repeated text:** blank text is dropped. Text that a record repeats is stored once, under the first of its kinds,
as today. A later kind keeps its own copy only if it has a use (embedded, words or exact) that no stored copy of
the text has, so that no exact match is lost.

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
- All sources of a build have the same kinds in the same order, the same flags and the same attribute names, in any order. The name and digest of the text policy
  are stored for each source.
- A set of sources cannot contain the same source twice. Two releases of one source are two builds.

### Payload

The payload is stored as the caller supplied it, and the engine never reads an identity from it: source,
release and key are stored beside it. The engine no longer adds `code`, `terminology` and `release_version`.
The repeated check of all stored payloads ends. It was made for stores whose writer mixed releases, and no such
writer can produce schema 7. A payload that cannot be decoded still raises `IndexStorageError`, and the counts
are still compared before a build is first served.

## Source configuration

What is specific to a terminology is data that an operator supplies. The package contains no such data, so it is
tied to no terminology. The repository holds a configuration for NCIt as an example in `examples/`, which is not part of the wheel.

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

[must_equal]                  # refused if a record holds another value or none
source = "terminology"
release = "version"

[release]                     # only for pages over HTTP
address = "https://api-evsrest.nci.nih.gov/api/v1/metadata/terminologies?terminology=ncit&latest=true&tag=monthly"
version = "[].version"
date = "[].date"

[pages]
address = "https://api-evsrest.nci.nih.gov/api/v1/concept/ncit_{release}/search?include=summary,definitions,synonyms,properties&pageSize={size}&fromRecord={offset}"
size = 1000
total = "total"
records = "concepts"
```

| Key of a text | Default | Meaning |
| --- | --- | --- |
| `kind`, `path` | | Name of the kind, and where its texts are |
| `required` | no | A record without such a text is refused |
| `single` | no | A second text of this kind is refused |
| `embedded` | yes | The text gets a vector |
| `words` | yes | The text is searched by words |
| `exact` | no | A query that equals the text ranks the record first |

- **Paths** name keys, with at most one step into a list. `[]` takes every entry; `[type=Semantic_Type]` takes
  the entries whose `type` is that text. There are no other expressions, conditions or templates. A caller who
  needs more, such as joined texts, creates `SourceRecord` values in their own code.
- **Grammar:** a path is one or more steps joined by dots. A step is a key, and one step of the path may be followed
  by `[]` or by `[key=text]`. If the document itself is a list, the path starts with `[]`. A key holds ASCII letters, digits, `_` and `-`. The text holds any printable ASCII
  characters except brackets and must match exactly; there are no quotes and no escapes. A record key with any
  other character, such as a dot, cannot be named, and such a path is refused.
- **Validation is strict.** Unknown keys, a wrong type at a path and a missing required text are refused, and the
  error names the path and the record. A path that is absent, null or blank gives no text, because sources can contain
  such entries. `format`, `source`, `key`, `text_policy` and one `[[text]]` are required; everything else is optional. A
  section that is present needs all its keys, except `date`, the flags and one of the two entries of
  `[must_equal]`. A
  record without a key, or whose key does not match `key_pattern` as a whole, is refused.
- **Reading:** records come from JSON Lines files or from pages of JSON over HTTP. An address can
  contain `{release}`, `{offset}` and `{size}`, and nothing else is replaced. Inserted values are percent-encoded. Pages need
  `{release}` in their address or `release` in `[must_equal]`, else a release that changes meanwhile would go unnoticed.
  The version path must give exactly one text and the total a positive whole number. The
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

A set binds the sources, provider, model, revision, width, similarity, the digest of the profile with its text policies, and the
ranking. For
releases it either lists them or accepts any. In both cases every production build is evaluated against
the floors and needs all expected records before it can be activated. The [overview](index.md#evaluation) describes the file. A
report holds the binding, the SHA-256 of the file and the rank of every query.

A set is valid for one ranking on purpose: floors of one store say nothing about another one, and a new major version of a
database service can change scores. Each needs its own file with its own floors.

## Public API

An application must be able to switch the index off, or to replace it by a remote service, without a change
in the rest of its code. So the operations take and return plain data, and what they need is given once, when
the index is opened:

- **`SemanticIndex(store, provider=None, ranking=..., on_event=...)`** replaces `LocalIndex`. `SqliteStore(path)` opens
  a file. To change the model, open a second index on the same collection with the new provider, then rebuild and
  evaluate with it. From the activation of the new build on, an application with the old provider is refused, unless it
  pins the old build. So change the applications first with a pin, or together with the activation.
- **Without a provider**, listing, checking, activating, rolling back, discarding and word search work. Vector and
  hybrid search, `build`, `rebuild`, `upsert_records` and an evaluation are refused with `IndexCapabilityError`. With a provider, its identity is checked in every mode, as
  today.
- **`IndexReader`** is a protocol with the four read operations `get_active_manifest`, `verify_active`,
  `get_record_snapshot` and `search_page`. They take plain values only: texts, numbers, filters and pins. A local
  index, a client of a remote service and a stub that is switched off can take each other's place. The stub is the
  application's own; it raises `IndexCapabilityError` with the code `switched_off`.
- **`verify_active`** is the check for readiness. It reads the catalog, looks for lost rows
  (each time since 1.1.0), searches for a word that no text should hold, looks whether vectors can be compared, and checks the identity of the provider, without embedding anything. So it notices each time that a table of the build that a search needs, or its index in OpenSearch, is gone. It notices lost or hidden rows too, and then this handle refuses its searches until they are back. It does not notice everything that somebody changed by hand inside the database, such as a dropped column that is only read for the hits, like that of the payload, or a dropped index in SQLite. A search that needs a dropped column or inner table raises. Rows that are lost between two checks can simply be missing from the results. Its result says which modes this index can serve, so it does not fail
  for an index without a provider.
- **`build`** takes the records, their releases and a `Profile` with the text kinds and attribute names.
  `load_source(path)` reads a configuration, which contains a profile. `discard_build` is new.
- **Results** are objects with named fields, not tuples, so that a field can be added later. Manifests, records, hits and
  pages have `to_dict` and `from_dict`, so that a service can send them as JSON. A build id stays a text of 32
  lowercase hexadecimal characters.
- **Errors** are all of the class `SemanticIndexError` and have a stable code, a message and details as plain data. A
  search that cannot be answered as it is asked raises `IndexQueryError`, which is also a `ValueError`. A refused release
  still names the requested and the served one. Only a value that is wrong in the caller's code, such as a profile
  without kinds, raises a plain `ValueError`.
- `IndexStorageError.index_file` becomes `location`: a path, or a description without credentials.
- `concept_count`, `terminology` and `index_path` in the manifest become `counts`, `releases` and nothing;
  the index knows its location.

| Operation | Arguments | Result |
| --- | --- | --- |
| `get_active_manifest` | | Manifest, or nothing |
| `verify_active` | pin | Manifest and the modes this index can serve |
| `get_record_snapshot` | key, source, pin | Manifest and record, or nothing for a key that the build does not hold. Raises if no build is active |
| `search_page` | query, limit, mode (`lexical`, `vector` or `hybrid`), offset, condition, pin | Page: hits, total, window, manifest |
| `search_build` | build id, query, limit, mode, condition | Page |
| `list_builds` | | Every build with state, start, last activation, the mark of a rollback, reports, whether it is admitted under the ranking of this index, which one of another rule for words never is, and, if known, whether its builder is dead |
| `build` | records, releases, profile, kind | Manifest |
| `rebuild` | build id | Manifest |
| `upsert_records` | records, releases, profile | Manifest of the active sample; keeps one earlier build |
| `evaluate` | build id, evaluation set | Report |
| `read_vectors` | build id | Every embedded text with its vector |
| `export_vectors` | build id, a new folder | Manifest |
| `compare` | build id, questions, `final` | Report on other rankings; nothing is stored |
| `activate` | build id, keep | Manifest, and the builds that are not yet removed |
| `rollback` | build id to leave | The same |
| `discard_build` | build id | Nothing |
| `load_source` | A path | Source configuration with its profile |
| `Source.latest_release` | `fetch` | The latest release |
| `Source.read_pages` | Release and `fetch` | Context manager yielding an iterator of records |
| `Source.read_lines` | Iterable of byte lines and release | Iterator of records |
| `load_set`, `load_questions` | A path | Evaluation set, questions |

**Rollback** names the build to leave, so that a repeated call is harmless:

- If that build is active, it is marked as withdrawn, and the build that was activated last among those that are
  complete and not withdrawn becomes active. If there is none, the rollback is refused.
- If that build is already withdrawn, the call reports the active build and changes nothing.
- Otherwise the call is refused.

A withdrawn build does not count for `keep`, is not chosen by a pin of releases and can be discarded. `activate`
removes the mark. A rollback supersedes no build; the next activation tidies up.

**Retrieval time:** each release in a manifest has the time at which its reading began. The reader sets it, a caller with
their own records can state it, and a rebuild copies it. It is one value for a release, not one for a record: a
build holds a pinned release, whose content does not change while it is read. The start is the honest value, because
it never claims a later state than was read. For a file, the caller states the time; without it, the release has none. A
sample update keeps the earlier of the two times, or none if one is missing.

## Command for operators

`tsi <step> deployment.toml` runs one step, such as `tsi build deployment.toml`.
`python -P -m terminology_semantic_index` does the same where the command is not on the path; without `-P`, Python itself adds the current directory to the import
path. The command contains no rules: each step is one call of the public API; `build`, `sample` and `evaluate` first
read their files or pages with it. It uses only the standard library; vector
search, an evaluation and a comparison need NumPy.

| Step | Further arguments | Uses | Result |
| --- | --- | --- | --- |
| `list` | | Connection | All builds, and for each whether it is admitted under the ranking of the file |
| `binding` | build id | Connection | The model, profile and ranking that an evaluation set for this build has to name |
| `check` | `--mode MODE`, `--without-provider` | Connection; the provider if the file names one | The active build, its counts and the modes it can serve. Without `--mode` word search is enough |
| `activate` | build id, `--keep N` | Connection | The active build, and builds that are not yet removed |
| `rollback` | id of the build to leave | Connection | The same |
| `discard` | build id | Connection | `null` |
| `build` | `--sample`, `--records SOURCE=FILE`, `--release SOURCE=VERSION`, `--retrieved SOURCE=TIME` | Connection, provider; `fetch` for each source without a file | The new build with its id, for the next steps |
| `sample` | `--records`, `--release` and `--retrieved` as for `build` | Connection, provider | Adds the records to the active sample of the same release, or starts a new sample, and activates it. Refused if a production build is active |
| `rebuild` | build id | Connection, provider | The new build with its id |
| `evaluate` | build id | Connection, provider | The report, also if it did not pass |
| `export` | build id, `--to FOLDER` | Connection | The folder and the manifest |
| `compare` | build id, `--questions FILE`, `--final` | Connection, provider | The report on other rankings |

```toml
format = 1
sources = ["ncit.toml"]                      # all sources of the collection
evaluation = "ncit-26.11e.json"
provider = "your_package.model:provider"
fetch = "your_package.http:fetch"
keep = 1                                     # earlier builds that an activation keeps

[store]
kind = "sqlite"
path = "/var/lib/ncit/index.sqlite3"

[ranking]
lexical_weight = 0.3
vector_weight = 0.7
```

- **Only what a step needs is imported.** `list`, `activate`, `rollback` and `discard` never import the module of the
  provider, so they work in an incident in which the model cannot be loaded; `check --without-provider` does too. The
  provider therefore needs a module of its own: a file that names the same module for `provider` and another function
  is refused. The command cannot see what a module imports in turn: the module of the connection, and the package
  around it, must not import the model either.
- **Functions** are named as `package.module:function`. `provider` is called once without arguments and returns the
  provider, because loading a model is work that happens once. The others are used as they are, under the names that they have in
  Python: `fetch` takes an address and returns bytes, `connect` returns a connection, and `send` sends one request to
  OpenSearch. An error names the function and says how it is called. The module must be installed. The command does not add
  the current directory to the import path, so a file that lies there cannot become code.
- **Remote stores** have `kind = "postgresql"` with `schema`, `role` and `connect`, or `kind = "opensearch"` with `prefix` and
  `send`, instead of `path`.
- **Ranking:** the activation checks the ranking of the file. An application with another ranking serves the build only
  if it is admitted under that one too. After a change of ranking, evaluate the kept builds under it as well, before the new one is
  activated; otherwise a rollback is refused.
- **Sources in arguments:** the part `SOURCE=` can be left out if the file names one source. A file of records needs
  `--release`, and `--retrieved` is for files only. A source without a file is read over HTTPS: the release that
  `--release` names, or else the newest.
- **Paths** in the file are relative to the file, and paths in arguments to the current directory.
- **Trust:** the file is as trusted as code. It holds no secret, and neither does an argument: the functions get their
  own credentials. Unknown keys are refused, so a password that is entered there fails instead of being ignored. The
  error names the key, never its value.
- **Output:** the result is one JSON document on standard output. Each event is one line of JSON on standard error:
  `{"event": "index_activated", "details": {...}}`. Every failure ends with such a line, and prints no result:
  `{"event": "error", "code": "...", "message": "...", "details": {...}}`. What a function of the operator prints goes to
  standard error. A process that it starts must not write to standard output.
- **A result that is not good enough:** an evaluation that did not pass, and a check whose mode cannot be served, print their
  result and no error, and end with 5. So a script can tell them from an evaluation or a check that was not possible.
- **A failure in a function of the operator** names the function and the type of its exception, not its text, which can hold a password
  or a key. The details say how the function is called. `--show-errors` prints the whole traceback with it on standard error.
- **A copy for serving:** a step changes the store that the file names. If the application serves a copy of it, as in
  [Run a store safely](operations.md), publish the copy again, also after a rollback.

| Exit code | Meaning |
| --- | --- |
| 0 | Success, also if superseded builds are not yet removed |
| 1 | An unexpected error |
| 2 | A wrong call, deployment file, source file, evaluation set or file of questions |
| 3 | A store that is missing, locked, damaged or of an unsupported schema, or a change that lost the race ten times |
| 4 | A failure in a function of the operator |
| 5 | A refusal by a rule, also of a record or page that does not fit, if no build is active, an evaluation did not pass or a mode cannot be served |
| 130 | An interrupt from the keyboard |

The exit code is the coarse signal and the code of the error the precise one: 3 stands for a lock, which is worth another
try, and for a schema that this version will never read. After 1.0.0 a class can get more codes, but none moves to another
class. A `build` that is interrupted leaves no build that is served, and can be repeated.

## SQLite schema 7

| Table | Columns |
| --- | --- |
| `catalog` | `version`, `document`; one row. Each version is a new random text, so it never names another document, also not in a new file or after an old copy was restored |
| `builds` | `id`, `name`, `dimensions`, `similarity`, `state`, `totals`; `name` is the build id, and `id` its number in this file. The state is `open`, `finished` or, after a failed write, `spoiled`. The totals are the numbers of rows at the end of the build, which `counts` compares |
| `records` | `id`, `build`, `key`, `source`, `payload`; unique by build, key and source |
| `fields` | `id`, `build`, `record`, `position`, `kind`, `text`, `searched`, `name`, `slot`; `name` is the normalised text of an exact kind, `slot` the place of the field's vector among those of the record |
| `vectors` | `record`, `build`, `kinds`, `vector`; all vectors of a record in one value, as today |
| `attributes` | `build`, `record`, `name`, `position`, `value` |
| `fts_<build>` | One full-text table for each build, with the words that the engine made |

**The quick look.** `mark` gives the numbers of rows in the indexes, and the device and the inode of the file. It does not
read the tables, because the vectors of a large build are gigabytes. A deleted row leaves its indexes too. If the mark is
the same as before the last full count that passed, `verify_active` does not count again.

**Damage.** `counts` finds rows that a table or an index has lost, also in the tables of the word index. It does not
find bytes that changed inside a row, such as a letter of a text or a part of the word index: the digest of the file
that the operations page asks for shows them, and SQLite's `integrity_check`, for the word index in newer versions only.

**Refused files.** A file of something else or of another schema is not written. If another program was killed in the
middle of a transaction, SQLite first undoes that transaction, as for every reader.

**Publication.** A read-only `VACUUM INTO` copies a snapshot beside its final directory. The active build of the copy is
verified, then the file is hashed and flushed before installation. Publication returns a receipt after the parent
directory flush where supported. The published reader opens the file with `mode=ro`. It checks the receipt once per
handle and checks file identity, size, change time and SQLite sidecars around reads. It takes no write leases.
Permissions, not the receipt, keep writers away.

**During the development of 1.0.0** a store carried a schema number above 1000. The released schema is 7, and higher numbers are
refused, so a store of that time has to be built again.

A store with schema 6 or lower is not migrated. It is refused with its schema number and the advice to build
again from the source, and it is never opened for writing. The recorded scores of the original code stay as
expected values: the same records, built with schema 7, must give them to the last bit in a search without a filter and with the same weights, for ordinary text (rules 8 and 10).

## PostgreSQL format 1

`PostgresStore(connect, schema, role=..., statement_timeout=None)` keeps a collection in one schema. The first catalog creates the schema, or uses one
that an administrator made. The database needs the encoding UTF8 and the extension `vector`, which the store does not
create, because that can need more rights.

| Table | Columns |
| --- | --- |
| `catalog` | `version`, `document`, `format`; one row. Each version is a new random UUID, so it never names another document, also not after a schema was dropped or an old copy restored |
| `builds` | `build`, `dimensions`, `similarity`, `state`, `written`, `searched`, `length`, `totals`; the state is `open`, `writing` or `finished`; `written` is the number of records, `searched` the number of fields with words and `length` how many words they have on average; the totals are the numbers of rows at the end of the build, which `counts` compares |
| `records_<build>` | `number`, `key`, `source`, `payload`, `attributes` as `jsonb`, `fields`; the last is the number of fields |
| `fields_<build>` | `record`, `position`, `kind`, `text`, `name`, `words` as `tsvector`, `length` |
| `vectors_<build>` | `record`, `position`, `kind`, `embedding`; one row for each field, also without a vector |
| `words_<build>` | `word`, `holders`; made by `finish` |
| `parts_<build>` | `word`, `record`, `position`, `part`; the BM25 term factor before rarity weighting, made in the `finish` transaction. Older builds have no parts table |

Name completion adds a partial B-tree index on `left(name, 256) COLLATE "C"` to `fields_<build>` and a marker on the
table. `finish` creates both before `ANALYZE` in the same transaction. The completion read takes the index if it is
there, and reports a lost one if only the marker is left. It uses a bounded cursor, comparing full names where the indexed keys tie. This adds an index entry for each exact-enabled field
with a stored name, not a second copy of its text. Neither this index nor the parts table changes `builds.totals`.

Version 1.0 removes a build without dropping its parts table. `finish` now marks new parts tables with a comment, so
the sweep after a removal can recognize those leftovers. An unmarked table, including one made by version 1.1.0,
can still serve searches and is dropped with its own build. If already orphaned, it is left for the administrator to identify.

- **Connection:** the function `connect` returns a DB-API connection. Each transaction takes one and closes it, so a
  pool can lend them if `close` gives them back. Its driver takes `%s` parameters. The conformance suite passed with
  psycopg, psycopg2 and pg8000. The store writes arrays itself, because pg8000 does not quote the text `null`. Other
  settings, such as `lock_timeout` for a removal, belong to the connection. A connection in the middle of a transaction has an old snapshot, and undoing the transaction would lose what was set there. So the store refuses it:
  `connect` has to [commit a `SET`](adopting.md#what-the-application-supplies). If the driver does not show its state, the store rolls back.
- **Role and time limit:** the application has to name the role, because a connection does not tell which one was meant. Each transaction begins with one message: isolation, time limit, row security, `SAVEPOINT`, `SET LOCAL ROLE`, `SHOW role`. They are never sent one by one, because one of them alone could get into another transaction. So a driver that prepares every statement does not fit.
  `SAVEPOINT` fails outside of a transaction, where `SET LOCAL` would do nothing. `SHOW role` takes no snapshot, which `SELECT current_user` would do before the locks of a read. The isolation is changed in the message, which the server refuses inside of a savepoint, so a transaction does not begin inside of another one.
  The store looks at the role again with the first query of a build, before it gives the rows of each piece that it fetches, and at the end, where it also releases the savepoint. That has a name that no other call of the process has at that time, so it is there only if the transaction is still the same.
- **One connection for one transaction:** a connection has one role at a time. The store notes the connection of the driver for the whole process and refuses one that is in use, before it sends anything.
- **Row-level security:** every transaction sets `SET LOCAL row_security = off`. If a policy applies to the role, the statement fails, so no answer lacks a row without a sign.
- **The quick look:** `mark` reads one row of each of the four tables of a build in one statement, so a missing table or right, or a policy, is noticed by each `verify_active`. It also gives the minute, so in the next minute all rows are counted again. PostgreSQL has no quick way to count them.
- **Settings that change an answer:** a server, a database, a role or a client can set how NULL is read in an array (`array_nulls`), that an index gives only a sample (`gin_fuzzy_search_limit`), how many digits a number has, and more. Every transaction that writes, and every one that reads a build, first sets all of these itself, until its end.
- **Repeated statements:** psycopg 3 prepares a statement that one connection repeats, so with a pool PostgreSQL could take
  one plan for all values, which made some searches slower. Each read of a build therefore asks for plans
  for its own values (`plan_cache_mode`), until the end of its transaction.
- **Rights:** a reader needs `USAGE` on the schema and `SELECT` on its tables, which `ALTER DEFAULT PRIVILEGES` can
  grant for the tables of later builds. Builds are made and removed by the role that owns the tables.
- **Search path:** put pgvector into a schema of its own, in which only its owner can create objects, and set the search path of the connection to that
  schema alone, committed as above. The store needs nothing else there: its tables are named with their schema, and PostgreSQL searches its own functions first. A path that names `pg_catalog` after another schema changes that, and is refused. A role other than the owner needs `USAGE`
  on the schema of pgvector. The reason: the store calls functions by their name, and PostgreSQL prefers one whose types fit exactly, also over its own. So whoever may create
  a function in a schema on the path could have it run with the rights of the one who searches or builds. In a database that comes from PostgreSQL 14 or older, `public` can
  still be open to everybody.
- **A read** is one transaction with one snapshot. It first locks the build against a removal, and nothing else.
- **No space left** (SQLSTATE 53100, on the disk or in the shared memory): a comparison for a search by meaning or a hybrid one, a search by words that the server ranks, the count of hits and the end of a build are done once more in a new transaction without parallel workers, which take most of the shared memory. If that fails too, the error shows what the server said both times. The server can need some shared memory without workers as well, probably for its statistics, so the end of a build can fail twice.
- **Search by words** with `any` or `all` is ranked in the server, from `parts_<build>`: the best text of each record, the
  lowest and the highest score for the scale, the total and the order. Only the page is sent. Before it is given, the
  best score of each hit without an exact name and the number of its texts that qualify are computed once more from `fields_<build>`, and a
  difference is an error. So is a missing word score of any text that qualifies, also of a record with an exact name, and a lost record whose score reaches the page. Not
  noticed are a lost record that a filter would look at, a changed score of a text that is not the best one of a hit,
  though it can move the scale, and other changes to hits with an exact name: they are not ranked by words. A page that
  they fill usually needs no word scores, and then a missing one is not noticed either. [`verify_active`](operations.md#when-to-ask) counts the rows. A build
  without a readable parts table, and a phrase, send every text that qualifies, and Python ranks them. Both ways give
  the same answers to the last bit.
- **Hybrid search** on a build with a readable parts table joins the vectors with the scores of the words. If the words have many entries in the build (1,000 or
  more), each scan of the vectors looks them up once, for all its helpers together. A search that needs a second scan
  for its page looks them up again. Otherwise each
  helper would look up all words, and a join that does not fit into `work_mem` would write the vectors to the disk. The
  same statement compares how many entries the words have with how many met their vector row. A filter is
  sent as a list of record numbers: of those that pass, or of those that do not, whichever is shorter.
  In such a scan, with words or without, both together have to be as many records as were written. A hybrid search on a
  build without a readable parts table does not check this. If the caller asks for matched text, PostgreSQL computes
  word scores from the texts of the records on the page, not from the parts table. If no field has the scores used to
  rank a hit, the lookup raises `IndexStorageError`.
- **A write** first commits the state `writing`. Only the transaction with all its rows sets it back to `open`. So no
  handle finishes a build whose write stopped after that. If a write fails before, for example without a connection, the
  database does not know of it. The handle remembers it and does not finish the build, but another handle cannot know.
- **Damage at `finish` and `counts`.** Before finishing a build, the store compares two checksums of the words and
  their fields, and checks that every stored word-score factor is positive and finite. If any check fails, the build
  stays unfinished and the new table rolls back. The handle calls `counts` before its first search of a build. It checks
  the numbers of records, fields, vectors, words, names, attribute values and rows of word statistics. When the parts
  table is readable, `counts` also checks that its number of rows equals the sum of `holders` in the words table.
  See [what a later check can miss](operations.md#when-to-ask).
- **Damage during search.** The narrowed vector scan checks field counts per record with a checksum. A hybrid search
  using stored parts checks that each queried word has as many parts as its `holders` count, before filtering. The
  lexical-only search does not compare the statistics with the fields. A build that lost its row in `builds` or its
  table of records is damaged, not gone.
- **Vectors** of a cosine build are stored with the length 1, so that a similarity is one product.
- **Limits of PostgreSQL:** a vector at most 16,000 dimensions, and the different words of one field about 1 MB. Key and
  source together could have about 2,700 bytes; the engine already refuses more than 2,048. A text cannot hold the character NUL or a lone surrogate. A write that exceeds one raises. A word
  counts at most 256 times in one field.

**Prior prototype cost:** On NCIt 26.11e with PostgreSQL 18 and pgvector 1.0.0, the [December prototype](https://github.com/hniedner/terminology-semantic-index/issues/106#issuecomment-8041400182)
stored about 7.74 million parts. The table and its index used 460 MB (about 11% extra storage), and creating them took
12–16 seconds. These are prototype figures; the current implementation has not been measured on the full build.

**Measured** in a container with 2 GB of memory on a busy laptop, for 200,000 records with 900,000 fields and vectors of
768 dimensions. The tables take 4.2 GB, so not all of them fit into memory. Medians in seconds:

| Operation | PostgreSQL 15, pgvector 0.8.0 | PostgreSQL 19, pgvector 1.0.0 |
| --- | --- | --- |
| `candidates` without words, or with words that few fields hold | 2.4 | 1.4 |
| `candidates` with a word that a third of the fields holds | 3.8 | 2.8 |
| `candidates` with a filter that 9 of 10 records pass | 2.4 | 1.4 |
| `candidates` with a filter that 1 of 130 records passes | 0.06 | 0.05 |
| `words` that few fields hold | 0.01 | 0.01 |
| `words` with a word that a third of the fields holds | 1.4 | 1.4 |
| `words` with 64 words, which 4 of 10 fields hold | 1.7 | 1.7 |
| `total` | 0.01 to 0.5 | 0.01 to 0.2 |
| `finish` | 6.6 | 5.0 |

`write` stores about 2,100 fields in one second, so 900,000 take 7 minutes, without the time to embed them.

So the search is exact and has no window.

## OpenSearch format 1

`OpenSearchStore(send, prefix)` keeps a collection in indexes whose names begin with the prefix. It needs OpenSearch
2.19.0 or later with the k-NN plugin, which the usual distribution has. Amazon OpenSearch Service has not been tested yet.

| Index | Documents |
| --- | --- |
| `<prefix>-catalog` | One: `version`, `document`, `format`. Each version is a new random UUID. It is the `routing` of the document too, because OpenSearch gives that without loading the document. With one shard, a routing changes nothing else. A catalog that a candidate of 1.0.0 wrote has none until its next change |
| `<prefix>-<build>` | For each field its words, the hash of its name, its vector and the attributes of the record. A named field in a new build also stores `name_prefix`, at most 256 normalized characters, for completion. For each record its payload and its texts, and all words and names of its fields for the exact total. For each call of `write` how many records and fields it brings. At the end the totals |

Each index has an alias `<index>-write`. Every write goes through it and requires it, so a write never makes an index.

- **Requests:** `send(method, path, body)` sends one HTTP request and returns the status and the body of the answer.
  - The path begins with `/`, and path and query are ASCII. The body is JSON in bytes or `None`. The function
    always sets `Content-Type: application/json`, also for `_bulk`, and may compress the body.
  - It returns every answer, also 404, and raises an `OSError` if there is none, and a `TimeoutError` if it stopped waiting. The store reports that as `IndexStorageError`, or `StoreTimeoutError`,
    with the type of the error only, because its text can hold an address with a password.
  - Address, credentials, TLS, signature, time limits and the repetition of a request without an answer belong to it. A
    request may be repeated soon after: a document has the same id each time and one that is there stays, and an index and the catalog
    say which call made them. A creation that arrives after the build was removed leaves an empty index that no catalog names.
- **Rights** in the terms of OpenSearch's security plugin. Every check of the store passes with them in CI, on two nodes of 3.10.1. A trial on
  2.19.0 and 3.10.1 showed that a step fails without any one of those on the indexes, except for four rights of the builder (seen on 3.10.1). Without `indices:admin/flush*`,
  `indices:admin/forcemerge*` or `indices:monitor/stats*` a large build stays larger than it has to be, and only the event `index_build_not_compacted` says so. Without
  `indices:admin/delete` the rows of removed builds stay, with the event `index_build_removal_pending`. So a trial with a small build does not show that they are missing. No request holds a wildcard. Rights on `ncit-*` also cover a collection
  with the prefix `ncit-internal`, so give collections that need separate rights prefixes of which none begins with another one and `-`.

  | Role | On the cluster | On `<prefix>-*` |
  | --- | --- | --- |
  | Reader | `cluster:monitor/main`, `indices:data/read/mget` | `indices:data/read/search`, `indices:data/read/get`, `indices:data/read/mget*`, `indices:admin/mappings/get`, `indices:monitor/settings/get`. Better also `indices:monitor/stats*`: without it a lost catalog looks as if there were no collection |
  | Builder, in addition | `indices:data/write/bulk` | `indices:admin/create`, `indices:admin/aliases`, `indices:admin/delete`, `indices:admin/refresh*`, `indices:admin/block/add*`, `indices:admin/flush*`, `indices:admin/forcemerge*`, `indices:monitor/stats*`, `indices:monitor/settings/get`, `indices:data/write/index`, `indices:data/write/bulk*` |
- **Refused** when the collection is created: a server that does not call itself OpenSearch, as in its compatibility
  mode; an older version; and one without the k-NN plugin. Refused at the start of each build, before a record is stored: a server without
  inline scripts in Painless or without expensive queries (`search.allow_expensive_queries`), and one that copies indexes by segment
  replication, as the OR1, OR2, OM2 and OI2 instances of Amazon do. Amazon OpenSearch Serverless is not supported.
- **Index templates.** After the store has made an index, it reads mapping and settings back and compares them with what it asked for. **Whatever is missing, changed or added is refused** with `IndexCapabilityError`, which names it. Only a limit that the store sets, such as `max_result_window`, can be higher than that, because no answer depends on it. For the catalog that happens before anything is embedded, and for a build after the first batch of texts, which tells the width of the vectors. So a template that came after the collection was begun costs that batch. Both are compared once more at the end of a build.
  - A template may set where and how copies are kept and what is logged: `number_of_replicas`, `auto_expand_replicas`, `routing.allocation.*`, `unassigned.node_left.*`, `priority`, `hidden`, `refresh_interval`, `codec`, `merge.*`, `translog.*` except `durability`, `requests.cache.enable`, `search.slowlog.*` and `indexing.slowlog.*`. Notes of others in `_meta` do not matter.
  - Everything else is refused, also what would do no harm. That includes a policy of index state management in the settings, because a policy can close or delete a build.
  - **If a legacy template (`PUT /_template`) is in the way and you may not change it:** make a composable one (`PUT /_index_template`) for `<prefix>-*` with a high `priority` and an empty `template`. OpenSearch then uses no legacy template for these indexes.
  - **Some templates are refused by the server itself,** such as one with `index.sort.field` for a field that the index does not have, or with `soft_deletes.enabled: false`. The store then has no index to compare, and the error is `OpenSearch refused PUT ...: 400` with the code `storage` and names no setting. So if a new index is refused with a status 400, look at the templates for `<prefix>-*` first: `GET /_index_template` and `GET /_template`.
  - **A refused template can leave an empty index of the catalog behind,** if the server could not start it or does not let the store look at it, such as with an allocation to nodes that do not exist, or with `index.blocks.metadata` or `index.blocks.read_only`. Correct the template. If the next build is still refused and there was no collection before, delete the index with `DELETE /<prefix>-catalog`. **Never do that if the collection has builds,** because the catalog is all that knows them.
  - **An index behind an alias of its name is not served.** The store asks for its indexes by their own names. So a copy, or a snapshot that was restored under another name, does not serve with an alias of the old name (`An answer of OpenSearch lacks <index>.mappings`). Restore a snapshot under the same name.
  - **If a finished index is refused:** set back what was changed, which loses nothing. If that is not possible, `rebuild` makes a new build from the stored records, and is refused if the change hides some of them.
  - **Masked fields:** the store looks for one record that has an attribute, reads what it and up to ten others keep, without their payload, and asks the server for a record by an attribute, a name and a word that it holds. If the server does not find it, `IndexCapabilityError` names the field. With a mask on `record`, OpenSearch 2.19.0 can fail with an error of its own, and the reader is refused with that `IndexStorageError`. These are four requests, whatever the size of the build. When a filter is in use, `exact`, `total`, `total_all` and `complete_names` ask for that known record by its id and attribute after collecting their result, before returning it. Completion with a blank prefix does not search for names. `words`, `words_all` and `candidates` do not repeat the check. In a filtered search the engine calls `page_fields` only after a checked read and after the total is known. OpenSearch 2.19.0 and 3.10.1 find no value of a masked field, also not one that the pattern of the mask leaves as it is, so one record is enough. A test on a real server holds that. Before the first search by meaning of a handle, and in `verify_active`, one vector is read: OpenSearch 2.19 gives a masked one another width, and for OpenSearch 3 no document has one. If none is found, the store compares with the number of vectors that it wrote down at the end of the build. If that number is lost, it raises an error, because nobody can tell. **After a check has found a difference,** the handle forgets that it has checked the build, so each later search checks it as a first one does, and is refused until the difference is gone. A time limit, a lock or a server with too much to do does not count as a difference. After a lost connection the next search checks once.
  - `verify_active`, `activate` and `rollback` compare again each time, together with the numbers of rows and the scores, and a search once for each `SemanticIndex`. For a finished build it accepts what was only added, because a newer server can show more than the one before: OpenSearch 3.10 shows `doc_values` for a vector and 2.19 does not. A `search_analyzer`, `norms` or `boost` that somebody added is refused. In a build of 1.0.0rc1 or 1.0.0rc2, which was not compared when it was made, everything added to the mapping is refused. What counts only while documents are written is not compared then: the limits of a mapping (`mapping.*`), `translog.*`, `default_pipeline` and `final_pipeline`.
  - This was tried on 2.19.0 and 3.10.1, and not on Amazon OpenSearch Service. If a service adds a setting by itself, a build is refused there although nothing is wrong: please [report it](https://github.com/hniedner/terminology-semantic-index/issues) with the message.
- **A lost catalog:** if the document of the catalog is gone while its index is there, the statistics of the index still tell that something was written. The store then says that the catalog is lost, and begins no new collection beside the old indexes. A role that may not read the statistics gets `no_collection`, and the message says that this can be the reason.
  If the whole index `<prefix>-catalog` is gone, nothing tells of the old builds: delete the indexes `<prefix>-` with 32 hexadecimal digits before you build again.
- **Replicas** are not set, so the default of the cluster or an index template decides. A replica that is missing at the end of a
  build is made from the primary shard later.
- **One primary shard** holds a build, because the weight of a word is counted for each shard. OpenSearch advises at most some tens of
  gigabytes for a shard. NCIt has about 3 GB of vectors.
- **Too much to do:** a server with a full queue refuses single documents of a request, or all of it. While a build is made, the store sends every request that was refused again, five times
  in 31 seconds, and then raises `IndexStorageError` with the code `store_overloaded`. If the server stays full, the build then cleans up, which waits in the same way. A search gets this error at once, unless it has read a part of its answer: between the parts of a large page or an export, which can have filled the memory of the server themselves, a request is sent again three times in 7 seconds, and the error comes if the server is still full. The look into the catalog after the last of several parts is sent again in the same way, each of its requests: the version, and the whole catalog if it has changed or a candidate wrote it. After a page of one part it is not. If that look does not come, because the caller was interrupted or used the store directly, the next request of the same thread ends this patience, unless it is such a look, also one of another handle: on a full server that one waits up to 7 seconds before the error. A full disk has the same status, and is told
  at once as `cluster_block_exception`. One request writes or reads at most 5 MiB of documents, unless one document is
  larger. For that each record says how many bytes it stores. A build of 1.0.0rc1 or 1.0.0rc2 does not, so 50 of its records are read at once.
- **A write** first stores how many records and fields follow. `finish` compares these numbers with the documents that a search finds,
  stores the totals and blocks further writes. If a write fails before its numbers are stored, the server does not know of it. The
  handle remembers it and does not finish the build, but another handle cannot know.
- **Space.** OpenSearch keeps a second copy of each document, vectors included, to bring other copies of the shard up to date. When the catalog
  has a build as complete, the engine calls `compact`, which frees it: a commit, a wait until no copy of the shard needs the documents again, a merge to
  one segment, and a refresh. For NCIt without replicas a build then takes 3.1 GB, where it took 11.5 GB before. Meanwhile it needs up to 14 GB.
    - The server renews its retention leases every 30 seconds, and the merge takes its time: at the size of NCIt it all took between 1.3 and 3.4 minutes on three machines, part of it waiting. If the merge request gets no answer, or a copy does not show one segment after it, the engine watches for up to 10 minutes. The nodes that serve do this work.
    - The order matters. A merge that comes before the leases have moved leaves one segment that still has everything, and no later merge writes that segment again.
      A copy that has one segment already therefore stays as it is.
    - A copy whose node leaves in this time holds up the merge only by its lease. If the lease had not moved yet, it can stay for up to 12 hours: the wait
      of two minutes runs out, and nothing is merged. If it had moved, the merge goes ahead without that copy, which can keep its space until the
      build is replaced.
    - A build with less than 32 MiB of vectors (their number × dimensions × 4 bytes) is left as it is too, so that a sample or a small update does not
      wait. This limit is a judgement, not a measurement: about 100 MB stay in use at most, if the texts are not much larger than the vectors.
    - If it fails, the build is not lost: it is complete, can serve, and only takes more space. The event `index_build_not_compacted` says what
      happened and which requests finish the work. The leases have moved when `GET /<index>/_stats?level=shards` shows for every copy
      each `retaining_seq_no` above `max_seq_no`, and `commit.user_data.local_checkpoint` not below it.
- **Damage.** `counts` finds lost records, fields, vectors, words and names by their numbers, and `candidates` a record that lost
  some of its fields. A search that misses a shard, or that the server stopped, raises.
- **Search** compares every vector that passes the filter, in a script of the store with 64-bit numbers. The function of the
  plugin is faster, but on 3.10.1 it gave scores that differed by up to 2e-7 while the server warmed up, and so could move a
  record to another page. A similarity comes back with an error of about 1e-7 of the lengths of the two vectors multiplied,
  which are 1 for the cosine. Records that are closer to each other than that can count as equal, and are then ordered by key
  and source.
- **Window:** 1,000 records by words and 1,000 by vector. The first 1,000 records of a search can be paged.
- **Page fields:** the optional matched-text read recomputes raw scores only for page records and reads their stored
  fields in batches bounded by the records' stored-byte counts. It does not retrieve the payload again.
- **Long texts:** names and values of attributes are stored as SHA-256 beside the text, because OpenSearch indexes no value of more
  than 32,766 bytes.

## Outside 1.0.0

- **Amazon OpenSearch Serverless**, for the reasons above.
- **Migration** of stores from earlier versions.
- **Reuse of vectors** between builds.
- **Text units longer than the model's input.** The provider decides how it shortens a text.
- **The conformance suite as a public module,** so that others can write a store for any vector database and prove it. A candidate for a minor version.
