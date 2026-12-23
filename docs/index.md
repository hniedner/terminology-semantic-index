# Terminology semantic index

The engine builds and searches SQLite snapshots from versioned terminology records. A build
names its source, release, and embedding model revision. What is specific to one source is in
its `SourceProfile`, which every `LocalIndex` needs. `ncit.PROFILE` is the profile for the NCI
Thesaurus (NCIt).

Page reconciliation produces `SourceRecord` values. The caller completes them with the fields
and status to index and passes them to the engine with their `SourceRelease`. The engine can build, reopen, search, activate,
and roll back a snapshot. BM25 needs no optional dependency; vector and hybrid search use the
`index` extra, which loads NumPy only when needed.
`PageQuery` requires a query of at most 10,000 characters, a positive limit, a nonnegative
offset, and a mode of `bm25`, `vector`, or `hybrid`. `search` and `search_build` return at most
ten hits, ranked by hybrid score, unless told otherwise. Invalid page arguments raise `ValueError`
before ranking or embedding. With a `status`, a search ranks and counts only the records whose
stored status equals it.

BM25 matches only the first 64 words of a query. SQLite still scores every field that holds one of
them, so the time grows with the store and with how often the words occur in its fields. As a
measurement, not a limit: 64 words that every field contains took about 10 seconds on a synthetic
store of NCIt's size (214,000 records, 927,000 fields) on a laptop, and an ordinary query one or
two. A service that takes queries from users should set its own, lower limit on their length. A
running search cannot be cancelled: a timeout in the caller does not stop its work.

The caller supplies an [`EmbeddingProvider`](#embedding-provider) for snapshot build and search.
The package does not load models. It includes a deterministic hashing provider for offline tests
and development.

## Source profile

| Field | Meaning |
| --- | --- |
| `file_name` | The database file in the caller's data directory, a plain name. |
| `identity_paths` | Payload keys that must equal the build's source or version wherever a record holds them. An omitted key is allowed, an explicit null is not. Keys are printable ASCII without quotation marks or backslashes. A stored record that repeats a key on the way to such a value is refused. |
| `project` | Turns a stored payload into the fields and status to index. Needed to migrate a store older than schema 6, and later to rebuild a build in it that is marked `needs_rebuild`, which has no field rows. |

## Record contract

- **Input:** `build` and `upsert_records` take `SourceRecord` values and one `SourceRelease`.
  Fields have the kind `name`, `synonym` or `definition`, with at most one name. Blank text is
  skipped. Identical text is indexed once, under the first of these kinds.
- **Payload:** stored as supplied, and must be valid JSON: NaN and infinite numbers are refused. The keys `code`, `terminology` and `release_version` are
  reserved: the engine appends the ones that are missing and refuses other values. A record
  that states none of them is accepted into the release the caller names.
- **Output:** a hit's `record` and `get_record_snapshot` give a `StoredRecord` with the key,
  source, release and parsed payload. `ncit.Concept` converts to and from these types.
- **Rebuild and sample updates:** the stored fields, status and payload text are copied. A
  change in what a caller indexes therefore needs a new build from the source. A stored record
  whose field rows do not match its vectors raises `IndexStorageError`; it is not repaired.
- **Limits:** one source per store, one release per build, at most one name and one status text
  per record, and no search filter other than the status. A record key can be any nonempty text
  without NUL characters. See also the [limits on records](operations.md#limits-on-records) and
  the [current limits](adopting.md#current-limits) of the package.

## Embedding provider

The provider is where the model, the place it is loaded from and its parameters are configured.
The engine loads nothing and assumes no model, vendor or number of dimensions. It stores the
provider's identity with every build and compares it:

| Attribute | Must state | Must not state |
| --- | --- | --- |
| `name` | The kind of provider, such as `sentence-transformers` | |
| `model` | The public name of the model | A path, address or cache it was loaded from |
| `revision` | Everything else that changes a vector: the weights, pooling, normalisation, maximum length, precision, a prefix or instruction for records or for queries | The place it was loaded from |

- **Same model from another place:** a mirror, a directory or a hub give the same identity if the
  content is the same. A provider that reports the revision of a known copy must first compare
  the content with a known hash of that copy. The engine cannot check this.
- **Other parameters:** a provider whose pooling or any other parameter in the table differs must
  report another `revision`, also when the weights are the same. Otherwise builds, searches and
  evaluation floors mix vectors that do not belong together, without an error. A default of the
  library that runs the model counts as a parameter: set it explicitly, or an upgrade can change
  the vectors under the same revision.
- **Hosted service:** if the service publishes a model version that never changes, report it as
  `revision`, together with the other parameters in the table. Otherwise leave it `None`. Such a provider can build and serve samples. It
  cannot pass an evaluation, so it cannot serve a production build.
- **Batches:** a build passes all texts of 64 records in one call. A provider whose service takes
  fewer texts splits them itself.
- **Queries:** a build passes records to `embed`, and a search passes its query to `embed_query`. By
  default that method calls `embed`. Override it for a model that needs another prefix or
  instruction for queries. A change of it is a change of `revision`, so it needs a new build and
  a new calibration.

A search with another name, model or revision than the build's is refused, and so is a query
vector with another number of dimensions. A build that stores no revision is served, and the
store emits `index_model_revision_unknown`.
A sample update embeds all records of the sample again, so it accepts another revision of the
same model and stores that one. To change the model, build again or `rebuild` with the new
provider and activate the result; a production build needs a new evaluation first.

**Another model needs its own calibration.** Write an evaluation set with judgments for the
release, and state the terminology, provider, model, revision and dimensions together with floors
measured on that build. Load it with `evaluation_sets.load_set` and pass it to `evaluate_build`.

These values are fixed in this release, because the packaged floors were measured with them: the
hybrid weights (0.55 for BM25, 0.45 for the vector score), the top score for a query that equals
a record's name, the first 64 words of a query that BM25 matches (parts joined by a hyphen or an
underscore are words of their own), Hit@5 and the ten ranks that `evaluate_build` scores. The
number of records per embedding call (64) and the largest evaluation cutoff (1,000) are fixed
too. The engine's results do not depend on them, but a model can return slightly different
numbers for another batch.

## Where a store can live

A store must be on a local file system of the host or container. On AWS that is EBS, instance store
or the ephemeral storage of a Fargate task. Network file systems such as EFS or NFS are not
supported, because SQLite's write-ahead log does not work over them; the engine does not detect
them.

The process must be able to write to the directory of a store it builds, and also of a store it only
searches, because SQLite keeps write-ahead log files beside the database. The exception is a copy
made for read-only storage. [Run a store safely](operations.md) describes how to make that copy, how
to move or replace a store, and what space and SQLite version it needs.

## Evaluation and calibration

1. **Load judgments:** `evaluation_sets.load_set` reads a versioned set and rejects incomplete or
   malformed calibration. Sets and judgments built in code follow the same rules. A caller can
   pass a `code_pattern` that every expected code must match. A set may name the `terminology`
   and `embedding_revision` it was measured with; `evaluate_build` needs both.
   The `ncit` module loads NCIt sets: codes are `C` followed by digits, with no leading zero, and
   the two packaged versions accept only the terminology and revision they were measured with.
   Only these loaders check that, so a version id in a report does not prove by itself that the
   packaged calibration was used; the report also holds the thresholds and revision it applied.
   `ncit.production_set()` selects the packaged `ncit-26.11e-sapbert-v1` set.
   `ncit-26.09d-sapbert-v1` remains packaged for explicit historical evaluation. Both sets come
   from [MCP 954ffd68](https://github.com/CBIIT/nci-sip-mcp/tree/954ffd687bb768a74010e9a64a9a916bcce1c10c/src/nci_sip_mcp/data).
2. **Rank:** `evaluate_retrieval` ranks an active or explicitly selected completed build with
   the caller's provider. One run scores one build, even if another is activated meanwhile;
   if that build is removed, the next query of the run raises.
   Queries must be distinct after surrounding whitespace is removed; reports keep the original
   text. `EvaluationOptions` selects the build, scoring modes, and cutoff.
   It stores the ordered modes at construction, so callers can reuse the same options.
   It records per-query rankings and Hit@1, Hit@5 and mean reciprocal
   rank. A miss contributes zero without shrinking the denominator. The default limit is ten.
   BM25 does not need NumPy; vector and hybrid modes need `index`.
3. **Record evidence:** `evaluate_build` checks the candidate's terminology, provider, model,
   embedding revision, dimensions and release against the set. It refuses a set that names no
   terminology or no embedding revision, and a build whose revision is unknown. A set marked
   `test_only` can evaluate sample and legacy builds but is refused for a production build.
   Reports stored before this rule stay valid. Every expected code must be present for the
   report to pass, even if another alternative ranks first. Vector and hybrid each have their
   own Hit@5 and MRR@10 floors. The summary score is the smaller of their MRR@10 values. BM25
   is reported but not gated. If the candidate disappears before the report can be written,
   evaluation raises.
4. **Activate separately:** Evaluation never activates a build. A production candidate needs
   a passing report bound to that build. Rebuilds need fresh evidence. Activation keeps the
   report it relied on in `admission_report`.
5. **Evaluate again:** `evaluation_report` always holds the latest report, also a failed one. A
   build that was activated before stays available for rollback on its `admission_report`, and
   the store emits `index_evaluation_regressed`. A build that was never activated is judged on
   its latest report. A build that was already inactive when a store from before this field was
   first used with this version has no `admission_report` until its next activation, so do not evaluate it
   again before then. A package version from before this field drops it when it records an
   evaluation and does not write it when it activates a build, so do not evaluate or activate
   with an older version once a store is in use with this one.

The shipped floors are engineering regression floors, not clinical or acceptance validation.
The [26.11e full-corpus report](https://github.com/CBIIT/nci-sip-mcp/blob/954ffd687bb768a74010e9a64a9a916bcce1c10c/docs/evaluation/ncit-26.11e-sapbert-v1.json)
and [26.09d notes](https://github.com/CBIIT/nci-sip-mcp/blob/954ffd687bb768a74010e9a64a9a916bcce1c10c/docs/evaluation/ncit-v1-notes.md)
record the corpus, measurement and model revision. The offline tests supply recorded
deterministic vectors and use test-only floors. They do not download weights, measure
SapBERT quality, or replace the measured floors.

Both NCIt sets are bound to commit `090663c3ae57bf35ffe4d0d468a2a88d03051a4d` of
`cambridgeltl/SapBERT-from-PubMedBERT-fulltext`. That revision stands for the weights as they were
used in the measurement:

| Parameter | Value | Where it comes from |
| --- | --- | --- |
| Normalisation | L2 | Set by the [provider](https://github.com/CBIIT/nci-sip-mcp/blob/241221a/src/ncit_index/embeddings.py#L70-L75) |
| Text prefix | none | The provider and the model set none |
| Pooling | mean over the tokens | Library default, because the model has no pooling configuration at that commit |
| Maximum length | 512 tokens | The model's `max_position_embeddings`, applied by the library |
| Precision | float32 weights and stored vectors | The weight file and the provider |

The evidence records the library, sentence-transformers 6.3.0 for 26.11e and 6.1.0 for 26.09d, but
not the last three values. They were established afterwards, by reading the sources and by loading
the model at that commit with both library versions. The measurement itself was not repeated. A
provider that uses other values, for example the `[CLS]` pooling in the model card's example, must
report another revision and needs its own floors.

The standalone EVS reader remains separate. See the
[extraction plan](https://github.com/CBIIT/nci-sip-mcp/issues/1386).

## Schema-6 compatibility

Stores written by nci-sip-mcp stay usable with `ncit.PROFILE`:

1. **Open:** the profile names the file `nci_si.sqlite3`. A store older than schema 6 is migrated
   with the profile's projection; without one it is refused. A record that the projection cannot
   read stops the migration. In both cases the content stays unchanged.
   A schema-5 migration checks each field vector's width against its build before packing it. If
   the manifest has no width, all vectors in that build must still have one nonzero width; the
   migration leaves the manifest's width unknown. An invalid width leaves schema 5 intact.
   A build migrated from an older schema than 5 has no field rows, so its rebuild uses the
   projection.
2. **Build:** `ncit.Concept` is the EVS-shaped record. The profile takes `preferred_name` as the
   name, `evidence.synonyms[].name`, `evidence.definitions[].definition`, and
   `raw.conceptStatus` as the status. A missing status stays NULL.
3. **Check identity:** the profile adds `raw.terminology` and `raw.version` as identity paths, for
   every source in its store.

## Stored checks

Every record's source and release must match its build, and its payload must hold the key of its
own row. The build and the stored checks apply the same rule. The stored checks read the
payloads, not just the manifest. Active and candidate searches make them before embedding the
query, once per build while the process has the store open. Builds are immutable, so searches do
not detect a later outside edit until every handle in the process is closed; activation and
rebuild always check again.

The same checks compare the rows of the build with each other and with the number of records it was
written with. A build that lost or gained records, vectors, fields or search texts, or holds rows
of another record, is refused as incomplete instead of giving fewer results or a smaller rebuild.
A build marked `needs_rebuild` is not counted.

**What the checks do not find:** values that changed while the rows stayed. A changed text, status
or vector, or damage inside the search index, gives other results without an error. A lost manifest
looks like a store without that build. To exclude both, [publish a copy](operations.md#publish-a-store)
and compare its SHA-256 before each start.

A sample update keeps its build private until one transaction checks the active build and
completes and activates the sample. If the active build changed, that transaction discards
only the sample's unfinished build. Activation and rollback keep the former active build;
cleanup deletes only inactive builds still marked `building` or `superseded`.

## Damaged and missing stores

A store that cannot be used raises `IndexStorageError`, whose `index_file` is the file that is
open, also after it was copied from where it was built:

- the file is not readable, not a database or full, or the data directory cannot be created;
- a table is missing, a build manifest is damaged, or a text is not valid UTF-8. The error does
  not repeat stored text;
- a build is incomplete, or a search reads a vector, field kind or position that does not fit;
- the file holds the tables of another application. Nothing is written to it;
- the file disappeared after the store was opened. It is not created again. A `LocalIndex` that is
  opened on a wrong or empty directory still creates a new, empty store there, and reports that no
  index is active.

A damaged store is not repaired. Restore it from a copy, or build again from the source in a new
directory: a store with a damaged manifest refuses new builds, and the error names that manifest. SQLite
older than 3.37.2 is refused with `IndexCapabilityError` when a store is opened.
