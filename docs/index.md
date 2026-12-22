# Terminology semantic index

The engine builds and searches SQLite snapshots from versioned terminology records. A build
names its source, release, and embedding model revision. The engine retains the NCI Thesaurus
(NCIt) record policy without importing the MCP server.

Page reconciliation produces `SourceRecord` values. The caller maps those values to `Concept`
records before passing them to the engine. The engine can build, reopen, search, activate,
and roll back a snapshot. BM25 needs no optional dependency; vector and hybrid search use the
`index` extra, which loads NumPy only when needed.
`PageQuery` requires a positive limit, a nonnegative offset, and a mode of `bm25`, `vector`,
or `hybrid`. Invalid page arguments raise `ValueError` before ranking or embedding.

The caller supplies an `EmbeddingProvider` for snapshot build and search. It identifies the
embedding model and revision and returns one vector per text in input order. The package does
not load models. It includes a deterministic hashing provider for offline tests and development.

Evaluation, calibration, and the standalone EVS reader are separate work. Follow the
[extraction plan](https://github.com/CBIIT/nci-sip-mcp/issues/1386) for the release sequence.

## Schema-6 compatibility

1. **Open:** The engine opens `nci_si.sqlite3` in the caller's data directory.
   A schema-5 migration checks each field vector's width against its build before packing it.
  If the manifest has no width, all vectors in that build must still have one nonzero width;
  the migration leaves the manifest's width unknown. An invalid width leaves schema 5 intact.
   Rebuilding a migrated snapshot reads each complete stored JSON record, even when it spans lines.
2. **Build:** From the EVS-shaped `Concept`, the engine indexes `preferred_name`,
   `evidence.synonyms[].name`, and `evidence.definitions[].definition` in that order. Blank
   text is skipped. Identical text is indexed once under the first field kind. The writer
   copies `raw.conceptStatus` to the SQLite `status` column for retirement filtering; a
   missing value stays NULL.
3. **Check identity:** Every concept's source and release must match its build. For source
   `ncit`, any present `raw.terminology` and `raw.version` must also match. The build validator
   and stored-payload SQL both allow omitted raw identity keys and reject conflicting values,
   including explicit nulls. The stored checks read the concept payload, not just the manifest.
4. **Report errors:** Some compatibility messages still name NCIt or refer to MCP commands
   (`index-builds`, `index-rebuild`, `index-sample`, `index-activate`). The library does not
   provide those commands.

A sample update keeps its build private until one transaction checks the active build and
completes and activates the sample. If the active build changed, that transaction discards
only the sample's unfinished build. Activation and rollback keep the former active build;
cleanup deletes only inactive builds still marked `building` or `superseded`.

The [generic record contract](https://github.com/hniedner/terminology-semantic-index/issues/8)
will move retained NCIt policy out of the engine after the MCP cutover (PR 4).
