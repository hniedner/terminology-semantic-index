# Terminology semantic index

The engine builds and searches SQLite snapshots from versioned terminology records. A build
names its source, release, and embedding model revision. NCIt (NCI Thesaurus) is one source;
the package does not import the MCP server.

Page reconciliation takes identified pages before a writer receives records. The engine can
build, reopen, search, activate, and roll back a snapshot. BM25 needs no optional dependency;
vector and hybrid search use the `index` extra, which loads NumPy only when needed.

The caller supplies an `EmbeddingProvider` for snapshot build and search. It identifies the
embedding model and revision and returns one vector per text in input order. The package does
not load models. It includes a deterministic hashing provider for offline tests and development.

Evaluation, calibration, and the standalone EVS reader are separate work. Follow the
[extraction plan](https://github.com/CBIIT/nci-sip-mcp/issues/1386) for the release sequence.
