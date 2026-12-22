# Terminology semantic index

The engine builds and searches SQLite snapshots from versioned terminology records. A build
names its source, release, and embedding model revision. NCIt (NCI Thesaurus) is one source;
the package does not import the MCP server.

Page reconciliation takes identified pages before a writer receives records. The engine can
build, reopen, search, activate, and roll back a snapshot. BM25 needs no optional dependency;
vector and hybrid search use the `index` extra, and the optional model provider uses
`embeddings`. Neither extra is imported when the engine is imported.

Evaluation, calibration, and the standalone EVS reader are separate work. Follow the
[extraction plan](https://github.com/CBIIT/nci-sip-mcp/issues/1386) for the release sequence.
