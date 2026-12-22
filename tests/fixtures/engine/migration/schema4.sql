-- Concatenated tables from af40d4e4:src/nci_si_mcp/index.py. The release without
-- a recorded width exercises the fallback in 50b1bdca:tests/test_index.py.
PRAGMA user_version = 4;
CREATE TABLE manifests (
    release_version TEXT PRIMARY KEY, payload TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 0
);
CREATE UNIQUE INDEX manifests_single_active ON manifests(active) WHERE active = 1;
CREATE TABLE concepts (
    release_version TEXT NOT NULL, code TEXT NOT NULL, payload TEXT NOT NULL,
    search_text TEXT NOT NULL, vector TEXT NOT NULL, PRIMARY KEY (release_version, code)
);
CREATE VIRTUAL TABLE concepts_fts USING fts5(
    release_version UNINDEXED, code UNINDEXED, search_text, tokenize = 'unicode61'
);
CREATE TABLE vector_lsh (
    release_version TEXT NOT NULL, code TEXT NOT NULL, band INTEGER NOT NULL,
    bucket INTEGER NOT NULL, PRIMARY KEY (release_version, code, band)
);
CREATE INDEX vector_lsh_lookup ON vector_lsh(release_version, band, bucket);

INSERT INTO manifests VALUES
    ('r1', '{"terminology":"ncit","release_version":"r1","release_date":null,
        "embedding_provider":"hashing","embedding_model":"hashing-2","embedding_dimensions":768,
        "concept_count":1,"built_at":"2026-01-02T00:00:00Z","index_path":"legacy.sqlite3"}', 0),
    ('r2', '{"terminology":"ncit","release_version":"r2","release_date":"2026-01-01",
        "embedding_provider":"hashing","embedding_model":"hashing-2",
        "concept_count":1,"built_at":"2026-01-02T00:00:00Z","index_path":"legacy.sqlite3"}', 1);
INSERT INTO concepts VALUES
    ('r1', 'C1', '{"code":"C1","preferred_name":"Former record","source_vocabulary":"NCIt",
        "terminology":"ncit","release_version":"r1","release_date":null,
        "retrieved_at":"2026-01-02T00:00:00Z","source":"active_cache"}', 'Former record', '[1,0]'),
    ('r2', 'C1', '{"code":"C1","preferred_name":"  CAFE\u0301\t cell  ","source_vocabulary":"NCIt",
        "terminology":"ncit","release_version":"r2","release_date":"2026-01-01",
        "retrieved_at":"2026-01-02T00:00:00Z","source":"active_cache",
        "raw":{"terminology":"ncit","version":"r2","conceptStatus":"Retired_Concept"}}',
        'CAFE cell', '[0,1]');
INSERT INTO concepts_fts SELECT release_version, code, search_text FROM concepts;
INSERT INTO vector_lsh VALUES ('r2', 'C1', 0, 0);
