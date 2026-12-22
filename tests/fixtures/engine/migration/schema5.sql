-- 50b1bdca:tests/fakes.py (schema_five) and tests/test_index_float32.py.
-- Non-consecutive rowids and a synonym before the name distinguish preserved
-- FTS links and row order from rebuilding or sorting the fields by kind.
PRAGMA journal_mode = WAL;
PRAGMA user_version = 5;
CREATE TABLE manifests (
    build_id TEXT PRIMARY KEY, payload TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 0,
    state TEXT NOT NULL DEFAULT 'complete'
);
CREATE UNIQUE INDEX manifests_single_active ON manifests(active) WHERE active = 1;
CREATE TABLE concepts (
    build_id TEXT, code TEXT, payload TEXT, name_key TEXT, PRIMARY KEY (build_id, code)
);
CREATE INDEX concepts_name ON concepts(build_id, name_key);
CREATE TABLE fields (id INTEGER PRIMARY KEY, build_id TEXT, code TEXT, kind TEXT, text TEXT, vector TEXT);
CREATE INDEX fields_concept ON fields(build_id, code);
CREATE TABLE vector_lsh (field_id INTEGER, table_id INTEGER, bucket INTEGER);
CREATE VIRTUAL TABLE fts_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa USING fts5(
    code UNINDEXED, kind UNINDEXED, text, tokenize = 'unicode61'
);
CREATE VIRTUAL TABLE fts_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb USING fts5(
    code UNINDEXED, kind UNINDEXED, text, tokenize = 'unicode61'
);

INSERT INTO manifests VALUES
    ('aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', '{"build_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "terminology":"ncit","release_version":"r2","release_date":null,
        "embedding_provider":"hashing","embedding_model":"hashing-2","embedding_dimensions":2,
        "concept_count":2,"built_at":"2026-01-02T00:00:00Z","index_path":"old.sqlite3"}', 1, 'complete'),
    ('bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb', '{"build_id":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        "terminology":"ncit","release_version":"r1","release_date":null,
        "embedding_provider":"hashing","embedding_model":"hashing-2","embedding_dimensions":2,
        "concept_count":1,"built_at":"2026-01-01T00:00:00Z","index_path":"old.sqlite3"}', 0, 'complete');
INSERT INTO concepts VALUES
    ('aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', 'C1', '{"code":"C1","preferred_name":"Alpha",
        "source_vocabulary":"NCIt","terminology":"ncit","release_version":"r2","release_date":null,
        "retrieved_at":"2026-01-02T00:00:00Z","source":"active_cache",
        "raw":{"conceptStatus":"retired-test"}}', 'alpha'),
    ('aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', 'C2', '{"code":"C2","preferred_name":"Beta",
        "source_vocabulary":"NCIt","terminology":"ncit","release_version":"r2","release_date":null,
        "retrieved_at":"2026-01-02T00:00:00Z","source":"active_cache",
        "evidence":{"synonyms":[{"name":"Kinase"}],"definitions":[{"definition":"Catalysis"}]}}', 'beta'),
    ('bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb', 'C3', '{"code":"C3","preferred_name":"Older",
        "source_vocabulary":"NCIt","terminology":"ncit","release_version":"r1","release_date":null,
        "retrieved_at":"2026-01-01T00:00:00Z","source":"active_cache"}', 'older');
INSERT INTO fields VALUES
    (2, 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', 'C1', 'name', 'Alpha', '[0,-1]'),
    (3, 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', 'C2', 'synonym', 'Kinase', '[-0.0,0.1]'),
    (7, 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', 'C2', 'name', 'Beta', '[0,-1]'),
    (12, 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', 'C2', 'definition', 'Catalysis', '[0.25,-1]'),
    (15, 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb', 'C3', 'name', 'Older', '[-1,0]');
INSERT INTO fts_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa(rowid, code, kind, text)
    SELECT id, code, kind, text FROM fields WHERE build_id = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';
INSERT INTO fts_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb(rowid, code, kind, text)
    SELECT id, code, kind, text FROM fields WHERE build_id = 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb';
INSERT INTO vector_lsh VALUES (3, 0, 0);
