# Contract of reading the vectors of a build (issue #86), for the tests

1. **Store protocol**, new method in `terminology_semantic_index.store.Store`:
   `embedded(build_id) -> Generator[tuple[RecordId, int, str, bytes]]`: every field that has a vector, in the order of `RecordId` (by code point) and then in the written
   order of the fields of a record: record, position of the kind, text, vector as little-endian float32. Fields without a vector are left out. For similarity `dot` the bytes are
   exactly what was written; for `cosine` the store may have changed the length of a vector, not its direction; a vector of zeros comes back as zeros.
   It behaves as every read: `BuildGoneError` for a build that is not there, complete or an error if the build is removed meanwhile, unfinished build as in `scan`,
   several hundred fields in one record and more records than one page (`CUT`) are not cut. It belongs in `READS` of `tests/store_contract.py` and needs checks there, a method in `tests/memory_store.py`, and a
   broken store in `tests/broken_stores.py` for each new check.
2. **`SemanticIndex.read_vectors(build_id)`**: a generator of `exporting.EmbeddedText(key, source, kind, text, vector)`; `kind` is the name of the kind, `vector` a NumPy array of float32. For a
   `cosine` build each vector has length 1 (float32 precision) or is all zeros, in every store; for `dot` it is unchanged. Works without an embedding provider. Without NumPy: `IndexCapabilityError`. Unknown or incomplete build: as
   `search_build`. Raises `IndexStorageError` if rows are lost (before the first item if the counts differ, at the latest at the end), and `IndexStateError` if the build was removed meanwhile.
3. **`SemanticIndex.export_vectors(build_id, folder: Path) -> Manifest`**: makes the new folder with `vectors.npy` (float32, one row for each line), `texts.jsonl` (one JSON object `key`, `source`, `kind`, `text` in UTF-8 for each) and
   `manifest.json` (`{"format": 1, "normalised": bool, "manifest": manifest.to_dict()}`; `normalised` is true for cosine). `FileExistsError` if the folder is there, which stays unchanged. If it fails in the middle, neither
   the folder nor anything else is left beside it. Texts with line breaks, quotes and any script come back from `json.loads` of the line unchanged.
4. **Command:** `tsi export FILE BUILD --to FOLDER` prints `{"folder", "manifest"}`, exit code 0; does not import the module of the provider; a folder that exists or cannot be made: exit code 2 with the reason.

# Amendment, 23 December 2026, 13:00 PST. It wins over the text above.
`manifest.json` holds: `format` (1), `rows` (number of vectors), `dimensions`, `similarity`, `normalised`, `numbers` (`"32-bit little-endian"`), `profile` (the digest of the profile),
`sha256` = `{"vectors.npy": hex, "texts.jsonl": hex}` of the files, and `manifest`. Row i of `vectors.npy` belongs to line i of `texts.jsonl`; the order is that of `read_vectors`.
`vectors.npy` can be read by `numpy.load(path, allow_pickle=False)` and with `mmap_mode='r'`. One test reads an export back with NumPy and the standard library only, checks both digests, and finds every row.
A text that a record repeats under several kinds has one row (the profile keeps one embedded copy).
