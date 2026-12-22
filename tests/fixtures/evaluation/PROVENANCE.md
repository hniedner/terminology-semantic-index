# Offline evaluation evidence

| File | Source and use |
| --- | --- |
| `test-only-v1.json` | Byte copy of `tests/fixtures/evaluation/test-only-v1.json` at MCP `954ffd687bb768a74010e9a64a9a916bcce1c10c`. Its floors exercise the gate, not real-model quality. |
| `recorded-sample.json.gz` | Offline replay at the same commit against the recorded EVS concept inputs named in `provenance.corpus_paths`. The donor's `stored_concept()` normalized them, and its deterministic hashing provider supplied the vectors. The archive stores those vectors by text; the test's caller-supplied provider serves them without running a model. |
| `ncit-26.11e-sapbert-v1-report.json` | Byte copy of `docs/evaluation/ncit-26.11e-sapbert-v1.json` at the pinned source. It is measured full-corpus evidence for the shipped floors, not output of the deterministic sample. |

The recorded sample retains the donor's full evaluation report except the generated `build_id`
and `evaluated_at` fields. The test binds those fields to the package run and compares the
remaining report exactly. The fixture's retrieval timestamp is fixed for reproducibility;
it is not a recorded upstream retrieval time. No real-model weights or vectors are included.
