# Offline evaluation evidence

| File | Source and use |
| --- | --- |
| `test-only-v1.json` | Byte copy of `tests/fixtures/evaluation/test-only-v1.json` at commit `954ffd687bb768a74010e9a64a9a916bcce1c10c` of the project in which the first engine was written. Its floors exercise the gate, not real-model quality. |
| `recorded-sample.json.gz` | Offline replay at the same commit against the recorded EVS concept inputs named in `provenance.corpus_paths`. That project's `stored_concept()` normalized them, and its deterministic hashing provider supplied the vectors. The archive stores those vectors by text; the test's caller-supplied provider serves them without running a model. |

The recorded sample retains the full evaluation report except the generated `build_id`
and `evaluated_at` fields. A test evaluates the same records with the judgments of `test-only-v1.json` and compares all metrics, floors and ranks
exactly. The fixture's retrieval timestamp is fixed for reproducibility;
it is not a recorded upstream retrieval time. No real-model weights or vectors are included. The measured NCIt sets are in `examples/ncit/`.
