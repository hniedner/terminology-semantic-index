# Offline evaluation evidence

| File | Source and use |
| --- | --- |
| `test-only-v1.json` | Byte copy of `tests/fixtures/evaluation/test-only-v1.json` at MCP `954ffd687bb768a74010e9a64a9a916bcce1c10c`. Its floors exercise the gate, not real-model quality. |
| `recorded-sample.json.gz` | Offline replay at the same commit against the recorded EVS concept inputs named in `provenance.corpus_paths`. The donor's `stored_concept()` normalized them, and its deterministic hashing provider supplied the vectors. The archive stores those vectors by text; the test's caller-supplied provider serves them without running a model. |
| `ncit-26.11e-sapbert-v1-report.json` | Byte copy of `docs/evaluation/ncit-26.11e-sapbert-v1.json` at the pinned source. It is measured full-corpus evidence for the floors of the measured set, not output of the deterministic sample. |

The recorded sample retains the donor's full evaluation report except the generated `build_id`
and `evaluated_at` fields. The tests compare the ranked records of every question; the new evaluation (#50) has to give
the remaining report exactly, with the judgments of `test-only-v1.json`. The fixture's retrieval timestamp is fixed for reproducibility;
it is not a recorded upstream retrieval time. No real-model weights or vectors are included.

## The measured NCIt sets

`ncit-26.09d-sapbert-v1.json` and `ncit-26.11e-sapbert-v1.json` are byte copies from
[nci-sip-mcp 954ffd68](https://github.com/CBIIT/nci-sip-mcp/tree/954ffd687bb768a74010e9a64a9a916bcce1c10c/src/nci_sip_mcp/data).
Their floors are engineering floors against regressions, not clinical or acceptance validation. The
[26.11e report](https://github.com/CBIIT/nci-sip-mcp/blob/954ffd687bb768a74010e9a64a9a916bcce1c10c/docs/evaluation/ncit-26.11e-sapbert-v1.json)
and the [26.09d notes](https://github.com/CBIIT/nci-sip-mcp/blob/954ffd687bb768a74010e9a64a9a916bcce1c10c/docs/evaluation/ncit-v1-notes.md)
record the measurement. No calibration is part of the package.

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
