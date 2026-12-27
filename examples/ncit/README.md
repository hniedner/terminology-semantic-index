# NCI Thesaurus

An example of a [source file](https://hniedner.github.io/terminology-semantic-index/#source-files). Nothing here is part of the package.

| File | What it is |
| --- | --- |
| `ncit.toml` | Where the parts of a concept are, and the pages of the EVS REST API |
| `build.py` | Builds an index of the newest monthly release with your model |
| `ncit-26.09d.json`, `ncit-26.11e.json` | Evaluation sets for these two releases, measured with SapBERT |
| `ncit-26.11e-report.json` | The original measurement behind the floors of the second set, with the weights 0.55 and 0.45 |

`build.py` prints the id of the build. Then evaluate and activate it:

```python
report = index.evaluate(build_id, load_set(Path('ncit-26.11e.json')))
if report['passed']:
    index.activate(build_id)
```

A set is valid for its release, model, profile and ranking only, and these two are for the SQLite store. For another release,
model or store, measure floors of your own, as the
[overview](https://hniedner.github.io/terminology-semantic-index/#evaluation) says.

## The measured sets

The questions and floors are those of
[nci-sip-mcp 954ffd68](https://github.com/CBIIT/nci-sip-mcp/tree/954ffd687bb768a74010e9a64a9a916bcce1c10c/src/nci_sip_mcp/data),
in the format of this package. The floors are engineering floors against regressions, not clinical or acceptance validation.
The [26.11e report](https://github.com/CBIIT/nci-sip-mcp/blob/954ffd687bb768a74010e9a64a9a916bcce1c10c/docs/evaluation/ncit-26.11e-sapbert-v1.json)
and the [26.09d notes](https://github.com/CBIIT/nci-sip-mcp/blob/954ffd687bb768a74010e9a64a9a916bcce1c10c/docs/evaluation/ncit-v1-notes.md)
record the measurement, which was made with the original code and the weights 0.55 and 0.45.

It was repeated with this package on 23 December 2026, on both releases and with both pairs of weights. With 0.55 and 0.45 it gives the
same figures. With the [default weights](https://hniedner.github.io/terminology-semantic-index/#default-weights) 0.3 and 0.7, which these sets name, both releases give:

| Search | First hit is right | `hit_at_5` | `mrr_at_10` | Floors |
| --- | --- | --- | --- | --- |
| Hybrid, 0.55 and 0.45 | 11 of 12 | 1.0 | 0.958 | |
| **Hybrid, 0.3 and 0.7** | 10 of 12 | 1.0 | 0.917 | 0.917 and 0.908 |
| Vector alone | 10 of 12 | 0.917 | 0.885 | 0.833 and 0.835 |

These figures were measured before the rule for words became `words-2`, which ignores five signs that do not show, such as the soft
hyphen. No text of 26.09d or 26.11e holds one, so they stay as they are.

The difference is one question: "kinase inhibition" finds its concept second and not first, because the vector alone puts it eighth. The
floors were not changed. So little is left above the second one that a further question that falls from the first place to the second fails the evaluation.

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

The original evidence records the library, sentence-transformers 6.3.0 for 26.11e and 6.1.0 for 26.09d, but
not the last three values. They were established afterwards, by reading the sources and by loading
the model at that commit with both library versions. The repeated measurement used them with version 6.3.0. A
provider that uses other values, for example the `[CLS]` pooling in the model card's example, must
report another revision and needs its own floors.
