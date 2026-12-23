# Adopt this package

This page lists what an application must supply, and what `nci-sip-mcp`, where this code comes from,
must change to use it.

## What the application supplies

1. **Records:** `SourceRecord` values and their `SourceRelease`, under the
   [record contract](index.md#record-contract), and a [source profile](index.md#source-profile). For NCIt,
   use `ncit.Concept` and `ncit.PROFILE`.
2. **An embedding provider** that reports its identity as the
   [contract](index.md#embedding-provider) says. Set the model, its source and its parameters there:
    - Set pooling, normalisation, maximum length and any prefix for records or queries explicitly. A
      library default can change with an upgrade, and the vectors then change under the same revision.
    - Report the public name of the model, not a path.
    - Build the revision from the version of the weights and these settings.
    - A model loaded from a copy may report the revision of the original only after every file that the
      library loads was compared with a known hash: weights, configuration, vocabulary and tokenizer.
3. **A calibration** for this terminology, model and release, unless a packaged one fits. If operators
   can choose the model, they must also be able to supply its calibration: without one, a production
   build cannot be activated.
4. **Error handling:** `IndexStorageError` means that the store cannot be used, or that another
   connection locks it at the moment. Its `index_file` names the file. Its message can hold a path;
   `public_message` does not.
5. **A limit of its own on the length of queries.** The [overview](index.md) gives the measured worst
   case. A search that runs cannot be cancelled, so a timeout does not stop its work.
6. **A test that guards the vectors:** embed a fixed text and compare it with a recorded vector within
   a tolerance, so that a dependency upgrade that changes vectors fails a test. If the provider overrides
   `embed_query`, do the same for a query.
7. **Operation:** publish and replace stores as in [Run a store safely](operations.md), with the
   SHA-256 checked before each start.

## Keep the coupling loose

An application that may later use a remote service, or no index at all, should depend on this package in few
places:

- **Its own interface** with the read operations it needs, in its own types.
- **One module** that implements it with this package, and no other import of the package outside the module for
  operators. Results leave it as the application's own types. It also creates the embedding provider, so
  removing the index removes the model as well.
- **One table** that translates the errors of the package into those of the application.
- **An implementation that is switched off**, chosen by a setting, which answers "not available" instead of failing to
  start.

## Current limits

These describe this release. They are not promises for later ones, and before 1.0 a minor release can
change the public API and the stored format.

- **Store:** SQLite is the only store. There is no interface for another one yet.
- **Fields:** the kinds are `name`, `synonym` and `definition`, in this order of priority, with at most
  one name.
- **Filter:** equality with one status text per record.
- **Sources and releases:** one source per store, one release per build, and one active build per store.
  The store keeps the active build and the one before it. To serve two sources or two releases at the
  same time, use two directories.
- **Ranking:** exact search over all vectors, with fixed hybrid weights.
- **Calibration:** a set belongs to one release. A new release needs a new set.

## Move `nci-sip-mcp` from its Git pin

The pinned commit is `6c7c5d9`.

### Interface

The parts that `nci-sip-mcp` uses:

| At the pin | Now |
| --- | --- |
| `LocalIndex(data_dir, on_event=...)` | `LocalIndex(data_dir, profile=ncit.PROFILE, on_event=...)` |
| `records.Concept`, `evaluation_sets.production_set` | `ncit.Concept`, `ncit.production_set` |
| `build(concepts, date, provider, expected_release_version, *, build_kind)` | `build(records, release, provider, *, build_kind)`. Convert each concept with `Concept.to_record()`; `release` is a `SourceRelease`. |
| `upsert_concepts` | `upsert_records`, with records and a release as for `build` |
| `get_concept_snapshot` | `get_record_snapshot`. It still returns a pair, now of the manifest and a `StoredRecord`; each can be `None`. Convert the record with `Concept.from_record`. |
| `SearchHit.concept` | `SearchHit.record`; `Concept.from_record(hit.record)` gives the concept |
| `PageQuery.retired_status` | `PageQuery.status`, at the same position |
| `IndexCursorError.details`: `cursorRelease`, `currentRelease` | `requested`, `served` |
| Event `index_embedding_progress`: `concepts` | `records` |

### What needs more than a new name

- **Error details:** the server forwards `details` unchanged, so it must map the new keys to the ones in
  its responses.
- **A new event:** `index_evaluation_regressed` says that a build which was activated before failed
  a later evaluation. The server logs events that it does not know as information; this one is a warning.
- **Next steps:** messages no longer name commands such as `index-rebuild`. Where a build has
  `needs_rebuild`, the server should name its command. `IndexCapabilityError` has other causes too, such
  as missing NumPy or an old SQLite version.
- **More refusals:** damaged and incomplete stores, a query of more than 10,000 characters, and NUL
  characters in a key, source or version are refused. The manifest has a new field, `admission_report`.
- **Another model in production:** the server always evaluates with the packaged NCIt calibration, which
  belongs to SapBERT. To use another model, the operator must be able to supply an evaluation set.
- **A model from a directory:** the provider of the server reports the path as `model` and a hash of the
  files as `revision`. The packaged calibrations accept neither. It should report the public name, and
  the original revision only after the check in step 2 above. The calibrations were measured with commit
  `090663c3ae57bf35ffe4d0d468a2a88d03051a4d` of `cambridgeltl/SapBERT-from-PubMedBERT-fulltext` and the
  [parameters listed here](index.md#evaluation-and-calibration). The Hub lists SHA-256
  `a4696930afef9aab296196d3d2142216c44cba24f21b4f285ceca7af21025614` for its `model.safetensors`.
- **Stores that need a rebuild:** a store whose `model` was a path, once the provider reports the public
  name; and a store of another model whose `revision` was only the commit, once the provider adds the
  settings to the revision. For SapBERT with the measured settings, the commit alone can stay.
- **Tests:** some approve production builds with a set that is marked `test_only` and names no
  terminology or model revision. All three are refused now.
