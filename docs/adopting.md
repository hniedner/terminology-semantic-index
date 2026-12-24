# Adopt this package

This page lists what an application must supply, and what `nci-sip-mcp`, where this code comes from,
must change to use it.

## What the application supplies

1. **Records:** `SourceRecord` values, the `SourceRelease` that they come from, and a
   [profile](index.md#profile-and-records) that says how their texts are used. A [source file](index.md#source-files)
   can supply all three.
2. **An embedding provider** that reports its identity as the
   [contract](index.md#embedding-provider) says. Set the model, its source and its parameters there:
    - Set pooling, normalisation, maximum length and any prefix for records or queries explicitly. A
      library default can change with an upgrade, and the vectors then change under the same revision.
    - Report the public name of the model, not a path.
    - Build the revision from the version of the weights and these settings.
    - A model loaded from a copy may report the revision of the original only after every file that the
      library loads was compared with a known hash: weights, configuration, vocabulary and tokenizer.
3. **An evaluation set** for this terminology, model and ranking. The package has none. If operators
   can choose the model, they must also be able to supply its set: without one, a production
   build cannot be activated.
4. **Error handling:** `IndexStorageError` means that the store cannot be used. If another connection locks it at
   the moment, it is a `StoreLockedError`, and the same call can succeed later. Its `location` names the file or schema. Its message can hold a path;
   `public_message` does not.
5. **A limit of its own on the length of queries.** The [overview](index.md#search) gives measured
   times. A search that runs cannot be cancelled, so a timeout does not stop its work.
6. **A test that guards the vectors:** embed a fixed text and compare it with a recorded vector within
   a tolerance, so that a dependency upgrade that changes vectors fails a test. If the provider overrides
   `embed_query`, do the same for a query.
7. **Operation:** the command [`tsi`](command.md) builds, evaluates and activates. Publish and replace stores as in [Run a store safely](operations.md), with the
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

## Move `nci-sip-mcp` from its Git pin

The pinned commit is `6c7c5d9`. Almost every call changes, so the module of the application that uses this package is written
anew; the rest of the application should not notice.

| At the pin | Now |
| --- | --- |
| `LocalIndex(data_dir, on_event=...)` | `SemanticIndex(store, provider, on_event=...)` with `SqliteStore(path)` or `PostgresStore(connect, schema)` |
| `records.Concept` | The application's own type. It makes a `SourceRecord` of a concept, and a concept of the payload of a `Record` |
| Fixed kinds `name`, `synonym`, `definition` | The same three as `TextKind` values in a `Profile`; `name` is `single` and `exact` |
| Status of a concept, `PageQuery.retired_status` | The attribute `status`, and a `Filter` over it |
| `build(concepts, date, provider, ...)` | `build(records, [release], profile, kind=...)` |
| `upsert_concepts` | `upsert_records(records, [release], profile)` |
| `get_concept_snapshot` | `get_record_snapshot`, which gives a manifest and a record. Without an active build it raises `NoActiveIndexError`; a missing record is still None |
| `search_page(PageQuery(...), provider)`, a tuple | `search_page(query, limit=..., mode=..., offset=..., condition=..., pin=...)`, a `Page` |
| Mode and score `bm25`, `score_components` | `lexical`; a hit has `lexical` and `vector` |
| `SearchHit.concept` | `Hit.record.payload` |
| `terminology`, `release_version`, `concept_count` of a manifest | `releases`, `counts` |
| `evaluation_sets.production_set` | The application or its operator supplies the evaluation set |
| `IndexCursorError.details`: `cursorRelease`, `currentRelease` | `requested`, `served`, each from source to version |
| Event `index_embedding_progress`: `concepts` | `records` |

**What needs more than a new name**

- **A new build:** stores of schema 6 and lower are refused, not converted. Build again from the source.
- **Scores with a filter** change: the word scores are now scaled over the records that pass the filter. Scores without
  a filter are the same except for the rounding of 32-bit numbers. Records with equal vectors are now equally good, where the original code could round them
  apart, so they can change places.
- **Words:** the package splits texts itself. Results change only for the rare texts that the
  [design page](design.md#rules-for-every-store) names in rule 10.
- **Errors:** each has a `code` and `details` that can go into a response. The server must map the new keys to those that it
  has today. A query of more than 10,000 characters is refused.
- **Next steps:** messages name no commands of the server.
- **A model from a directory:** the provider of the server reports the path as `model` and a hash of the files as `revision`.
  It should report the public name, and the original revision only after the check in step 2 above.
- **Evaluation:** a set names the model, the profile and the ranking that it was measured with, in a
  [new format](index.md#evaluation). The two NCIt sets of the server are in it in [`examples/ncit`](https://github.com/hniedner/terminology-semantic-index/tree/main/examples/ncit), for the source file there, with
  the [default weights](index.md#default-weights) 0.3 and 0.7. The server uses 0.55 and 0.45 today: to keep its scores, name them in `Ranking` and in your copy of the set.
  The floors hold for both.
- **Samples:** `activate` refuses a sample while a production build is active, and a rollback never goes from a production build
  to a sample. Keep samples in a collection of their own.
