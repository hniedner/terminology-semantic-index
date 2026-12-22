# Adopt this package

This page lists what an application must supply, and what `nci-sip-mcp`, where this code comes from,
must change to use it.

## What the application supplies

1. **Records:** `SourceRecord` values and their `SourceRelease`, under the
   [record contract](index.md#record-contract), and a [source profile](index.md#source-profile). For NCIt,
   use `ncit.Concept` and `ncit.PROFILE`.
2. **An embedding provider** that reports its identity as the
   [contract](index.md#embedding-provider) says. Set the model, its source and its parameters there:
    - Set pooling, normalisation, maximum length and any prefix explicitly. A library default can
      change with an upgrade, and the vectors then change under the same revision.
    - Report the public name of the model, not a path.
    - Build the revision from the version of the weights and these settings.
    - A model loaded from a copy may report the revision of the original only after every file that the
      library loads was compared with a known hash: weights, configuration, vocabulary and tokenizer.
3. **A calibration** for this terminology, model and release, unless a packaged one fits. Let the
   operator supply it, or a production build with another model can never be activated.
4. **Error handling:** `IndexStorageError` means that the store cannot be used, and its `index_file`
   names the file. Its message can hold a path; `public_message` does not.
5. **Limits of its own** on query length and time. See [the measured worst case](index.md).
6. **A test that guards the vectors:** embed a fixed text and compare it with a recorded vector within
   a tolerance, so that a dependency upgrade that changes vectors fails a test.
7. **Operation:** publish and replace stores as in [Run a store safely](operations.md), with the
   SHA-256 checked before each start.

## Current limits

These describe this release. They are not promises for later ones, and before 1.0 a minor release can
change the public API and the stored format.

- **Store:** SQLite is the only store. There is no interface for another one yet.
- **Fields:** the kinds are `name`, `synonym` and `definition`, in this order of priority, with at most
  one name.
- **Filter:** equality with one status text per record.
- **Releases:** one release of one source per build.
- **Ranking:** exact search over all vectors, with fixed hybrid weights.
- **Embedding:** one method for records and queries, so a model that needs another prefix for queries is
  not supported.
- **Calibration:** a set belongs to one release. A new release needs a new set.

## Move `nci-sip-mcp` from its Git pin

The pinned commit is `6c7c5d9`. The [changelog](https://github.com/hniedner/terminology-semantic-index/blob/main/CHANGELOG.md)
lists every change to the interface. These need more than a new name:

- **Error details:** `IndexCursorError.details` has the keys `requested` and `served`. The server
  forwards `details` unchanged, so it must map them to `cursorRelease` and `currentRelease`.
- **Next steps:** the messages no longer name commands such as `index-rebuild`. Add the command where
  the server reports `IndexCapabilityError`.
- **Model from a directory:** the provider reports the path as `model` and a hash of the files as
  `revision`. The packaged NCIt calibrations accept neither. They belong to commit
  `090663c3ae57bf35ffe4d0d468a2a88d03051a4d` of `cambridgeltl/SapBERT-from-PubMedBERT-fulltext`, used with
  the [parameters listed here](index.md#evaluation-and-calibration). The Hub lists SHA-256
  `a4696930afef9aab296196d3d2142216c44cba24f21b4f285ceca7af21025614` for its `model.safetensors`.
- **Rebuild needed:** a store that was built while `model` was a path stops matching once the provider
  reports the name. The same holds for a store of another model whose revision was the bare commit, if
  the revision then also covers the settings. The measured SapBERT settings can keep the bare commit.
- **Tests:** some approve production builds with a set marked `test_only`, which is now refused.
