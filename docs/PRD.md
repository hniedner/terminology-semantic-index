# Product requirements

## Package and development

#### PRD-P1

The installed `terminology-semantic-index` package must expose `terminology_semantic_index.__version__`
with the same value as its distribution metadata and declare no base runtime dependencies.
NumPy is optional and importing the engine must not load it. The caller supplies the
embedding provider; the package does not install or load a model.

- **Reason:** Callers can identify an installed release without installing development tools.
- **Priority:** must

#### PRD-P2

Contributors and CI must be able to run the development checks and build the documentation using
the committed dependency lock. The documentation build must fail on warnings.

- **Reason:** Contributors and CI use the same tool versions and detect documentation build errors before publication.
- **Priority:** must

#### PRD-P3

Identified input pages must reconcile to one pinned source and version before records are exposed.
Reject duplicate or missing keys, stalled continuation, changed totals and incomplete pages.

- **Reason:** A partial or mixed release must not reach a snapshot writer.
- **Priority:** must

#### PRD-P4

A build must retain its texts, vectors, the source and release of every record, and the identity of the
model that embedded it. Reopening must preserve exact ordered scores and pages. A search without a filter in
SQLite must, with the same weights, give the scores of the original implementation for ordinary text, except for rounding: a cosine similarity
may differ from the original by at most 0.000001 before the scores of a search are scaled to 0 to 1. The recorded sample
must keep its scores to the last bit.
Activation and rollback must check the build and its evaluation.

- **Reason:** Results must be repeatable, and an application must be able to move to this package without other results.
- **Priority:** must

#### PRD-P5

Offline evaluation must score caller-supplied embeddings, keep every judgment in the metric
denominator, and persist only a complete report for the chosen build and matching calibration.
A new evaluation with a test-only calibration must not approve a production build.
Preserve the versioned engineering judgments and measured floors without downloading a model.

- **Reason:** A production snapshot needs reproducible evidence for its own release and embedding space.
- **Priority:** must

#### PRD-P6

The package must hold no policy of a particular source, model, server or command. The shape of records, the choice
of texts and attributes, file names and evaluation sets belong to the caller or to a configuration outside of the package.

- **Reason:** One engine serves any terminology, and a source's rules can change without it.
- **Priority:** must

## Release

#### PRD-R1

A release tag must match the package version and point to a commit on `main`. Publication must
use the wheel and source distribution that passed CI for that tag, and Pages must use the
documentation built for the same tag.

- **Reason:** Published files and documentation correspond to the source version that passed verification.
- **Priority:** must
