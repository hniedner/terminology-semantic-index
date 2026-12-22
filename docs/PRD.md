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

SQLite snapshots must retain schema-6 field ordinals, packed vectors, source and release identity,
and the embedding identity used to build them. Reopening must preserve exact ordered scores and pages.
Candidate activation and rollback must retain their current build and evaluation checks.

- **Reason:** The standalone engine must be interchangeable with the pinned source implementation.
- **Priority:** must

#### PRD-P5

Offline evaluation must score caller-supplied embeddings, keep every judgment in the metric
denominator, and persist only a complete report for the chosen build and matching calibration.
A new evaluation with a test-only calibration must not approve a production build.
Preserve the versioned engineering judgments and measured floors without downloading a model.

- **Reason:** A production snapshot needs reproducible evidence for its own release and embedding space.
- **Priority:** must

#### PRD-P6

The engine must hold no policy of a particular source, server or command. Record shape, field
selection, status, extra identity keys, file name and calibrations of a source belong to its
adapter or to the caller, and the engine must not import an adapter.

- **Reason:** One engine serves any terminology, and a source's rules can change without it.
- **Priority:** must

## Release

#### PRD-R1

A release tag must match the package version and point to a commit on `main`. Publication must
use the wheel and source distribution that passed CI for that tag, and Pages must use the
documentation built for the same tag.

- **Reason:** Published files and documentation correspond to the source version that passed verification.
- **Priority:** must
