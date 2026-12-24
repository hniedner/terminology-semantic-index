# Changelog

Notable changes are recorded here in the [Keep a Changelog](https://keepachangelog.com/) format.

Each release section uses `## [X.Y.Z] - YYYY-MM-DD`, with a short summary followed by
`**Upgrade impact:**` and `**Security:**` lines before the grouped changes.

## [Unreleased]

## [1.0.0] - 2026-12-26

The first release: a search index for versioned records of any terminology, ontology or registry, with any embedding model. It
finds records by words, by meaning or by both, and every answer names the release that it comes from.

**Upgrade impact:** none from the candidate 1.0.0rc1: the code is the same, and so are the stored formats. An application that used the package from its repository builds its index again from the source: SQLite files of schema 6 and lower,
and those with a number above 1000, are refused. Most calls have other names, and the default weights are 0.3 for words and 0.7 for the vector, where they were 0.55 and 0.45. The comments on
[issue 53](https://github.com/hniedner/terminology-semantic-index/issues/53) list every change for such an application.

**Security:** none; this release fixes no known vulnerability. The [design](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/design.md) names the rights that each store needs, and what belongs on the search path of PostgreSQL.

### Added

- **Three stores:** one SQLite file, a schema in PostgreSQL 15 or later with pgvector 0.8 or later, or indexes in OpenSearch 2.19.0 or later. One conformance suite holds all of them.
- **Your model:** a provider of yours turns texts into vectors. A build stores the identity of the model, and a search with another one is refused.
- **Safe releases:** a build is complete or not visible. A production build is served only after an evaluation, and `rollback` goes back to the build before.
- **Search** by words, by meaning or both, with filters, pages and pins to a build or release. All vectors are compared, and the same query on the same build gives the same page.
- **Evaluation and comparison:** floors that a build has to reach, and `compare` for other weights with questions of your own.
- **Source files and the command `tsi`,** which read, build, evaluate, activate, compare and export without a program of your own.
- **Export** of the vectors for NumPy.
- **Commitments:** [what stays the same in 1.x](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/adopting.md#what-stays-the-same-after-100), the limits, and the size and speed of each store at the size of the NCI Thesaurus.

## [1.0.0rc1] - 2026-12-24

A candidate for 1.0.0, for tests before the first release: a search index for versioned records of any terminology, ontology or registry, with any embedding model. Pin 1.0.0 in an application,
not this version. The documentation site comes with 1.0.0; until then the [overview](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc1/docs/index.md) is in the repository.

**Upgrade impact:** none from PyPI, where no version was before. The interface and the stored formats are those planned for 1.0.0. If the tests find a fault in them, they can still change, and an index
is then built again.

**Security:** none; this version fixes no known vulnerability.
