# Changelog

Notable changes are recorded here in the [Keep a Changelog](https://keepachangelog.com/) format.

Each release section uses `## [X.Y.Z] - YYYY-MM-DD`, with a short summary followed by
`**Upgrade impact:**` and `**Security:**` lines before the grouped changes.

## [Unreleased]

## [1.0.0rc1] - 2026-12-24

A candidate for 1.0.0, for tests before the first release: a search index for versioned records of any terminology, ontology or registry, with any embedding model. Pin 1.0.0 in an application,
not this version. The documentation site comes with 1.0.0; until then the [overview](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc1/docs/index.md) is in the repository.

**Upgrade impact:** none from PyPI, where no version was before. The interface and the stored formats are those planned for 1.0.0. If the tests find a fault in them, they can still change, and an index
is then built again.

**Security:** none; this version fixes no known vulnerability.
