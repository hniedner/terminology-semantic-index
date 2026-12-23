# terminology-semantic-index

[![CI](https://github.com/hniedner/terminology-semantic-index/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hniedner/terminology-semantic-index/actions/workflows/ci.yml?query=branch%3Amain)
[![CodeQL](https://github.com/hniedner/terminology-semantic-index/actions/workflows/codeql.yml/badge.svg?branch=main)](https://github.com/hniedner/terminology-semantic-index/actions/workflows/codeql.yml?query=branch%3Amain)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/hniedner/terminology-semantic-index/badge)](https://scorecard.dev/viewer/?uri=github.com/hniedner/terminology-semantic-index)
[![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https://raw.githubusercontent.com/hniedner/terminology-semantic-index/main/pyproject.toml)](pyproject.toml)
[![Licence: Apache-2.0](https://img.shields.io/github/license/hniedner/terminology-semantic-index)](LICENSE)

A general-purpose semantic index for versioned terminology records. The package includes page
reconciliation, a SQLite engine and offline evaluation, none of which knows a particular source.
What is specific to the NCI Thesaurus (NCIt) is in the `ncit` module: the source profile, the
record shape and the measured calibrations. A reader for a source is separate work. See the
[extraction plan](https://github.com/CBIIT/nci-sip-mcp/issues/1386).

## Index flow

A caller passes records of one release under the [record contract](docs/index.md#record-contract)
and opens its store with a [source profile](docs/index.md#source-profile). Existing NCIt stores
[stay usable](docs/index.md#schema-6-compatibility).

```mermaid
flowchart TD
  S["Source plug-in · pinned release and record pages"] --> R["Reconcile pages · identity, counts and unique keys"]
  R --> C["Caller supplies SourceRecord values for one release"]
  C --> B["Build snapshot · pinned model revision"]
  B --> E{"Does external evaluation pass?"}
  E -->|Yes| A["Activate snapshot"]
  A --> Q["Exact search · BM25 and vector scoring"]
  Q --> P["Results · pinned release and deterministic paging"]
  R -->|Invalid or incomplete pages| F["Report an explicit failure"]
  B -->|Build fails| F
  E -->|No| F
  Q -->|Release or cursor mismatch| F
```

## Status

| Area | State | Detail |
| --- | --- | --- |
| Package scaffold | In place | [Python metadata and uv tooling](pyproject.toml), [locked dependencies](uv.lock), and [Apache-2.0](LICENSE). |
| Quality gates | In place | [CI](.github/workflows/ci.yml) checks lint, tests and the built wheel. [Audit](.github/workflows/audit.yml), [dependency review](.github/workflows/dependency-review.yml) and [CodeQL](.github/workflows/codeql.yml) check dependencies and code. Scorecard is advisory. |
| Release and docs path | In place | [Read-only tag report](.github/workflows/tag.yml) and [owner-tagged release](.github/workflows/release.yml) workflows. No PyPI release or Pages deployment yet. |
| Snapshot build and exact search | In place | The [SQLite engine](docs/index.md) preserves schema-6 scores and paging. Callers supply the embedder. The `index` extra enables vector and hybrid scoring. |
| Evaluation and calibration | In place | [Offline evaluation](docs/index.md#evaluation-and-calibration) with caller-supplied embeddings and versioned NCIt engineering calibrations. Production activation requires a passing report. |
| Standalone NCIt source reader | Planned | [Read and verify EVS pages for one release](https://github.com/CBIIT/nci-sip-mcp/issues/1386#issuecomment-7929025323). |

## Develop

Use Python 3.12 or newer and uv. Install the locked environment and commit hooks:

```bash
uv sync --locked
uv run --frozen pre-commit install
uv run --frozen ruff check .
uv run --frozen basedpyright
uv run --frozen pytest
uv run --frozen --only-group docs python scripts/docs_site.py site-preview
```

The tests of the PostgreSQL store need a server and are skipped without one; see
[Contributing](CONTRIBUTING.md#tests-of-the-postgresql-store).

CI measures branch coverage and requires 95% coverage of changed lines. Codecov reports
coverage but does not gate merges. CI also checks the built wheel and sdist and imports the
wheel in a separate environment.

## Release and security

- **Release:** The owner tags the SHA reported by [Tag](.github/workflows/tag.yml). The [release workflow](.github/workflows/release.yml) publishes after PyPI approval and deploys Pages for final releases. See [release steps](CONTRIBUTING.md#maintainer-settings).
- **Operation:** [Run a store safely](docs/operations.md) describes how to copy, serve and replace a store.
- **Adoption:** [Adopt this package](docs/adopting.md) lists what an application supplies and the current limits.
- **Plan:** The [design for 1.0.0](docs/design.md) describes what the first production release will add.
- **Security:** Report vulnerabilities privately through the [security policy](SECURITY.md), not in a public issue or PR.
