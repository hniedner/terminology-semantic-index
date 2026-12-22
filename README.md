# terminology-semantic-index

[![CI](https://github.com/hniedner/terminology-semantic-index/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hniedner/terminology-semantic-index/actions/workflows/ci.yml?query=branch%3Amain)
[![CodeQL](https://github.com/hniedner/terminology-semantic-index/actions/workflows/github-code-scanning/codeql/badge.svg?branch=main)](https://github.com/hniedner/terminology-semantic-index/actions/workflows/github-code-scanning/codeql?query=branch%3Amain)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/hniedner/terminology-semantic-index/badge)](https://scorecard.dev/viewer/?uri=github.com/hniedner/terminology-semantic-index)
[![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https://raw.githubusercontent.com/hniedner/terminology-semantic-index/main/pyproject.toml)](pyproject.toml)
[![Licence: Apache-2.0](https://img.shields.io/github/license/hniedner/terminology-semantic-index)](LICENSE)

This project is building a general-purpose semantic index for versioned terminology records,
independent of the MCP server. The NCI Thesaurus (NCIt) is one configured source, not a
requirement of the index. The package now contains page reconciliation and the SQLite engine;
evaluation, calibration, and a standalone EVS reader are separate work. See the
[extraction plan](https://github.com/CBIIT/nci-sip-mcp/issues/1386).

## Index flow and remaining work

The [source boundary](https://github.com/CBIIT/nci-sip-mcp/issues/1386#issuecomment-7928111204)
separates source-specific policy from building and searching snapshots. The
[Advisor verdict](https://github.com/CBIIT/nci-sip-mcp/issues/1386#issuecomment-7928405424)
preserves the scorer and caller contract. Reconciliation alone does not establish that
storage works for another source; that still needs a build, reopen, and search proof.

```mermaid
flowchart TD
  S["Source plug-in · pinned release and record pages"] --> R["Reconcile pages · identity, counts and unique keys"]
  R --> B["Build snapshot · pinned model revision"]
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
| Quality gates | In place | [CI](.github/workflows/ci.yml) checks lint, tests and the built wheel. [Audit](.github/workflows/audit.yml), [dependency review](.github/workflows/dependency-review.yml) and CodeQL check dependencies and code. Scorecard is advisory. |
| Release and docs path | In place | [Read-only tag report](.github/workflows/tag.yml) and [owner-tagged release](.github/workflows/release.yml) workflows. No PyPI release or Pages deployment yet. |
| Snapshot build and exact search | In place | [SQLite engine](src/terminology_semantic_index/index.py) with preserved schema-6 scores and paging. The `index` extra enables vector and hybrid scoring; `embeddings` enables the model provider. |
| Evaluation and calibration | Planned | [Next extraction slice](https://github.com/CBIIT/nci-sip-mcp/issues/1386#issuecomment-7936381343). The engine stores evaluation evidence and requires a passing report for production activation. |
| Standalone NCIt source reader | Planned | [Read and verify EVS pages for one release](https://github.com/CBIIT/nci-sip-mcp/issues/1386#issuecomment-7929025323). |

## Develop

Use Python 3.14 or newer and uv. Install the locked environment and commit hooks:

```bash
uv sync --locked
uv run --frozen pre-commit install
uv run --frozen ruff check .
uv run --frozen basedpyright
uv run --frozen pytest
uv run --frozen --only-group docs python scripts/docs_site.py site-preview
```

CI measures branch coverage and requires 95% coverage of changed lines. Codecov reports
coverage but does not gate merges. CI also checks the built wheel and sdist and imports the
wheel in a separate environment.

## Release and security

- **Release:** The owner tags the SHA reported by [Tag](.github/workflows/tag.yml). The [release workflow](.github/workflows/release.yml) publishes after PyPI approval and deploys Pages for final releases. See [release steps](CONTRIBUTING.md#maintainer-settings).
- **Security:** Report vulnerabilities privately through the [security policy](SECURITY.md), not in a public issue or PR.
