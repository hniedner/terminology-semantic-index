# terminology-semantic-index

[![CI](https://github.com/hniedner/terminology-semantic-index/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hniedner/terminology-semantic-index/actions/workflows/ci.yml?query=branch%3Amain)
[![CodeQL](https://github.com/hniedner/terminology-semantic-index/actions/workflows/codeql.yml/badge.svg?branch=main)](https://github.com/hniedner/terminology-semantic-index/actions/workflows/codeql.yml?query=branch%3Amain)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/hniedner/terminology-semantic-index/badge)](https://scorecard.dev/viewer/?uri=github.com/hniedner/terminology-semantic-index)
[![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https://raw.githubusercontent.com/hniedner/terminology-semantic-index/main/pyproject.toml)](pyproject.toml)
[![Licence: Apache-2.0](https://img.shields.io/github/license/hniedner/terminology-semantic-index)](LICENSE)

A search index for versioned records of any terminology, ontology or registry, with any embedding model. It finds records by
words, by meaning, or by both, and every answer names the release that it comes from.

- **Stores:** one SQLite file, or a schema in PostgreSQL with pgvector.
- **Your model:** the package loads none. You pass a function that turns texts into vectors.
- **Safe releases:** a build is complete or not visible. A production build is served only after it passed an evaluation, and
  one call goes back to the build before it.
- **Exact and repeatable:** all vectors are compared, and the same query on the same build gives the same pages.

Start with the [overview and example](docs/index.md).

```mermaid
flowchart TD
  S["Your records of one release per source"] --> B["Build · your model computes the vectors"]
  B --> E{"Evaluation passed?"}
  E -->|Yes, or a sample| A["Activate"]
  E -->|No| X["Not served"]
  A --> Q["Search by words, vectors or both"]
  A -->|Something is wrong| R["Roll back to the build before"]
```

## Status

Not released yet. The [design for 1.0.0](docs/design.md) says what the first release will hold, and the
[milestone](https://github.com/hniedner/terminology-semantic-index/milestone/1) what is left.

| Part | State |
| --- | --- |
| Builds, activation, rollback, search | In place on SQLite and PostgreSQL |
| Evaluation | [Being written anew](https://github.com/hniedner/terminology-semantic-index/issues/50). Until then `main` cannot activate a production build |
| Source configurations, the command `tsi`, OpenSearch | Planned for 1.0.0 |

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
- **Security:** Report vulnerabilities privately through the [security policy](SECURITY.md), not in a public issue or PR.
