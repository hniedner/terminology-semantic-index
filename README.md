# terminology-semantic-index

[![CI](https://github.com/hniedner/terminology-semantic-index/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hniedner/terminology-semantic-index/actions/workflows/ci.yml?query=branch%3Amain)
[![CodeQL](https://github.com/hniedner/terminology-semantic-index/actions/workflows/codeql.yml/badge.svg?branch=main)](https://github.com/hniedner/terminology-semantic-index/actions/workflows/codeql.yml?query=branch%3Amain)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/hniedner/terminology-semantic-index/badge)](https://scorecard.dev/viewer/?uri=github.com/hniedner/terminology-semantic-index)
[![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https://raw.githubusercontent.com/hniedner/terminology-semantic-index/main/pyproject.toml)](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc3/pyproject.toml)
[![Licence: Apache-2.0](https://img.shields.io/github/license/hniedner/terminology-semantic-index)](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc3/LICENSE)

A search index for versioned records of any terminology, ontology or registry, with any embedding model. It finds records by
words, by meaning, or by both, and every answer names the release that it comes from.

- **Stores:** one SQLite file, a schema in PostgreSQL with pgvector, or indexes in OpenSearch.
- **Your model:** the package loads none. You pass an object of a small class that turns texts into vectors.
- **Safe releases:** a build is complete or not visible. A production build is served only after it passed an evaluation, and
  one call goes back to the build before it.
- **Exact and repeatable:** all vectors are compared, and the same query on the same build gives the same pages.

Start with the [overview and example](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc3/docs/index.md).

How a release of your data gets to its users:

1. **Build** an index of your records of one release per source. Your model computes the vectors.
2. **Evaluate** it. A production build that does not pass is not served.
3. **Activate** it, and search by words, by vectors or both.
4. **Roll back** to the build before if something is wrong.

## Install

```bash
pip install 'terminology-semantic-index[index]==1.0.0rc3'
```

The extra `index` installs NumPy, which search by vectors and the evaluation need. Leave out `[index]` only where nothing but search by words runs, on an index that was built and activated elsewhere: a build needs an embedding provider, and a production build an evaluation.

This is a candidate for tests. Version 1.0.0 follows. An index that a candidate wrote has to be built again for 1.0.0. **If you come from an earlier candidate,** read [what changed and what to do](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc3/CHANGELOG.md) first. Coming from 1.0.0rc2, look above all at these things:

- **An empty search field:** a blank query is refused in vector and hybrid mode, and hybrid is the default.
- **Your `connect` for PostgreSQL:** it must not return a connection in the middle of a transaction. If it sets a role, read [how that can be lost](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc3/docs/adopting.md#what-the-application-supplies). No policy of row-level security may apply to its role.
- **Errors by their code:** a time limit has the code `store_timeout` and no longer `storage`.
- **A probe with `verify_active()`:** it searches the build each time now, so [use it for readiness and not every second](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc3/docs/operations.md#probe-a-service).
- **A store that you wrote yourself:** `exact` has one more argument, `limit`.

**`total` is not a number of hits in vector and hybrid mode:** it counts every record that passes the filter. Only a search by words counts what holds a word of the query.

[What stays the same in 1.x](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc3/docs/adopting.md#what-stays-the-same-after-100) and [what the package does not do](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc3/docs/adopting.md#what-fits-and-what-does-not) are on the
page for adopters, with the size and speed of each store.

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

The tests of the PostgreSQL and OpenSearch stores need a server and are skipped without one; see
[Contributing](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc3/CONTRIBUTING.md#tests-of-the-stores-on-a-server).

CI measures branch coverage and requires 95% coverage of changed lines. Codecov reports
coverage but does not gate merges. CI also checks the built wheel and sdist and imports the
wheel in a separate environment.

## Release and security

- **Release:** The owner tags the SHA reported by [Tag](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc3/.github/workflows/tag.yml). The [release workflow](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc3/.github/workflows/release.yml) publishes after PyPI approval and deploys Pages for final releases. See [release steps](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc3/CONTRIBUTING.md#maintainer-settings).
- **Operation:** [Run a store safely](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc3/docs/operations.md) describes how to copy, serve and replace a store.
- **Adoption:** [Adopt this package](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc3/docs/adopting.md) lists what an application supplies and the current limits.
- **Security:** Report vulnerabilities privately through the [security policy](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc3/SECURITY.md), not in a public issue or PR.
