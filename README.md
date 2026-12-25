# terminology-semantic-index

[![CI](https://github.com/hniedner/terminology-semantic-index/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hniedner/terminology-semantic-index/actions/workflows/ci.yml?query=branch%3Amain)
[![CodeQL](https://github.com/hniedner/terminology-semantic-index/actions/workflows/codeql.yml/badge.svg?branch=main)](https://github.com/hniedner/terminology-semantic-index/actions/workflows/codeql.yml?query=branch%3Amain)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/hniedner/terminology-semantic-index/badge)](https://scorecard.dev/viewer/?uri=github.com/hniedner/terminology-semantic-index)
[![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https://raw.githubusercontent.com/hniedner/terminology-semantic-index/main/pyproject.toml)](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/pyproject.toml)
[![Licence: Apache-2.0](https://img.shields.io/github/license/hniedner/terminology-semantic-index)](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/LICENSE)

A search index for versioned records of any terminology, ontology or registry, with any embedding model. It finds records by
words, by meaning, or by both, and every answer names the release that it comes from.

- **Stores:** one SQLite file, a schema in PostgreSQL with pgvector, or indexes in OpenSearch.
- **Your model:** the package loads none. You pass an object of a small class that turns texts into vectors.
- **Safe releases:** a build is complete or not visible. A production build is served only after it passed an evaluation, and
  one call goes back to the build before it.
- **Exact and repeatable:** all vectors are compared, and the same query on the same build gives the same pages.

Start with the [overview and example](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/index.md).

How a release of your data gets to its users:

1. **Build** an index of your records of one release per source. Your model computes the vectors.
2. **Evaluate** it. A production build that does not pass is not served.
3. **Activate** it, and search by words, by vectors or both.
4. **Roll back** to the build before if something is wrong.

## Install

```bash
pip install 'terminology-semantic-index[index]'
```

Leave out `[index]` if you only search by words. Python 3.12 or later is needed. A driver for PostgreSQL, an HTTP client for OpenSearch and the library that runs your model are yours to choose.

## Before you rely on it

**What the package does not do**

- **It knows no users.** A filter is a condition of a search and no protection: whoever can choose it can leave it out. The page [who can send what, and what must never happen](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/trust.md) says what your service has to do.
- **Every search compares every vector that passes the filter.** So results are exact, and the time grows with the index: [measured](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/adopting.md#size-and-time) with 214,000 records and 932,000 texts, a hybrid search takes 1.4 to 2.9 seconds, depending on the store.
- **A build is made whole.** No record of it can be added or changed later; a new release of your data is a new build.
- **A value that somebody changes in the database is not noticed.** Rows that are lost are.
- The package brings no model, no HTTP service and no sign-in. Read the [known limits](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/adopting.md#what-fits-and-what-does-not) before you choose a store.

**What it refuses, so that you are not surprised:** another model than that of the build, a filter with more than 500 attributes or with values that can be read only once, vectors of more than 65,536 numbers, a text with a NUL character, a PostgreSQL connection whose encoding is not UTF8, and a store that is damaged. Each has an error with a [code](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/adopting.md#codes-of-errors).

**What you can count on in 1.x:** the public names, the codes of errors, the formats of files and exports, and the rules of a ranking stay, and a later 1.x reads what an earlier one wrote. The page for adopters says [exactly what stays the same](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/adopting.md#what-stays-the-same-after-100), and what can change.

**If you used a candidate** (1.0.0rc1 or 1.0.0rc2), build your indexes again, and read the [notes](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/CHANGELOG.md).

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
[Contributing](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/CONTRIBUTING.md#tests-of-the-stores-on-a-server).

CI measures branch coverage and requires 95% coverage of changed lines. Codecov reports
coverage but does not gate merges. CI also checks the built wheel and sdist and imports the
wheel in a separate environment.

## Release and security

- **Release:** The owner tags the SHA reported by [Tag](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/.github/workflows/tag.yml). The [release workflow](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/.github/workflows/release.yml) publishes after PyPI approval and deploys Pages for final releases. See [release steps](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/CONTRIBUTING.md#maintainer-settings).
- **Operation:** [Run a store safely](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/operations.md) describes how to copy, serve and replace a store.
- **Adoption:** [Adopt this package](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/adopting.md) lists what an application supplies and the current limits.
- **Security:** Report vulnerabilities privately through the [security policy](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/SECURITY.md), not in a public issue or PR.
