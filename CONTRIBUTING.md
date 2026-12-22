# Contributing

Use the [development commands](README.md#develop) to install the locked environment and run the
local checks. Open a pull request against `main` with a Conventional Commit title. Use that
title as the squash commit subject.

## Maintainer settings

- **Main:** Require pull requests. Protect against force-pushes and deletion. Keep these checks
  required: `test`, `pip-audit`, `dependency-review`, `CodeQL`, and `conventional commit subject`.
  Keep the dependency graph and CodeQL default setup for Python and Actions enabled, including
  the code-scanning rule on `main`. Scorecard runs as an advisory check.
- **Release tags:** Restrict creation of `v*` tags to release operators and prevent updates and
  deletion. The [release workflow](.github/workflows/release.yml) accepts a `vX.Y.Z` tag only if
  its version matches the package and its commit is in the history of `main`.
- **PyPI:** Require a reviewer for the `pypi` environment and allow deployment from `v*` tags
  only. In the [trusted publisher form](https://docs.pypi.org/trusted-publishers/adding-a-publisher/),
  enter project `terminology-semantic-index`, owner `hniedner`, repository
  `terminology-semantic-index`, workflow filename `release.yml` (no directory prefix), and
  environment `pypi`. The workflow file is
  [`.github/workflows/release.yml`](.github/workflows/release.yml). Only the upload job can obtain
  the PyPI token; do not store an API token.
- **Pages:** Select GitHub Actions as the source, with `v*` tag deployments allowed in the
  `github-pages` environment. Keep repository artifact retention at or above 35 days so Pages
  can still deploy after a PyPI approval wait.
