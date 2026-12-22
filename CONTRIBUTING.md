# Contributing

Use the [development commands](README.md#develop) to install the locked environment and run the
local checks. Open a pull request against `main` with a Conventional Commit title. CI checks the
contributor commits and the title that becomes the squash subject. When the API changes
incompatibly, include `!` in the title (for example `fix(api)!: ...`); the squash body is blank.

## Maintainer settings

- **Main:** Require pull requests. Protect against force-pushes and deletion. After the new
  workflows land, require `gate` and `dependency-review` and keep the CodeQL code-scanning rule
  on `main`. Keep the dependency graph and CodeQL default setup for Python and Actions enabled.
  Scorecard and Codecov are advisory; Codecov uses OIDC, not a stored token.
- **Release tags:** Restrict creation of `v*` tags to release operators and prevent updates and
  deletion. The [release workflow](.github/workflows/release.yml) accepts a `v` tag only if its
  version matches the package and its commit is in the history of `main`. Make version
  changes in release PRs with a dated [CHANGELOG](CHANGELOG.md) entry and git-cliff's next
  version. The [tag workflow](.github/workflows/tag.yml) checks an owner-merged release PR
  after its exact landing CI succeeds.
- **Rehearsal:** A manual `release.yml` run on `main` checks the planned release without
  publishing. The unpublished setup version `0.1.0` is not a release candidate and cannot pass
  rehearsal without the release version and a dated changelog entry.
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
