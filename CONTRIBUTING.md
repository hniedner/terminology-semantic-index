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
- **Release tags:** The creation ruleset allows only repository admins to bypass the `v*` tag
  creation restriction. The separate immutability ruleset has no bypass for updates, force
  pushes, or deletion of `v*` tags. The Actions workflow receives no permission to create tags.
- **Release steps:** Set git-cliff's next version and add a dated [CHANGELOG](CHANGELOG.md)
  entry in the release PR. After green CI on `main`, the read-only [Tag](.github/workflows/tag.yml)
  job checks the candidate and reports the exact SHA and `v<version>` tag, or says no release
  is due. The owner creates and pushes the tag on that SHA, not whichever commit is latest.
  The [release workflow](.github/workflows/release.yml) verifies tag and version agreement and
  `main` ancestry again before publication.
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
