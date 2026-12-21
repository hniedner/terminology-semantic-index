# terminology-semantic-index

A semantic index for terminology records. The NCI Thesaurus (NCIt) is one configured source,
not the index's identity. This repository will host the index independently of the MCP server;
see [the extraction plan](https://github.com/CBIIT/nci-sip-mcp/issues/1386).

This change sets up the package and delivery checks. It does not contain the index or EVS
reader yet.

## Develop

Use Python 3.14 and PDM. Install the locked environment and commit hooks:

```bash
pdm install --check
pdm run pre-commit install
pdm run lint
pdm run test
pdm run docs-build
```

The test command enforces 95% package coverage with branch measurement enabled. CI builds the
wheel and sdist and smoke-tests the wheel in a separate environment.

## Delivery

The [documentation](https://hniedner.github.io/terminology-semantic-index/) is deployed from
a release tag by GitHub Actions. Only an authorized `vX.Y.Z` tag on `main` matching the package
version can start publication. The release workflow tests and builds before requesting review
in the `pypi` environment. Only the PyPI upload job has PyPI OIDC access; no PyPI API token is
stored. This scaffold does not create a tag or upload a package.

The owner configures the `main` and `v*` rulesets, enables the dependency graph and CodeQL
default setup (Python and Actions), selects GitHub Actions as the Pages source, and configures
the `github-pages` deployment environment for release tags. Use pull requests and squash
merges with the PR title as the commit subject. Require `test`, `pip-audit`, `dependency-review`,
`CodeQL` and `conventional commit subject`; Scorecard is advisory. For `pypi`, require a reviewer,
allow only `v*` tags, and register the trusted publisher for this repository's `release.yml`
workflow and `pypi` environment in PyPI. Keep repository artifact retention at or above 35 days
so Pages can deploy after a PyPI approval wait.

Licensed under [Apache-2.0](LICENSE).
Report vulnerabilities through the private channel in the [security policy](SECURITY.md).
