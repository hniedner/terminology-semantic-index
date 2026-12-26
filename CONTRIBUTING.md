# Contributing

Use the [development commands](README.md#develop) to install the locked environment and run the
local checks. Open a pull request against `main` with a Conventional Commit title. CI checks the
contributor commits and the title that becomes the squash subject. When the API changes
incompatibly, include `!` in the title (for example `fix(api)!: ...`); the squash body is blank.

Code that reads input from outside has property-based tests, in `tests/test_*_properties.py`.
[`tests/conftest.py`](tests/conftest.py) says how they run and how to run them with random inputs. If
one finds a defect, keep the reduced input as a regression test.

## Tests of the stores on a server

The tests of the PostgreSQL and OpenSearch stores need a server and are skipped without one. CI runs them on the lowest
and the newest supported version. To run them here:

```bash
podman run --detach --rm --name tsi-test-pg --publish 127.0.0.1:5432:5432 \
  --env POSTGRES_USER=tsi --env POSTGRES_PASSWORD=only-for-the-tests docker.io/pgvector/pgvector:1.0.0-pg19
export TSI_TEST_POSTGRES=postgresql://tsi:only-for-the-tests@127.0.0.1:5432/tsi
export TSI_TEST_POSTGRES_RESTART="podman restart tsi-test-pg"
uv run --frozen pytest tests/test_postgres_store.py tests/test_postgres_pools.py
podman stop tsi-test-pg
```

```bash
podman run --detach --rm --name tsi-test-os --publish 127.0.0.1:9200:9200 --env discovery.type=single-node \
  --env DISABLE_SECURITY_PLUGIN=true --env DISABLE_INSTALL_DEMO_CONFIG=true docker.io/opensearchproject/opensearch:3.10.1
until curl --silent --fail http://127.0.0.1:9200/_cluster/health; do sleep 2; done
export TSI_TEST_OPENSEARCH=http://tsi:only-for-the-tests@127.0.0.1:9200  # this server checks no password
export TSI_TEST_OPENSEARCH_RESTART="podman restart tsi-test-os"
uv run --frozen pytest tests/test_opensearch_store.py tests/test_index_opensearch.py tests/test_opensearch_clients.py
podman stop tsi-test-os
```

## Maintainer settings

- **Main:** Require pull requests and up-to-date branches. Protect against force-pushes and
  deletion. Keep the dependency graph and CodeQL `code_scanning` rule enabled. See the
  [required checks](#required-checks). Scorecard and Codecov are advisory; Codecov uses OIDC,
  not a stored token.
- **Release tags:** The creation ruleset allows only repository admins to bypass the `v*` tag
  creation restriction. The separate immutability ruleset has no bypass for updates, force
  pushes, or deletion of `v*` tags. The Actions workflow receives no permission to create tags.
- **Release steps:** Set git-cliff's next version, also in the links of the [README](README.md), and add a dated [CHANGELOG](CHANGELOG.md)
  entry in the release PR. After green CI on `main`, the read-only [Tag](.github/workflows/tag.yml)
  job checks the candidate and reports the exact SHA and `v<version>` tag, or says no release
  is due. The owner creates and pushes the tag on that SHA, not whichever commit is latest.
  The [release workflow](.github/workflows/release.yml) verifies tag and version agreement and
  `main` ancestry again before publication.
- **Rehearsal:** A manual `release.yml` run on `main` checks the planned release without
  publishing. Let it finish before the tag is pushed, and start none while a tag run is going: both runs of one
  commit share the group of CI, and the later one cancels the CI of the earlier one.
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

### Required checks

After the CodeQL switch, ruleset `30165827` requires these GitHub Actions contexts:

| Exact context | Producer |
| --- | --- |
| `gate` | CI |
| `dependency-review` | Dependency Review |
| `Analyze (actions)` | CodeQL (integration 15368) |
| `Analyze (python)` | CodeQL (integration 15368) |

[CodeQL](.github/workflows/codeql.yml) runs the default suite for Actions and Python on pull
requests, pushes to `main`, and weekly. The workflow is separate from CI so the release workflow's
CI call does not need `security-events: write`.

For the [#1399 switch](https://github.com/CBIIT/nci-sip-mcp/issues/1399), the Coordinator waits
for Advisor PASS with the introducing PR open, disables default setup, and reruns both jobs.
Before editing the ruleset, confirm both uploads for the current PR merge commit under analysis
key `.github/workflows/codeql.yml:analyze`. Then add the two `Analyze` contexts to `30165827`
without changing `gate`, `dependency-review`, or `code_scanning`. Merge after the edit and normal
clearance.
