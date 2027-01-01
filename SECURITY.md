# Security policy

## Reporting a vulnerability

Use GitHub's [private vulnerability reporting](https://github.com/hniedner/terminology-semantic-index/security/advisories/new)
for suspected vulnerabilities. Do not report them in a public issue or pull request.

Include:

- the package version, or the commit if you run from source;
- the configured terminology source and its release;
- the embedding model;
- a minimal reproduction and the observed impact.

[Who can send what](docs/trust.md) says what must never happen, and which test holds it.

## Supported versions

Only the latest release on PyPI receives security fixes.

## What to expect

We will acknowledge the report, then provide a fix or explain why we are not treating the
report as a vulnerability. We will coordinate disclosure with you. Keep details private until
the agreed disclosure date.

## Cryptography

The package uses no cryptography for security. SHA-256 only makes digests that identify or spread
data: among others of profiles, files and records, of names and attribute values in OpenSearch, and of words in
the hashing provider, which is for tests and development. None of them protects against an attacker. Build ids are random UUIDs (`uuid4`) and
are not secrets. Not tested: a host in FIPS mode.

## Release files

- **PyPI:** the [release workflow](.github/workflows/release.yml) publishes by trusted publishing
  with `pypa/gh-action-pypi-publish` v1.14.3. The source of this action signs a
  [PEP 740 attestation](https://docs.pypi.org/attestations/) for each file and uploads it, unless
  that is switched off, which the workflow does not do.
- **GitHub releases:** the workflow attaches the same two files, without an attestation. Install
  from PyPI, or compare the SHA-256 with the one on PyPI.
- **SBOM:** none is published. The wheel has no required dependencies; the `index` extra adds NumPy.
  The CycloneDX export of uv is still marked experimental (uv 0.14.0).

## OpenSSF Scorecard findings

Scorecard is advisory. These findings were open on 22 December 2026:

| Check | What it means here |
| --- | --- |
| Dangerous-Workflow | [`tag.yml`](.github/workflows/tag.yml) checks out the commit of a finished CI run. It runs only after a successful run for a push to this repository's `main`, checks that the commit is on `main` before it runs a script from it, has read-only permission and uses no stored secret. |
| Branch-Protection | A ruleset without bypass protects `main`: pull requests, required checks, no force push, no deletion. It requires no approval, because the project has one maintainer and GitHub does not let authors approve their own pull requests. |
| Code-Review | Scorecard counts approvals, and with one maintainer there are none. Of the 74 pull requests merged before 1.0.0rc3 was published, Copilot reviewed all except #113 and #116, which say so. Most also record a review by a separate agent. |
| SAST | CodeQL runs on every pull request and every push to `main`. The score counts past commits, and one of 22 was not checked. |
| Maintained | Scorecard gives 0 to every repository in its first 90 days. This one was created on 21 December 2026. |
| Fuzzing | Property-based tests with [Hypothesis](https://hypothesis.readthedocs.io/) check the code that reads query text, evaluation sets, source files, deployment files, the stored catalog and the records and pages of a source: with fixed inputs in every CI run, and [once a week](.github/workflows/property-tests.yml) with random ones. The alert can stay open, because for Python Scorecard looks only for Atheris, OSS-Fuzz and ClusterFuzzLite. |
| CII-Best-Practices | The project does not have the badge yet. [Issue 67](https://github.com/hniedner/terminology-semantic-index/issues/67) tracks it. |
| Dependency-Update-Tool | [Dependabot](.github/dependabot.yml) proposes updates of the pinned actions and of the direct dependencies in `uv.lock` every week. The [audit workflow](.github/workflows/audit.yml) checks the locked packages for known vulnerabilities every day. |
