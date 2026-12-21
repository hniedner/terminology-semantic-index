import os
import re
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


def workflow(name):
    return yaml.load((WORKFLOWS / name).read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def test_pending_pypi_publisher_only_uploads_the_tested_tag_artifact():
    release = workflow("release.yml")
    jobs = release["jobs"]

    assert release["on"] == {"push": {"tags": ["v*"]}}
    assert release["permissions"] == {}
    assert jobs["ci"] == {"uses": "./.github/workflows/ci.yml", "permissions": {"contents": "read"}}
    publish = jobs["publish"]
    assert publish["needs"] == "ci"
    assert publish["if"] == "github.ref_type == 'tag' && startsWith(github.ref, 'refs/tags/v')"
    assert publish["environment"] == {
        "name": "pypi",
        "url": "https://pypi.org/project/terminology-semantic-index/",
    }
    assert publish["permissions"] == {"id-token": "write"}
    require_artifact, download, upload = publish["steps"]
    assert require_artifact == {
        "name": "Require this run's tested distribution",
        "env": {"ARTIFACT_ID": "${{ needs.ci.outputs.dist-artifact-id }}"},
        "run": '[[ "$ARTIFACT_ID" =~ ^[0-9]+$ ]]',
    }
    assert re.fullmatch(r"actions/download-artifact@[0-9a-f]{40}", download["uses"])
    assert download["with"] == {
        "artifact-ids": "${{ needs.ci.outputs.dist-artifact-id }}",
        "path": "dist",
    }
    assert set(upload) == {"uses"}
    assert re.fullmatch(r"pypa/gh-action-pypi-publish@[0-9a-f]{40}", upload["uses"])


def test_ci_exports_the_tested_distribution_from_a_tag_build():
    ci = workflow("ci.yml")
    test = ci["jobs"]["test"]
    checkout = test["steps"][0]
    assert re.fullmatch(r"actions/checkout@[0-9a-f]{40}", checkout["uses"])
    assert checkout["with"] == {"fetch-depth": "0", "persist-credentials": "false"}

    (dist,) = [step for step in test["steps"] if step.get("id") == "dist"]
    assert dist["if"] == "github.ref_type == 'tag'"
    assert re.fullmatch(r"actions/upload-artifact@[0-9a-f]{40}", dist["uses"])
    assert dist["with"] == {"name": "dist", "path": "dist/", "if-no-files-found": "error"}
    assert test["outputs"] == {"dist-artifact-id": "${{ steps.dist.outputs.artifact-id }}"}
    outputs = ci["on"]["workflow_call"]["outputs"]
    assert outputs == {
        "dist-artifact-id": {
            "description": "Distribution from the tested tag in this run.",
            "value": "${{ jobs.test.outputs.dist-artifact-id }}",
        }
    }


def git(repo, *arguments):
    return subprocess.run(
        [
            "git",
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            *arguments,
        ],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    ).stdout.strip()


@pytest.fixture(scope="module")
def ancestry(tmp_path_factory):
    repo = tmp_path_factory.mktemp("tag-ancestry")
    git(repo, "init", "-b", "main")
    git(repo, "commit", "--allow-empty", "-m", "Released history")
    on_main = git(repo, "rev-parse", "HEAD")
    git(repo, "update-ref", "refs/remotes/origin/main", on_main)
    git(repo, "commit", "--allow-empty", "-m", "Not on origin/main")
    return repo / ".git", on_main, git(repo, "rev-parse", "HEAD")


@pytest.mark.parametrize("case", ["matching", "wrong-version", "off-main"])
def test_tag_guard_requires_matching_version_and_main_ancestry(ancestry, case):
    git_dir, on_main, off_main = ancestry
    steps = workflow("ci.yml")["jobs"]["test"]["steps"]
    (guard,) = [step for step in steps if step.get("name") == "Validate release tag and commit"]
    assert guard["if"] == "github.ref_type == 'tag'"
    assert guard["env"] == {"TAG": "${{ github.ref_name }}"}
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    major, minor, patch = config["project"]["version"].split(".")
    tag = f"v{major}.{minor}.{int(patch) + (case == 'wrong-version')}"
    result = subprocess.run(
        ["/bin/bash", "-c", guard["run"]],
        cwd=ROOT,
        env=dict(
            os.environ,
            GIT_DIR=str(git_dir),
            TAG=tag,
            GITHUB_SHA=off_main if case == "off-main" else on_main,
        ),
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == (0 if case == "matching" else 1), result.stderr


def test_pages_deploy_uses_tag_documentation_after_pypi_publication():
    ci = workflow("ci.yml")["jobs"]["test"]
    (_dist, site) = ci["steps"][-2:]
    assert ci["permissions"] == {"contents": "read"}
    assert site["if"] == "github.ref_type == 'tag'"
    assert re.fullmatch(r"actions/upload-pages-artifact@[0-9a-f]{40}", site["uses"])
    assert site["with"] == {"path": "site/", "retention-days": "35"}

    pages = workflow("release.yml")["jobs"]["pages"]
    assert pages["needs"] == "publish"
    assert pages["environment"] == {
        "name": "github-pages",
        "url": "${{ steps.deploy.outputs.page_url }}",
    }
    assert pages["permissions"] == {"pages": "write", "id-token": "write"}
    (deploy,) = pages["steps"]
    assert re.fullmatch(r"actions/deploy-pages@[0-9a-f]{40}", deploy["uses"])
