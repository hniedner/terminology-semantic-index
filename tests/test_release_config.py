import re
from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"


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


def test_pages_deploy_uses_tag_documentation_after_pypi_publication():
    ci = workflow("ci.yml")["jobs"]["test"]
    (_dist, site) = ci["steps"][-2:]
    assert ci["permissions"] == {"contents": "read"}
    assert site["if"] == "github.ref_type == 'tag'"
    assert re.fullmatch(r"actions/upload-pages-artifact@[0-9a-f]{40}", site["uses"])
    assert site["with"] == {"path": "site/"}

    pages = workflow("release.yml")["jobs"]["pages"]
    assert pages["needs"] == "publish"
    assert pages["environment"] == {
        "name": "github-pages",
        "url": "${{ steps.deploy.outputs.page_url }}",
    }
    assert pages["permissions"] == {"pages": "write", "id-token": "write"}
    (deploy,) = pages["steps"]
    assert re.fullmatch(r"actions/deploy-pages@[0-9a-f]{40}", deploy["uses"])
