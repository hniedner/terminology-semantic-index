import os
from pathlib import Path
import re
import subprocess
from typing import Any

import pytest
import yaml

from terminology_semantic_index import __version__

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / '.github' / 'workflows'
RELEASE_IF = (
    "github.ref_type == 'tag' && startsWith(github.ref, 'refs/tags/v') && needs.ci.outputs.passed == 'true' && "
    "needs.ci.outputs.dist-artifact-id != ''"
)


def workflow(name: str) -> dict[str | bool, Any]:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding='utf-8'))


def test_pending_pypi_publisher_only_uploads_the_tested_tag_artifact() -> None:
    # PRD-R1: upload only the exact distribution approved by the complete CI workflow.
    release = workflow('release.yml')
    jobs = release['jobs']
    assert release[True] == {'push': {'tags': ['v*']}, 'workflow_dispatch': None}  # YAML 1.1 reads on as True.
    assert release['permissions'] == {}
    assert jobs['ci']['uses'] == './.github/workflows/ci.yml'
    assert jobs['ci']['needs'] == 'check-tag'
    assert jobs['draft-release']['if'] == RELEASE_IF
    publish = jobs['publish']
    assert publish['needs'] == ['ci', 'draft-release']
    assert publish['if'] == RELEASE_IF
    assert publish['environment'] == {'name': 'pypi', 'url': 'https://pypi.org/project/terminology-semantic-index/'}
    assert publish['permissions'] == {'id-token': 'write'}
    guard, download, upload = publish['steps']
    assert guard == {
        'name': "Require this run's tested distribution",
        'env': {'ARTIFACT_ID': '${{ needs.ci.outputs.dist-artifact-id }}'},
        'run': '[[ "$ARTIFACT_ID" =~ ^[0-9]+$ ]]',
    }
    assert re.fullmatch(r'actions/download-artifact@[0-9a-f]{40}', download['uses'])
    assert download['with'] == {'artifact-ids': '${{ needs.ci.outputs.dist-artifact-id }}', 'path': 'dist'}
    assert set(upload) == {'uses'}
    assert re.fullmatch(r'pypa/gh-action-pypi-publish@[0-9a-f]{40}', upload['uses'])


def test_ci_exports_the_tested_distribution() -> None:
    ci = workflow('ci.yml')
    dist = ci['jobs']['dist']
    upload = dist['steps'][-1]
    assert upload['id'] == 'upload'
    assert re.fullmatch(r'actions/upload-artifact@[0-9a-f]{40}', upload['uses'])
    assert upload['with'] == {
        'name': 'dist',
        'path': 'dist/*.tar.gz\ndist/*.whl\n',
        'if-no-files-found': 'error',
        'retention-days': 35,
    }
    assert dist['outputs'] == {'artifact-id': '${{ steps.upload.outputs.artifact-id }}'}
    outputs = ci[True]['workflow_call']['outputs']
    assert {name: output['value'] for name, output in outputs.items()} == {
        'dist-artifact-id': '${{ jobs.dist.outputs.artifact-id }}',
        'passed': '${{ jobs.gate.outputs.passed }}',
    }
    steps = ci['jobs']['dist-check']['steps']
    (download,) = [step for step in steps if 'download-artifact@' in step.get('uses', '')]
    assert download['with'] == {'artifact-ids': '${{ needs.dist.outputs.artifact-id }}', 'path': 'dist'}


def git(repo: Path, *arguments: str) -> str:
    return subprocess.run(  # noqa: S603 - parameters are fixed test data
        [
            '/usr/bin/git',
            '-c',
            'user.name=Fixture',
            '-c',
            'user.email=fixture@example.invalid',
            '-c',
            'commit.gpgsign=false',
            '-c',
            'core.hooksPath=/dev/null',
            *arguments,
        ],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    ).stdout.strip()


@pytest.fixture(scope='module')
def ancestry(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str, str]:
    repo = tmp_path_factory.mktemp('tag-ancestry')
    git(repo, 'init', '-b', 'main')
    git(repo, 'commit', '--allow-empty', '-m', 'Released history')
    on_main = git(repo, 'rev-parse', 'HEAD')
    git(repo, 'update-ref', 'refs/remotes/origin/main', on_main)
    git(repo, 'commit', '--allow-empty', '-m', 'Not on origin/main')
    return repo / '.git', on_main, git(repo, 'rev-parse', 'HEAD')


@pytest.mark.parametrize(('case', 'expected'), [('matching', 0), ('wrong-version', 1), ('off-main', 1)])
def test_tag_guard_requires_matching_version_and_main_ancestry(
    ancestry: tuple[Path, str, str],
    case: str,
    expected: int,
) -> None:
    git_dir, on_main, off_main = ancestry
    steps = workflow('release.yml')['jobs']['check-tag']['steps']
    assert steps[0]['with'] == {'persist-credentials': False, 'fetch-depth': 0}
    (guard,) = [step for step in steps if step.get('name', '').startswith('The tag is v<version>')]
    (main,) = [step for step in steps if step.get('name') == 'The commit is on main']
    assert guard['if'] == "github.ref_type == 'tag'"
    assert guard['env'] == {'TAG': '${{ github.ref_name }}'}
    major, minor, patch = __version__.split('.')
    tag = f'v{major}.{minor}.{int(patch) + (case == "wrong-version")}'
    result = subprocess.run(  # noqa: S603 - the two steps come from the trusted local workflow
        ['/bin/bash', '-ec', guard['run'] + '\n' + main['run']],
        cwd=ROOT,
        env=dict(os.environ, GIT_DIR=str(git_dir), TAG=tag, GITHUB_SHA=off_main if case == 'off-main' else on_main),
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == expected, result.stderr


def test_pages_deploy_uses_tag_documentation_after_pypi_publication() -> None:
    jobs = workflow('release.yml')['jobs']
    site = jobs['site']
    assert site['needs'] == 'publish-release'
    upload = site['steps'][-1]
    assert re.fullmatch(r'actions/upload-pages-artifact@[0-9a-f]{40}', upload['uses'])
    assert upload['with'] == {'path': '${{ runner.temp }}/docs/site', 'retention-days': 35}
    pages = jobs['pages']
    assert pages['needs'] == 'site'
    assert pages['environment'] == {'name': 'github-pages', 'url': '${{ steps.deploy.outputs.page_url }}'}
    assert pages['permissions'] == {'pages': 'write', 'id-token': 'write'}
    (deploy,) = pages['steps']
    assert re.fullmatch(r'actions/deploy-pages@[0-9a-f]{40}', deploy['uses'])
