"""The tagging workflow names a tag only for a release pull request that the owner merged, and only once."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import pytest

import release_tag

if TYPE_CHECKING:
    from pathlib import Path

OWNER = 'owner'


def git(repo: Path, *args: str) -> str:
    return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, check=True, text=True).stdout.strip()


def commit(repo: Path, version: str, message: str) -> str:
    init = repo / 'src' / 'terminology_semantic_index' / '__init__.py'
    init.parent.mkdir(parents=True, exist_ok=True)
    init.write_text(f"__version__ = '{version}'\n")
    git(repo, 'add', '-A')
    git(repo, 'commit', '-q', '--allow-empty', '-m', message)
    return git(repo, 'rev-parse', 'HEAD')


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', '/dev/null')
    monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')
    for variable in ('AUTHOR', 'COMMITTER'):
        monkeypatch.setenv(f'GIT_{variable}_NAME', 'x')
        monkeypatch.setenv(f'GIT_{variable}_EMAIL', 'x@example.invalid')
    git(tmp_path, 'init', '-q', '-b', 'main')
    commit(tmp_path, '0.4.0', 'chore: release 0.4.0')
    monkeypatch.chdir(tmp_path)
    return tmp_path


def merge(repo: Path, version: str) -> str:
    """The merge commit of a pull request whose one commit sets ``version``."""
    git(repo, 'switch', '-q', '-c', f'pr-{version}')
    commit(repo, version, f'chore: set {version}')
    git(repo, 'switch', '-q', 'main')
    git(repo, 'merge', '-q', '--no-ff', '-m', 'Merge pull request', f'pr-{version}')
    return git(repo, 'rev-parse', 'HEAD')


def test_a_release_merge_by_the_owner_names_its_tag(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sha = merge(repo, '0.5.0')
    assert release_tag.main([sha, OWNER, OWNER]) == 0
    captured = capsys.readouterr()
    assert captured.out == 'v0.5.0\n'
    assert captured.err == f'{sha} sets 0.5.0 (from 0.4.0), merged by the owner: tagging v0.5.0\n'


@pytest.mark.parametrize(
    ('merged_by', 'reason'),
    [
        ('someone', 'sets 0.5.0, but someone merged it, not the owner owner: no tag; the owner pushes v0.5.0 by hand'),
        ('', 'sets 0.5.0, but it is not the merge of a pull request: no tag; the owner pushes v0.5.0 by hand'),
    ],
)
def test_a_release_not_merged_by_the_owner_is_not_tagged(
    merged_by: str, reason: str, repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Only the owner merges a release pull request (#284): the job's log says why it skipped."""
    sha = merge(repo, '0.5.0')
    assert release_tag.main([sha, merged_by, OWNER]) == 0
    assert capsys.readouterr() == ('', f'{sha} {reason}\n')


def test_a_merge_that_keeps_the_version_is_not_tagged(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sha = merge(repo, '0.4.0')
    assert release_tag.main([sha, OWNER, OWNER]) == 0
    assert capsys.readouterr() == ('', f'{sha} keeps 0.4.0: not a release, no tag\n')


def test_a_merge_moving_the_legacy_version_is_not_tagged(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    init = repo / 'src' / 'terminology_semantic_index' / '__init__.py'
    init.write_text('__version__ = version("terminology-semantic-index")\n')
    (repo / 'pyproject.toml').write_text('[project]\nversion = "0.1.0"\n')
    git(repo, 'add', '-A')
    git(repo, 'commit', '-m', 'chore: legacy setup')
    sha = merge(repo, '0.1.0')
    assert release_tag.main([sha, OWNER, OWNER]) == 0
    assert capsys.readouterr() == ('', f'{sha} keeps 0.1.0: not a release, no tag\n')


def test_a_version_already_tagged_is_not_tagged_again(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A re-run of CI on the merge, or a tag the owner pushed by hand, must not make a second tag or dispatch."""
    sha = merge(repo, '0.5.0')
    git(repo, 'tag', 'v0.5.0', sha)
    assert release_tag.main([sha, OWNER, OWNER]) == 0
    assert capsys.readouterr() == ('', f'{sha} sets 0.5.0, but v0.5.0 exists already: no tag\n')
