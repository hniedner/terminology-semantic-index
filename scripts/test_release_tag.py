"""The tag report names a candidate for an untagged version change, without creating a tag."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import pytest

import release_tag

if TYPE_CHECKING:
    from pathlib import Path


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


def test_a_release_merge_reports_the_owner_candidate_without_writing_a_tag(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sha = merge(repo, '0.5.0')
    commit(repo, '0.5.1', 'chore: main advanced')
    assert release_tag.main([sha]) == 0
    captured = capsys.readouterr()
    assert captured.out == 'v0.5.0\n'
    assert captured.err == f'{sha} sets 0.5.0 (from 0.4.0): candidate v0.5.0 for the owner\n'
    assert git(repo, 'tag', '--list') == ''


def test_a_merge_that_keeps_the_version_is_not_tagged(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sha = merge(repo, '0.4.0')
    assert release_tag.main([sha]) == 0
    assert capsys.readouterr() == ('', f'{sha} keeps 0.4.0: not a release, no tag\n')


def test_a_merge_moving_the_legacy_version_is_not_tagged(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    init = repo / 'src' / 'terminology_semantic_index' / '__init__.py'
    init.write_text('__version__ = version("terminology-semantic-index")\n')
    (repo / 'pyproject.toml').write_text('[project]\nversion = "0.1.0"\n')
    git(repo, 'add', '-A')
    git(repo, 'commit', '-m', 'chore: legacy setup')
    sha = merge(repo, '0.1.0')
    assert release_tag.main([sha]) == 0
    assert capsys.readouterr() == ('', f'{sha} keeps 0.1.0: not a release, no tag\n')


def test_a_version_already_tagged_is_not_tagged_again(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A re-run does not report a candidate after the owner has used the version."""
    sha = merge(repo, '0.5.0')
    git(repo, 'tag', 'v0.5.0', sha)
    assert release_tag.main([sha]) == 0
    assert capsys.readouterr() == ('', f'{sha} sets 0.5.0, but v0.5.0 exists already: no tag\n')
