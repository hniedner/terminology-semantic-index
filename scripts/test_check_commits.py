"""CI's check of a change's commit headers refuses work in progress and anything the commit-msg hook refuses."""

from __future__ import annotations

import os
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

import check_commits

if TYPE_CHECKING:
    from pathlib import Path

# Each header is one commit's whole first line; None: accepted, else the start of its finding.
HEADERS: dict[bytes, str | None] = {
    b'feat: x': None,
    b'fixup! feat: x': 'not for main (squash or reword it): fixup! feat: x',
    b'squash! feat: x': 'not for main (squash or reword it): squash! feat: x',
    b'amend! feat: x': 'not for main (squash or reword it): amend! feat: x',
    b"Merge branch 'main' into x": "not for main (squash or reword it): Merge branch 'main' into x",
    b'# feat: x': 'not for main (squash or reword it): # feat: x',
    b'Free prose': 'not a conventional header of at most 100 characters: Free prose',
    b'': 'not a conventional header of at most 100 characters: ',
    b'Free\r::warning::y': 'not a conventional header of at most 100 characters: Free?::warning::y',
}


def git(repo: Path, *args: str, message: bytes | None = None) -> str:
    run = subprocess.run(['git', '-C', str(repo), *args], input=message, capture_output=True, check=True)
    return run.stdout.decode().strip()


def commit(repo: Path, header: bytes) -> str:
    git(
        repo,
        'commit',
        '-q',
        '--allow-empty',
        '--allow-empty-message',
        '--cleanup=verbatim',
        '-F',
        '-',
        message=header + b'\n\nbody\n',
    )
    return git(repo, 'rev-parse', 'HEAD')


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', os.devnull)
    monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')
    for name in ('GIT_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE', 'GITHUB_EVENT_NAME', 'PR_TITLE'):
        monkeypatch.delenv(name, raising=False)
    for variable in ('AUTHOR', 'COMMITTER'):
        monkeypatch.setenv(f'GIT_{variable}_NAME', 'x')
        monkeypatch.setenv(f'GIT_{variable}_EMAIL', 'x@example.invalid')
        monkeypatch.setenv(f'GIT_{variable}_DATE', '2026-01-01T00:00:00+00:00')
    git(tmp_path, 'init', '-q', '-b', 'main')
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_each_header_is_accepted_or_refused(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A lost prefix in the work-in-progress refusal, a header no longer run through the hook, or a control character
    printed as it is each turn a row of this table. A merge commit is not checked, whatever its header."""
    base = commit(repo, b'feat: base')
    shas = {header: commit(repo, header) for header in HEADERS}
    git(repo, 'switch', '-q', '-c', 'side', base)
    commit(repo, b'feat: side')
    git(repo, 'switch', '-q', 'main')
    git(repo, 'merge', '-q', '--no-ff', '-m', 'Merge branch side', 'side')
    head = git(repo, 'rev-parse', 'HEAD')
    assert check_commits.main([head, base]) == 1
    captured = capsys.readouterr()
    expected = {f'{shas[header]}: {found}' for header, found in HEADERS.items() if found}
    assert set(captured.err.splitlines()) == expected
    assert captured.out.endswith(f'{len(HEADERS) + 1} commit(s) checked, {base}..{head}\n')


@pytest.mark.parametrize(
    ('event', 'title', 'error'),
    [
        ('pull_request', None, 'PR_TITLE: missing pull request title'),
        ('pull_request', '', 'PR_TITLE: missing pull request title'),
        ('pull_request', 'Free prose', 'PR_TITLE: not a conventional header of at most 100 characters: Free prose'),
        ('pull_request', 'fixup! fix: x', 'PR_TITLE: not for main (squash or reword it): fixup! fix: x'),
        ('pull_request', 'fix: x\nbody', 'PR_TITLE: the pull request title must be a single line'),
        ('pull_request', 'fix: x\r', 'PR_TITLE: the pull request title must be a single line'),
        ('pull_request', 'fix(package)!: x', ''),
        ('push', 'Free prose', ''),
    ],
    ids=['missing', 'empty', 'nonconventional', 'work in progress', 'multiline', 'trailing CR', 'valid', 'push'],
)
def test_the_script_checks_the_squash_title_on_pull_requests(
    repo: Path, monkeypatch: pytest.MonkeyPatch, event: str, title: str | None, error: str
) -> None:
    """The actual squash subject needs to pass the commit-header rules even when the commits already pass them."""
    monkeypatch.setenv('GITHUB_EVENT_NAME', event)
    if title is not None:
        monkeypatch.setenv('PR_TITLE', title)
    base = commit(repo, b'feat: base')
    head = commit(repo, b'fix: x')
    run = subprocess.run(
        [sys.executable, check_commits.__file__, head, base], cwd=repo, capture_output=True, text=True, check=False
    )
    assert run.returncode == int(bool(error))
    assert run.stderr.splitlines() == ([error] if error else [])


@pytest.mark.parametrize('base', ['', '0' * 40])
def test_no_base_in_the_clone_checks_the_last_commit(base: str, repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """An empty base, or one the clone lacks (a push's `before` after a force push), checks HEAD~1..HEAD."""
    commit(repo, b'Free prose')
    head = commit(repo, b'feat: x')
    assert check_commits.main([head, base]) == 0
    assert capsys.readouterr().out == (
        'This event names no base commit in this clone (a new branch or tag, a release, a manual run):\n'
        f'checking {head}~1..{head}.\n'
        f'1 commit(s) checked, {head}~1..{head}\n'
    )


def test_a_hook_that_does_not_run_fails(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A crash of the hook's command prints no refused file, which must not read as every header accepted."""
    (repo / '.pre-commit-config.yaml').write_text(
        'repos:\n- repo: local\n  hooks:\n  - {id: commit-header, language: pygrep, entry: "(", args: []}\n'
    )
    monkeypatch.setattr(check_commits, 'ROOT', repo)
    commit(repo, b'feat: base')
    head = commit(repo, b'feat: x')
    with pytest.raises(
        SystemExit, match=r'(?s)^the commit-header hook did not run \(exit status 1\):\n.*unterminated subpattern'
    ):
        check_commits.main([head, ''])


@pytest.mark.parametrize('first', [False, True])
def test_a_range_git_cannot_list_fails(first: bool, repo: Path) -> None:
    """An unknown head, or a root commit whose HEAD~1 does not exist, must not read as no commit to check."""
    head = commit(repo, b'Free prose') if first else 'f' * 40
    with pytest.raises(SystemExit, match=f'^git rev-list {head}~1..{head} failed:'):
        check_commits.main([head, ''])


@pytest.mark.parametrize(
    'hooks',
    [
        '[]',
        '[{id: commit-header, language: system, entry: "true"}]',
        2 * '[{id: commit-header, language: pygrep, entry: x}]',
    ],
)
def test_a_hook_declared_otherwise_fails(hooks: str, repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No hook, a hook of another language or two of them: what runs would not be the commit-msg hook."""
    hooks = hooks.replace('][', ', ')
    (repo / '.pre-commit-config.yaml').write_text(f'repos:\n- repo: local\n  hooks: {hooks}\n')
    monkeypatch.setattr(check_commits, 'ROOT', repo)
    commit(repo, b'feat: base')
    head = commit(repo, b'feat: x')
    with pytest.raises(SystemExit, match='must declare the pygrep hook commit-header once'):
        check_commits.main([head, ''])
