"""A break of the public API in BASE..HEAD fails unless a commit of the range declares it.

Scratch repositories model the public package version and use a synthetic module to exercise other forms of breakage.
"""

from __future__ import annotations

from collections.abc import Mapping
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

import check_api

PACKAGE = 'src/terminology_semantic_index'
INIT = f'{PACKAGE}/__init__.py'
PUBLIC = "__all__ = ['__version__']\n__version__ = '0.1.0'\n"
MODULE = f'{PACKAGE}/public.py'
PRIVATE = f'{PACKAGE}/_private.py'
EXTRA = f'{PACKAGE}/extra.py'
MEMBERS = (
    'class Example:\n'
    '    def read(self, key): ...\n'
    '    def reset(self): ...\n'
    '    def _helper(self): ...\n'
    '\n\n'
    'def transform(value): ...\n'
)
KEYWORD_ONLY = {MODULE: MEMBERS.replace('read(self, key)', 'read(self, *, key)')}
REMOVED = {INIT: '"""The package."""\n'}


def git(repo: Path, *args: str) -> str:
    return subprocess.run(['git', *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()


def commit(repo: Path, message: str, files: Mapping[str, str | None]) -> None:
    """A file without contents is deleted."""
    for name, contents in files.items():
        path = repo / name
        if contents is None:
            path.unlink()
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding='utf-8')
    git(repo, 'add', '-A')
    git(repo, 'commit', '-qm', message)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', os.devnull)
    monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')
    for name in ('GIT_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE', 'GITHUB_EVENT_NAME', 'PR_TITLE'):
        monkeypatch.delenv(name, raising=False)
    for role in ('AUTHOR', 'COMMITTER'):
        monkeypatch.setenv(f'GIT_{role}_NAME', 'Fixture')
        monkeypatch.setenv(f'GIT_{role}_EMAIL', 'fixture@example.invalid')
        monkeypatch.setenv(f'GIT_{role}_DATE', '2026-01-01T00:00:00+00:00')
    git(tmp_path, 'init', '-qb', 'main')
    commit(tmp_path, 'chore: start', {INIT: PUBLIC, MODULE: MEMBERS, PRIVATE: 'def helper(value): ...\n'})
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize('base', ['HEAD~1', '', '0' * 40], ids=['base', 'no base', 'base not in the clone'])
def test_an_undeclared_break_fails_naming_each_break_and_the_fix(
    repo: Path, capsys: pytest.CaptureFixture[str], base: str
) -> None:
    """Each break gets its own line, free of ANSI escapes. An unavailable base falls back to HEAD~1."""
    changed = KEYWORD_ONLY[MODULE].replace('    def reset(self): ...\n', '')
    commit(repo, 'fix: change public methods', {MODULE: changed})
    assert check_api.main(['HEAD', *([base] if base else [])]) == 1
    error = capsys.readouterr().err
    named = [('Example.read' in line, 'Example.reset' in line) for line in error.splitlines()]
    assert named.count((True, False)) == 1
    assert named.count((False, True)) == 1
    assert 'fix!:' in error
    assert 'BREAKING CHANGE:' in error
    assert not re.search(r'\[[0-9;]*m', error)  # an escape sequence, with or without its ESC


@pytest.mark.parametrize(
    'message',
    [
        'fix!: remove the public version',
        'fix(package)!: remove the public version',
        'fix: remove the public version\n\nBREAKING CHANGE: read distribution metadata',
        'fix: remove the public version\n\nBREAKING-CHANGE: read distribution metadata',
        'fix: remove the public version\n\nRefs: #1\nBREAKING CHANGE: use metadata\nCo-Authored-By: a',
        'fix: remove the public version\n\nRefs #12\nBREAKING CHANGE: use metadata',
        'fix: remove the public version\n\nRefs: a long value\nwrapped on\nBREAKING CHANGE: use metadata',
        'fix: remove the public version\n\nWhy it changes.\n\nBREAKING CHANGE: use metadata',
    ],
    ids=[
        'bang',
        'bang after a scope',
        'footer',
        'hyphenated footer',
        'footer among trailers',
        'footer after a Token #value line',
        'footer after a wrapped value',
        'footer after a prose paragraph',
    ],
)
def test_a_declared_break_passes(repo: Path, message: str) -> None:
    """The declaration git-cliff reads allows the intentional removal of the package version API."""
    commit(repo, message, REMOVED)
    assert check_api.main(['HEAD', 'HEAD~1']) == 0


@pytest.mark.parametrize(
    'message',
    [
        'fix: change a public method\n\nThis is no BREAKING CHANGE: for callers, we hope.',
        'fix: change a public method\n\nWe drop the old form.\nBREAKING CHANGE: pass key by keyword',
        'fix: change a public method\nBREAKING CHANGE: pass key by keyword',
    ],
    ids=['inside a sentence', 'a line after prose', 'no blank line after the header'],
)
def test_breaking_change_outside_a_footer_is_no_declaration(repo: Path, message: str) -> None:
    """git-cliff reads only a footer, a paragraph after the header's blank line that opens with a `Token: value` line
    (seen with git-cliff 2.14.2), so a message that has the words elsewhere, even at the start of a line, leaves the
    version a patch: a search of the lines would pass it."""
    commit(repo, message, KEYWORD_ONLY)
    assert check_api.main(['HEAD', 'HEAD~1']) == 1


@pytest.mark.parametrize(
    'files',
    [
        {INIT: PUBLIC.replace('0.1.0', '0.1.1')},
        {MODULE: MEMBERS.replace('    def _helper(self): ...\n', '')},
        {PRIVATE: 'def helper(*, value): ...\n'},
        {MODULE: MEMBERS + '\n\ndef count(values): ...\n', EXTRA: 'def more(x): ...\n'},
    ],
    ids=['release version bumped', 'private method removed', 'private module changed', 'public names added'],
)
def test_a_change_that_breaks_no_public_name_passes(repo: Path, files: dict[str, str]) -> None:
    """A release version bump, changes to private names, and API additions need no breaking declaration."""
    commit(repo, 'fix: x', files)
    assert check_api.main(['HEAD', 'HEAD~1']) == 0


def test_the_break_is_read_from_the_commits_not_the_working_tree(repo: Path) -> None:
    """A break committed and then undone in the working tree is still in HEAD: reading the files misses it."""
    commit(repo, 'fix: remove the public version', REMOVED)
    (repo / INIT).write_text(PUBLIC, encoding='utf-8')
    assert check_api.main(['HEAD', 'HEAD~1']) == 1


def test_a_break_declared_by_an_earlier_commit_of_the_range_passes(repo: Path) -> None:
    """A reviewed pull request often adds `fix: address review` after its `fix!:` commit: a check that reads only the
    newest commit's header refuses the correctly marked change."""
    commit(repo, 'fix!: remove the public version', REMOVED)
    commit(repo, 'fix: address review', {EXTRA: 'def more(x): ...\n'})
    assert check_api.main(['HEAD', 'HEAD~2']) == 0


def test_a_pull_request_behind_its_base_is_compared_from_where_it_forked(repo: Path) -> None:
    """The base gained a public name after the branch forked: comparing the base's tip with the head reports the name
    as removed, and tells the author to declare a break the change never made."""
    commit(repo, 'feat: add count', {MODULE: MEMBERS + '\n\ndef count(values): ...\n'})
    base = git(repo, 'rev-parse', 'HEAD')
    git(repo, 'switch', '-qc', 'topic', 'HEAD~1')
    commit(repo, 'fix: x', {EXTRA: 'def more(x): ...\n'})
    assert check_api.main(['HEAD', base]) == 0


def test_the_script_refuses_an_undeclared_removal_of_the_exported_version(repo: Path) -> None:
    """The build metadata version is explicitly public despite its leading underscores."""
    commit(repo, 'fix: remove the public version', REMOVED)
    script = Path(check_api.__file__)
    run = subprocess.run([sys.executable, script, 'HEAD', 'HEAD~1'], cwd=repo, capture_output=True, check=False)
    assert run.returncode == 1
    assert b'__version__' in run.stderr


@pytest.mark.parametrize(
    ('event', 'title', 'footer', 'error'),
    [
        ('pull_request', 'fix: remove the public version', True, 'the pull request title must declare'),
        ('pull_request', 'fix(package)!: remove the public version', True, ''),
        ('pull_request', 'fix!: remove the public version', False, 'no commit declares it'),
        ('push', 'fix: remove the public version', True, ''),
    ],
    ids=['nonbreaking title', 'breaking title and footer', 'breaking title without declaration', 'push'],
)
def test_the_script_requires_a_breaking_squash_title_as_well_as_a_commit_declaration(
    repo: Path, event: str, title: str, footer: bool, error: str
) -> None:
    """The squash commit has an empty body, so its title must declare the break even if a contributor footer does."""
    message = 'fix: remove the public version'
    if footer:
        message += '\n\nBREAKING CHANGE: read distribution metadata'
    commit(repo, message, REMOVED)
    run = subprocess.run(
        [sys.executable, check_api.__file__, 'HEAD', 'HEAD~1'],
        cwd=repo,
        env=os.environ | {'GITHUB_EVENT_NAME': event, 'PR_TITLE': title},
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == int(bool(error))
    if error:
        assert '__version__' in run.stderr
        assert error in run.stderr
    else:
        assert not run.stderr


PRIVATE_MEMBERS = f'{PACKAGE}/_members.py'
PRIVATE_FUNCTION = f'{PACKAGE}/_function.py'
EXAMPLE = MEMBERS.partition('\n\n\n')[0] + '\n'
MOVED = {
    MODULE: "from ._function import transform\nfrom ._members import Example\n\n__all__ = ['Example', 'transform']\n",
    PRIVATE_MEMBERS: EXAMPLE,
    PRIVATE_FUNCTION: 'def transform(value): ...\n',
}


@pytest.mark.parametrize(
    ('head', 'status'),
    [
        ({**MOVED, PRIVATE_MEMBERS: EXAMPLE.replace('    def reset(self): ...\n', '')}, 1),
        ({**MOVED, PRIVATE_FUNCTION: 'def transform(value, *, extra): ...\n'}, 1),
        (MOVED, 0),
    ],
    ids=['class moved and broken', 'function moved and broken', 'both moved unchanged'],
)
def test_an_object_that_moves_to_a_private_module_is_compared_with_what_it_was(
    repo: Path, head: dict[str, str], status: int
) -> None:
    """A public class or function re-exported from its old place must be compared even after moving privately."""
    commit(repo, 'fix: x', head)
    assert check_api.main(['HEAD', 'HEAD~1']) == status


def test_a_name_that_named_another_librarys_object_is_left_to_griffe(repo: Path) -> None:
    """A public name that offered another library's class, which griffe cannot load, and now names one of ours has no
    old object to compare with: following its alias raised `AliasResolutionError`, so the check crashed instead of
    answering."""
    public = (
        "from json import JSONDecoder as Example\n\n__all__ = ['Example', 'transform']\n\n\ndef transform(value): ...\n"
    )
    commit(repo, 'feat: export an external name', {MODULE: public})
    commit(repo, 'fix: x', MOVED)
    assert check_api.main(['HEAD', 'HEAD~1']) == 0


PAGE = 'docs/adopting.md'


def page(*rows: str) -> str:
    """The adoption page with a table of the modules that a user may import."""
    table = '\n'.join(['| Module | For |', '| --- | --- |', *rows])
    return f'# Adopt\n\n**Modules that you can import,** all of them:\n\n{table}\n\nEverything else is internal.\n'


ONLY_PUBLIC = page('| `public`, `other` | Anything `else` |')
ONLY_EXAMPLE = page('| `public` | Only `Example` and `other` |')
WITHOUT_TRANSFORM = MEMBERS.replace('def transform(value): ...\n', '')
INNER = f'{PACKAGE}/inner.py'
FROM_INNER = "from .inner import Example, transform\n\n__all__ = ['Example', 'transform']\n"
BASE = 'class Base:\n    def other(self, x): ...\n'
DERIVED = 'from .inner import Base\n\n\nclass Example(Base):\n    def read(self, key): ...\n'
OVERRIDDEN = DERIVED + '    def other(self, x): ...\n'
THROUGH = {MODULE: "from .extra import more\n\n__all__ = ['more']\n", EXTRA: 'def more(x): ...\n'}


@pytest.mark.parametrize(
    ('before', 'after', 'breaks'),
    [
        ({PAGE: ONLY_PUBLIC, EXTRA: 'def more(x): ...\n'}, {EXTRA: 'def more(): ...\n'}, False),
        ({PAGE: ONLY_PUBLIC}, {MODULE: WITHOUT_TRANSFORM}, True),
        ({PAGE: ONLY_EXAMPLE}, {MODULE: WITHOUT_TRANSFORM}, False),
        ({PAGE: ONLY_EXAMPLE}, KEYWORD_ONLY, True),
        ({PAGE: ONLY_PUBLIC}, {PAGE: page('| `other` | Anything |'), MODULE: WITHOUT_TRANSFORM}, True),
        ({PAGE: ONLY_PUBLIC, **THROUGH}, {EXTRA: 'def more(): ...\n'}, True),
        ({PAGE: ONLY_PUBLIC}, REMOVED, True),
        ({PAGE: ONLY_EXAMPLE}, {MODULE: None}, True),
        ({PAGE: ONLY_PUBLIC}, {MODULE: FROM_INNER, INNER: MEMBERS.replace('(value)', '(value, extra)')}, True),
        ({PAGE: ONLY_EXAMPLE}, {MODULE: FROM_INNER, INNER: KEYWORD_ONLY[MODULE]}, True),
        ({PAGE: ONLY_PUBLIC}, {MODULE: FROM_INNER, INNER: MEMBERS}, False),
        ({PAGE: ONLY_EXAMPLE, MODULE: DERIVED, INNER: BASE}, {INNER: BASE.replace(', x', '')}, True),
        ({PAGE: ONLY_EXAMPLE, MODULE: OVERRIDDEN, INNER: BASE}, {INNER: BASE.replace(', x', '')}, False),
    ],
    ids=[
        'module that is not listed',
        'listed module',
        'name that is not listed',
        'listed name',
        'module that leaves the list with the break',
        'object of an internal module under a listed name',
        'version of the package',
        'module of a listed name that is deleted',
        'function that moves to an internal module and breaks',
        'listed class that moves to an internal module and breaks',
        'both moved unchanged',
        'method that a listed class has from an internal one',
        'method of an internal class that the listed one replaces',
    ],
)
def test_only_what_the_adoption_page_lists_is_public(
    repo: Path, before: Mapping[str, str | None], after: Mapping[str, str | None], breaks: bool
) -> None:
    commit(repo, 'chore: list the modules', before)
    commit(repo, 'fix: x', after)

    assert check_api.main(['HEAD', 'HEAD~1']) == int(breaks)
