"""check_release.py checks a release's git-cliff version and dated CHANGELOG section.

Each test builds a scratch repository (the helper of test_cliff_config.py) holding the three files the script reads,
and calls the script's `main` the way the workflows do. The cliff.toml in the repository is the real one.

`release PYPI_JSON` is the tag run and the rehearsal; `pr BASE` is the pull request check. "Nothing to bump" is not an
error for git-cliff, so the tests assert only whether the script passes, and for a refusal which version it names.
"""

from __future__ import annotations

from email.message import Message
import json
import os
import subprocess
from typing import TYPE_CHECKING
from urllib.error import HTTPError

import pytest

import check_release
from test_cliff_config import ROOT
from test_cliff_config import build_repo

if TYPE_CHECKING:
    from pathlib import Path

INIT = 'src/terminology_semantic_index/__init__.py'


SHAPE = (
    'This release changes something users see.\n\n'
    '**Upgrade impact:** none; no change to your code is needed.\n\n'
    '**Security:** none; this release fixes no known vulnerability.\n'
)


def changelog(version: str) -> str:
    return f'# Changelog\n\n## [{version}] - 2026-01-02\n\n{SHAPE}\n### Fixed\n\n- Something users see.\n'


TABLES = 'src/terminology_semantic_index/tables.py'
PUBLIC = (
    'class Table:\n'
    '    def page(self, start): ...\n'
    '    def put(self, key): ...\n'
    '    def _cache(self, key): ...\n'
    '\n\n'
    'def fetch(request): ...\n'
)
REMOVED: dict[str, str | None] = {TABLES: PUBLIC.replace('    def put(self, key): ...\n', '')}


def make(tmp_path: Path, tag: str | None, *messages: str, version: str = '0.1.1', **files: str | None) -> Path:
    """A repository whose first commit holds the source version, a dated CHANGELOG section and cliff.toml.

    `files` replaces one of the files by its path key (`changelog=`, `cliff=`, `init=`, `tables=`, the public module
    of API, left out by default); None leaves it out."""
    held: dict[str, str | None] = {
        INIT: f"__version__ = '{version}'\n",
        'CHANGELOG.md': changelog(version),
        'cliff.toml': (ROOT / 'cliff.toml').read_text(),
    }
    for key, name in {'changelog': 'CHANGELOG.md', 'cliff': 'cliff.toml', 'init': INIT, 'tables': TABLES}.items():
        if key in files:
            held[name] = files[key]
    return build_repo(tmp_path, tag, *messages, files={n: t for n, t in held.items() if t is not None})


def commit(repo: Path, message: str, files: dict[str, str | None]) -> None:
    """A commit with `message` that writes each file of `files` (None deletes it), at a fixed date."""
    for name, text in files.items():
        if text is None:
            (repo / name).unlink()
        else:
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_text(text)
    stamp = '2026-01-02T00:00:00+00:00'
    env = {
        'PATH': os.environ['PATH'],
        'HOME': str(repo),
        'GIT_CONFIG_GLOBAL': os.devnull,
        'GIT_CONFIG_NOSYSTEM': '1',
        'GIT_AUTHOR_NAME': 'T',
        'GIT_AUTHOR_EMAIL': 't@example.com',
        'GIT_COMMITTER_NAME': 'T',
        'GIT_COMMITTER_EMAIL': 't@example.com',
        'GIT_AUTHOR_DATE': stamp,
        'GIT_COMMITTER_DATE': stamp,
    }
    for args in (['add', '-A'], ['commit', '--allow-empty', '-m', message]):
        subprocess.run(['git', *args], cwd=repo, env=env, check=True, capture_output=True)


def release_commit(repo: Path, version: str, text: str | None = None) -> None:
    """The commit of a release pull request: the version and its CHANGELOG section (or `text` in its place)."""
    commit(
        repo,
        f'chore: release {version}',
        {INIT: f"__version__ = '{version}'\n", 'CHANGELOG.md': text or changelog(version)},
    )


def pypi(tmp_path: Path, *versions: str, document: dict[str, object] | None = None) -> str:
    path = tmp_path / 'pypi.json'
    path.write_text(json.dumps(document if document is not None else {'releases': {v: [] for v in versions}}))
    return str(path)


def run(repo: Path, monkeypatch: pytest.MonkeyPatch, *args: str) -> int:
    monkeypatch.chdir(repo)
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', os.devnull)
    monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')
    for name in [n for n in os.environ if n in ('GIT_DIR', 'GIT_WORK_TREE') or n.startswith('GIT_CLIFF_')]:
        monkeypatch.delenv(name)
    return check_release.main(list(args))


@pytest.mark.parametrize('messages', [('fix: x', 'TAG:v0.1.1'), ('fix: x',)], ids=['tag at HEAD', 'no tag yet'])
def test_a_release_on_git_cliffs_version_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, messages: tuple[str, ...]
) -> None:
    """A check that refuses a correct release, or needs the tag to exist (the rehearsal has none), blocks releases.
    The CHANGELOG text quotes no commit subject: the notes cross-check never compares text."""
    repo = make(tmp_path, 'v0.1.0', *messages)
    assert run(repo, monkeypatch, 'release', pypi(tmp_path, '0.1.0')) == 0


def test_a_tag_whose_commits_need_a_minor_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without ignoring the tag at HEAD git-cliff counts v0.1.1 as released and passes it (a false pass)."""
    repo = make(tmp_path, 'v0.1.0', 'refactor!: x', 'TAG:v0.1.1')
    assert run(repo, monkeypatch, 'release', pypi(tmp_path, '0.1.0')) == 1
    assert 'computes v0.2.0' in capsys.readouterr().err


def test_a_tag_with_nothing_to_release_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """git-cliff prints the last releasing tag and exits 0 when nothing releases; that is not a pass."""
    repo = make(tmp_path, 'v0.1.0', 'test: x', 'TAG:v0.1.1')
    assert run(repo, monkeypatch, 'release', pypi(tmp_path, '0.1.0')) == 1
    assert 'nothing to release' in capsys.readouterr().err


def test_the_first_release_still_needs_a_releasing_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make(tmp_path, None, 'ci: align tooling', 'TAG:v1.0.0', version='1.0.0')
    assert run(repo, monkeypatch, 'release', pypi(tmp_path)) == 1
    assert 'nothing to release' in capsys.readouterr().err


def test_a_rehearsal_with_the_version_already_tagged_prints_and_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """On main after a release nothing is pending: the rehearsal prints git-cliff's next version and checks nothing,
    or every rehearsal between two releases would fail."""
    repo = make(tmp_path, 'v0.1.0', 'fix: a', 'TAG:v0.1.1', 'fix: b')
    assert run(repo, monkeypatch, 'release', pypi(tmp_path, '0.1.0', '0.1.1')) == 0
    assert 'v0.1.2' in capsys.readouterr().out


def test_a_rehearsal_with_a_release_pending_is_checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With no tag for the source version a release is pending, and the rehearsal is the dry run of the tag's check."""
    repo = make(tmp_path, 'v0.1.0', 'refactor!: x')
    assert run(repo, monkeypatch, 'release', pypi(tmp_path, '0.1.0')) == 1


def test_an_unpublished_tag_counts_for_the_version_and_its_commits_are_listed_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """v0.2.0 was tagged, never published, and a fix followed: the next version is v0.2.1, and the notes cross-check
    runs from the last published tag with the unpublished tags ignored, so both commits are one section, and what
    v0.1.0 already published is not in it."""
    repo = make(
        tmp_path,
        'v0.0.9',
        'fix: ancient',
        'TAG:v0.1.0',
        'refactor!: drop x',
        'TAG:v0.2.0',
        'fix: y',
        'TAG:v0.2.1',
        version='0.2.1',
    )
    assert run(repo, monkeypatch, 'release', pypi(tmp_path, '0.0.9', '0.1.0')) == 0
    out = capsys.readouterr().out
    assert 'drop x' in out
    assert ' y' in out
    assert 'ancient' not in out
    assert [line for line in out.splitlines() if line.startswith('## ')] == ['## unreleased']


@pytest.mark.parametrize(('version', 'passes'), [('0.1.1rc1', True), ('0.2.0rc1', False)])
def test_a_release_candidate_is_checked_by_its_release_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str, passes: bool
) -> None:
    """git-cliff never sees an rc tag, so 0.1.1rc1 is right when 0.1.1 is due, and a literal comparison is wrong."""
    repo = make(tmp_path, 'v0.1.0', 'fix: x', version=version)
    assert (run(repo, monkeypatch, 'release', pypi(tmp_path, '0.1.0')) == 0) is passes


@pytest.mark.parametrize('version', ['0.1.1.post1', '0.1.1.dev1', '0.1', 'v0.1.1'])
def test_a_version_outside_the_release_forms_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], version: str
) -> None:
    """Only X.Y.Z and X.Y.Z with a, b or rc release; a looser pattern lets a post or dev version through."""
    repo = make(tmp_path, 'v0.1.0', 'fix: x', version=version)
    assert run(repo, monkeypatch, 'release', pypi(tmp_path, '0.1.0')) == 1
    assert 'not a release version' in capsys.readouterr().err


@pytest.mark.parametrize(
    'text',
    [
        '# Changelog\n',
        f'# Changelog\n\n## [0.1.1]\n\n{SHAPE}',
        f'# Changelog\n\n## [0.1.1] - soon\n\n{SHAPE}',
        f'# Changelog\n\n## [0.1.1] - 2026-19-45\n\n{SHAPE}',
        '# Changelog\n\n## [0.1.1] - 2026-01-02\n',
    ],
    ids=['missing', 'undated', 'date not a date', 'no such date', 'empty'],
)
def test_the_changelog_section_must_exist_be_dated_and_hold_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    """changelog_notes accepts any ` - ...` after the version; the release needs the date, and the notes."""
    repo = make(tmp_path, 'v0.1.0', 'fix: x', changelog=text)
    assert run(repo, monkeypatch, 'release', pypi(tmp_path, '0.1.0')) == 1


def test_a_missing_cliff_toml_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """git-cliff falls back to its default rules without the file, which differ from the file's."""
    repo = make(tmp_path, 'v0.1.0', 'fix: x', cliff=None)
    assert run(repo, monkeypatch, 'release', pypi(tmp_path, '0.1.0')) == 1


def test_a_pull_request_that_keeps_the_version_checks_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An ordinary pull request has no CHANGELOG section for its version and may lack the files: it must not fail."""
    repo = make(tmp_path, 'v0.1.0', 'test: x', changelog=None, cliff=None)
    assert run(repo, monkeypatch, 'pr', 'HEAD') == 0


def test_the_setup_pr_moves_the_version_without_becoming_a_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = build_repo(
        tmp_path,
        None,
        files={
            INIT: '__version__ = version("terminology-semantic-index")\n',
            'pyproject.toml': '[project]\nversion = "0.1.0"\n',
        },
    )
    commit(repo, 'ci: align setup', {INIT: "__version__ = '0.1.0'\n"})
    assert run(repo, monkeypatch, 'pr', 'HEAD^1') == 0
    assert 'not a release pull request' in capsys.readouterr().out


@pytest.mark.parametrize(
    ('message', 'passes'),
    [('fix: x', True), ('refactor!: x', False), ('test: x', False)],
)
def test_a_release_pull_request_is_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, message: str, passes: bool
) -> None:
    """The pull request that sets 0.1.1 is checked against git-cliff's version for the commits it brings."""
    repo = make(tmp_path, 'v0.1.0', message, version='0.1.0')
    release_commit(repo, '0.1.1')
    assert (run(repo, monkeypatch, 'pr', 'HEAD~1') == 0) is passes


def test_a_release_pull_request_without_its_changelog_section_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A version bump with no dated CHANGELOG section would fail the release run: it fails the pull request."""
    repo = make(tmp_path, 'v0.1.0', 'fix: x', version='0.1.0')
    release_commit(repo, '0.1.1', '# Changelog\n')
    assert run(repo, monkeypatch, 'pr', 'HEAD~1') == 1


def test_a_release_pull_request_whose_section_lacks_the_shape_fails_with_the_line_to_add(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The release PR stops on a section without an Upgrade impact line, saying so, and without the hint that
    belongs to a missing section (the section is there)."""
    repo = make(tmp_path, 'v0.1.0', 'fix: x', version='0.1.0')
    release_commit(repo, '0.1.1', '# Changelog\n\n## [0.1.1] - 2026-01-02\n\nA summary.\n\n**Security:** none.\n')
    assert run(repo, monkeypatch, 'pr', 'HEAD~1') == 1
    error = capsys.readouterr().err
    assert '"**Upgrade impact:**"' in error
    assert 'write the notes of the release under' not in error


def test_a_missing_section_still_says_where_to_write_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make(tmp_path, 'v0.1.0', 'fix: x', version='0.1.0')
    release_commit(repo, '0.1.1', '# Changelog\n')
    assert run(repo, monkeypatch, 'pr', 'HEAD~1') == 1
    assert 'write the notes of the release under "## [0.1.1] - YYYY-MM-DD"' in capsys.readouterr().err


@pytest.mark.parametrize(
    'messages',
    [('fix: a', 'TAG:v0.1.1', 'fix: b'), ('PRD: a', 'TAG:v0.1.1', 'test: b')],
    ids=['commits after the tag', 'nothing releases'],
)
def test_a_release_pull_request_cannot_reuse_a_tagged_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], messages: tuple[str, ...]
) -> None:
    """A version that exists as a tag on another commit is burnt: ignoring that tag, or accepting git-cliff's
    "nothing to bump" answer (the tag itself), would pass a reused version."""
    version = '0.1.1' if messages[0] == 'fix: a' else '0.1.0'
    repo = make(tmp_path, 'v0.1.0', *messages, version='0.0.9')
    release_commit(repo, version)
    assert run(repo, monkeypatch, 'pr', 'HEAD~1') == 1
    assert 'already exists' in capsys.readouterr().err


@pytest.mark.parametrize('version', ['0.1.0rc1', '0.1.0a1', '0.1.0b1'])
@pytest.mark.parametrize('mode', ['release', 'pr'])
def test_a_pre_release_of_a_final_version_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], mode: str, version: str
) -> None:
    """With nothing to release since v0.1.0 git-cliff answers v0.1.0, which is the release part of 0.1.0rc1: it must
    not pass, or 0.1.0rc1 is published after 0.1.0."""
    if mode == 'release':
        repo = make(tmp_path, 'v0.1.0', 'test: x', version=version)
        assert run(repo, monkeypatch, 'release', pypi(tmp_path, '0.1.0')) == 1
    else:
        repo = make(tmp_path, 'v0.1.0', 'test: x', version='0.0.9')
        release_commit(repo, version)
        assert run(repo, monkeypatch, 'pr', 'HEAD~1') == 1
    assert 'nothing to release' in capsys.readouterr().err


def test_a_pre_release_of_an_older_final_version_fails_on_the_history_of_a_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shape of this repository: v0.1.0, free prose, v0.1.1. git-cliff answers v0.1.0 (the last tag that releases
    anything), so 0.1.0rc5 would pass by its release part."""
    repo = make(tmp_path, 'v0.1.0', 'PRD: a', 'TAG:v0.1.1', version='0.1.0rc5')
    assert run(repo, monkeypatch, 'release', pypi(tmp_path, '0.1.0', '0.1.1')) == 1


def test_a_version_already_on_pypi_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """PyPI never takes a version twice, and the JSON the workflow fetches says which exist."""
    repo = make(tmp_path, 'v0.1.0', 'fix: x')
    assert run(repo, monkeypatch, 'release', pypi(tmp_path, '0.1.0', '0.1.1')) == 1
    assert 'already on PyPI' in capsys.readouterr().err


def test_a_rehearsal_with_nothing_to_release_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """On main after v0.1.1 with only free prose since, git-cliff's answer is v0.1.0, the last releasing tag: printing
    it as the next version would tell the owner to release a version that exists."""
    repo = make(tmp_path, 'v0.1.0', 'PRD: a', 'TAG:v0.1.1', 'test: b')
    assert run(repo, monkeypatch, 'release', pypi(tmp_path, '0.1.0', '0.1.1')) == 0
    out = capsys.readouterr().out
    assert 'nothing releases yet' in out
    assert 'next version' not in out


def test_a_successful_response_without_a_releases_object_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make(tmp_path, 'v0.1.0', 'fix: x')
    assert run(repo, monkeypatch, 'release', pypi(tmp_path, document={})) == 1
    assert 'missing its releases object' in capsys.readouterr().err


@pytest.mark.parametrize(('status', 'result'), [(404, 0), (403, 1), (503, 1)])
def test_first_release_accepts_only_pypis_not_found_response_as_empty_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    status: int,
    result: int,
) -> None:
    repo = make(tmp_path, None, 'feat: first capability', 'TAG:v1.0.0', version='1.0.0')

    def respond(url: str, *, timeout: int) -> None:
        assert url == 'https://pypi.org/pypi/terminology-semantic-index/json'
        assert timeout > 0
        raise HTTPError(url, status, 'fixture', hdrs=Message(), fp=None)

    monkeypatch.setattr(check_release, 'urlopen', respond)
    assert run(repo, monkeypatch, 'release') == result
    output = capsys.readouterr()
    if result == 0:
        assert 'first capability' in output.out
    else:
        assert f'HTTP Error {status}' in output.err


def test_control_characters_of_a_commit_subject_are_not_printed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The list goes to the step summary: control characters in a subject (ESC, CR) must not reach the log."""
    repo = make(tmp_path, 'v0.1.0', 'fix: a\x1bb')
    assert run(repo, monkeypatch, 'release', pypi(tmp_path, '0.1.0')) == 0
    out = capsys.readouterr().out
    assert '\x1b' not in out
    assert 'a?b' in out


@pytest.mark.parametrize('where', ['head', 'base'])
def test_a_pull_request_with_an_unreadable_version_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], where: str
) -> None:
    """A missing `__version__ = '...'` line must not read as "the version did not change"."""
    if where == 'head':
        repo = make(tmp_path, 'v0.1.0', 'fix: x', init='x = 1\n')
        assert run(repo, monkeypatch, 'pr', 'HEAD') == 1
    else:
        repo = make(tmp_path, 'v0.1.0', 'fix: x', init='x = 1\n')
        release_commit(repo, '0.1.1')
        assert run(repo, monkeypatch, 'pr', 'HEAD~1') == 1
    assert 'cannot read' in capsys.readouterr().err


def tag_head(repo: Path, tag: str) -> None:
    subprocess.run(['git', 'tag', tag], cwd=repo, check=True, capture_output=True)


@pytest.mark.parametrize('mode', ['pr', 'release, tag at HEAD'])
def test_a_patch_release_with_an_unmarked_break_of_the_public_api_fails_naming_the_minor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], mode: str
) -> None:
    """A public method removed in a `fix:` commit makes git-cliff compute the patch 0.9.8. The release must stop
    and name 0.10.0 (a string comparison of versions finds 0.9.8 above it). On the tag run the tag v0.9.8 at HEAD is
    ignored, or HEAD is compared with itself and no break is seen."""
    if mode == 'pr':
        repo = make(tmp_path, 'v0.9.7', version='0.9.7', tables=PUBLIC)
        commit(repo, 'fix: drop Table.put', REMOVED)
        release_commit(repo, '0.9.8')
        assert run(repo, monkeypatch, 'pr', 'HEAD~2') == 1
    else:
        repo = make(tmp_path, 'v0.9.7', version='0.9.8', tables=PUBLIC)
        commit(repo, 'fix: drop Table.put', REMOVED)
        tag_head(repo, 'v0.9.8')
        assert run(repo, monkeypatch, 'release', pypi(tmp_path, '0.9.7')) == 1
    error = capsys.readouterr().err
    assert '0.10.0' in error
    assert 'BREAKING CHANGE:' in error


def test_a_minor_release_with_an_unmarked_break_after_1_0_fails_naming_the_major(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """From 1.0 a break needs the next major: a `feat:` that also removes a public method makes git-cliff compute
    1.1.0, and the 0.x rule (the next minor) would pass it."""
    repo = make(tmp_path, 'v1.0.0', version='1.0.0', tables=PUBLIC)
    commit(repo, 'feat: add Table.count in place of Table.put', REMOVED)
    release_commit(repo, '1.1.0')
    assert run(repo, monkeypatch, 'pr', 'HEAD~2') == 1
    assert '2.0.0' in capsys.readouterr().err


def test_a_marked_break_with_the_minor_bump_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The fix the refusal names must pass: a rule that needs more than the next minor at 0.x (the next major, or
    a refusal of any break) blocks every correct release after a break. It passes today; it guards over-refusal."""
    repo = make(tmp_path, 'v0.9.7', version='0.9.7', tables=PUBLIC)
    commit(repo, 'fix!: drop Table.put', REMOVED)
    release_commit(repo, '0.10.0')
    assert run(repo, monkeypatch, 'pr', 'HEAD~2') == 0


def test_the_break_is_measured_from_the_newest_tag_by_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """After 0.10.0 the text order of the tags puts v0.9.7 last: a break after v0.10.0 would be measured from v0.9.7,
    need only 0.10.0, and a patch 0.10.1 would pass."""
    repo = make(tmp_path, 'v0.9.7', version='0.9.7', tables=PUBLIC)
    release_commit(repo, '0.10.0')
    tag_head(repo, 'v0.10.0')
    commit(repo, 'fix: drop Table.put', REMOVED)
    release_commit(repo, '0.10.1')
    assert run(repo, monkeypatch, 'pr', 'HEAD~1') == 1
    assert '0.11.0' in capsys.readouterr().err


def test_a_pre_release_tag_in_the_history_is_not_a_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The history holds rc tags (v0.1.0rc1 and others): read as a final release, one would be the base of the
    API-break rule and of the notes, or fail to parse as a version and stop every release."""
    repo = make(tmp_path, 'v0.9.1', 'fix: x', 'TAG:v0.10.0rc1', 'fix: y', version='0.9.2')
    assert run(repo, monkeypatch, 'release', pypi(tmp_path, '0.9.1', '0.10.0rc1')) == 0
