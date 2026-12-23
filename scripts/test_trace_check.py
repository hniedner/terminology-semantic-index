"""The trace check passes when every enforced requirement is named by a test and fails on every kind of break, with one
line per finding."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).with_name('trace_check.py')

PRD = """\
### 4.1 Search (F)

#### PRD-F1

A search, wrapped
onto a second line.

Its second paragraph.

- **Reason:** Why, wrapped
  onto a second line.
- **Priority:** must

#### PRD-F2

Another.

- **Reason:** Why.
- **Priority:** should

### 4.2 Later (L)

#### PRD-L1

Later.

- **Reason:** Why.
- **Priority:** later
"""

VALID = '\n\nText.\n\n- **Reason:** Why.\n- **Priority:** must\n\n'

NAMED = {'test_f.py': '"""PRD-F1 and SPEC-F2.3."""\n'}


def write_files(directory: Path, files: dict[str, str]) -> None:
    """Make ``directory`` and write each file into it, a name with a slash into its subdirectory."""
    directory.mkdir(exist_ok=True)
    for name, text in files.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')


def run(
    tmp_path: Path,
    tests: dict[str, str] | None = None,
    prd: str | bytes | None = PRD,
    enforce: tuple[str, ...] | None = ('F',),
) -> subprocess.CompletedProcess[str]:
    tests_path = tmp_path / 'tests'
    write_files(tests_path, NAMED if tests is None else tests)
    others_path = tmp_path / 'others'  # the --xfail-dirs entry; a test may have written files into it
    others_path.mkdir(exist_ok=True)
    prd_path = tmp_path / 'PRD.md'
    if isinstance(prd, bytes):
        prd_path.write_bytes(prd)
    elif prd is not None:
        prd_path.write_text(prd, encoding='utf-8')
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            '--prd',
            str(prd_path),
            '--tests',
            str(tests_path),
            '--xfail-dirs',
            str(others_path),
            *([] if enforce is None else ['--enforce', *enforce]),
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_a_complete_trace_passes_and_counts(tmp_path: Path) -> None:
    """A test names a requirement by its id or by a `SPEC-X1.n` marker; a later requirement needs no test."""
    result = run(tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ''
    summary = 'trace check: 3 requirements (1 must, 1 should, 1 later), 2 enforced, each named by a test\n'
    assert result.stdout == summary


def test_an_enforced_requirement_no_test_names_fails(tmp_path: Path) -> None:
    """A behaviour no test names must not pass the gate. A marker of another requirement (F12), an id glued to a word
    (`xPRD-F1`, `PRD-F1a`) and a marker without its number (`SPEC-F1`) do not name F1."""
    tests = {'test_a.py': '# SPEC-F12.1, PRD-F21\n', 'sub/test_b.py': '# SPEC-F2.01 xPRD-F1 PRD-F1a SPEC-F1\n'}
    result = run(tmp_path, tests=tests)
    assert result.returncode == 1
    assert result.stdout == ''
    assert result.stderr == (
        'PRD-F1 is named by no test\n'
        'test_a.py names PRD-F12, which does not exist\n'
        'test_a.py names PRD-F21, which does not exist\n'
    )


def test_only_an_enforced_requirement_needs_a_test(tmp_path: Path) -> None:
    result = run(tmp_path, tests={}, enforce=('PRD-F2',))
    assert result.returncode == 1
    assert result.stderr == 'PRD-F2 is named by no test\n'


def test_a_later_requirement_needs_no_test_even_when_enforced(tmp_path: Path) -> None:
    result = run(tmp_path, enforce=('F', 'L'))
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    'body',
    [
        '\n\nText.\n\n- **Reason:** Why.\n- **Priority:** Must\n\n',
        '\n\nText.\n\n- **Reason:** Why.\n\n',
        '\n\nText.\n\n- **Priority:** must\n\n',
        '\n\n- **Reason:** Why.\n- **Priority:** must\n\n',
        '\n\nText.\n\n- **Reason:**\n- **Priority:** must\n\n',
        '\n\nText.\n\n- **Reason:** Why.\n- **Priority:** must\n\nMore.\n\n',
        '\n\nText.\n\n- **Reason:** Why,\nunindented.\n- **Priority:** must\n\n',
        '\n\nText.\n\n- **Reason:** A.\n- **Reason:** B.\n- **Priority:** must\n\n',
        '\n\nText.\n\n- **Priority:** must\n- **Reason:** Why.\n- **Priority:** must\n\n',
    ],
)
def test_drifted_requirement_section_fails(tmp_path: Path, body: str) -> None:
    result = run(tmp_path, prd='#### PRD-F3' + body + PRD)
    assert result.returncode == 1
    assert result.stderr == 'PRD.md:1 is not a requirement section of the expected shape\n'


@pytest.mark.parametrize(
    'heading', ['### PRD-F3', '#### PRD-f3', '#### PRD-F3: a title', '   #### PRD-F3', '### More on PRD-F3']
)
def test_drifted_requirement_heading_fails(tmp_path: Path, heading: str) -> None:
    result = run(tmp_path, prd=PRD + '\n' + heading + VALID)
    assert result.returncode == 1
    assert result.stderr == f'PRD.md:{PRD.count("\n") + 2} is not a requirement heading of the expected shape\n'


@pytest.mark.parametrize('row', ['| PRD-F3 | Text. | Why. | must |', '| **[PRD-F3](#prd-f3)** | Text. | Why. | must |'])
def test_requirement_in_table_form_fails(tmp_path: Path, row: str) -> None:
    result = run(tmp_path, prd=row + '\n\n' + PRD)
    assert result.returncode == 1
    assert result.stderr == 'PRD.md:1 is a requirement row, not a section\n'


@pytest.mark.parametrize(
    'line', ['- PRD-F3: Text.', '* **PRD-F3** Text.', '1. PRD-F3 Text.', '**PRD-F3** Text.', '  - [PRD-F3](#x) Text.']
)
def test_requirement_written_as_a_list_item_or_in_bold_fails(tmp_path: Path, line: str) -> None:
    """A requirement written as neither a heading nor a table row would never be read, so no test would need it."""
    result = run(tmp_path, prd=line + '\n\n' + PRD)
    assert result.returncode == 1
    assert result.stderr == 'PRD.md:1 starts with a requirement id as a list item or in bold, not as a heading\n'


def test_prose_naming_requirements_in_the_prd_is_not_a_requirement(tmp_path: Path) -> None:
    result = run(tmp_path, prd="PRD-F1's set, `a|b` included.\n\n" + PRD)
    assert result.returncode == 0, result.stderr


def test_trailing_spaces_on_a_line_are_ignored(tmp_path: Path) -> None:
    result = run(tmp_path, prd=PRD.replace('** must\n', '** must   \n'))
    assert result.returncode == 0, result.stderr


def test_multi_digit_ids_trace(tmp_path: Path) -> None:
    result = run(tmp_path, tests={'test_f.py': '# PRD-F1 PRD-F2 SPEC-F12.4\n'}, prd=PRD + '\n#### PRD-F12' + VALID)
    assert result.returncode == 0, result.stderr


def test_duplicate_requirement_id_fails(tmp_path: Path) -> None:
    result = run(tmp_path, prd=PRD + '\n#### PRD-F1' + VALID)
    assert result.returncode == 1
    assert result.stderr == 'PRD-F1 is defined 2 times in the PRD\n'


def test_no_requirement_fails(tmp_path: Path) -> None:
    result = run(tmp_path, tests={}, prd='# A PRD with no requirement\n', enforce=())
    assert result.returncode == 1
    assert result.stderr == 'the PRD holds no requirement\n'


def test_missing_prd_is_a_usage_error(tmp_path: Path) -> None:
    result = run(tmp_path, prd=None)
    assert result.returncode == 2
    assert 'cannot read the input' in result.stderr


def test_undecodable_input_is_a_usage_error(tmp_path: Path) -> None:
    result = run(tmp_path, prd=b'#### PRD-F1\n\n\xff\n')
    assert result.returncode == 2
    assert 'cannot read the input' in result.stderr
    assert 'utf-8' in result.stderr


def test_missing_tests_directory_is_a_usage_error(tmp_path: Path) -> None:
    (tmp_path / 'PRD.md').write_text(PRD, encoding='utf-8')
    result = subprocess.run(
        [sys.executable, str(SCRIPT), '--prd', str(tmp_path / 'PRD.md'), '--tests', str(tmp_path / 'none')],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert 'is not a directory' in result.stderr


@pytest.mark.skipif(not hasattr(os, 'geteuid') or os.geteuid() == 0, reason='root reads any directory')
def test_unreadable_test_file_is_a_usage_error(tmp_path: Path) -> None:
    write_files(tmp_path / 'tests', NAMED)
    (tmp_path / 'PRD.md').write_text(PRD, encoding='utf-8')
    unreadable = tmp_path / 'tests' / 'test_f.py'
    unreadable.chmod(0)
    try:
        result = subprocess.run(
            [sys.executable, str(SCRIPT), '--prd', str(tmp_path / 'PRD.md'), '--tests', str(tmp_path / 'tests')],
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        unreadable.chmod(0o644)
    assert result.returncode == 2
    assert 'cannot read the input' in result.stderr


def test_an_xfail_outside_the_tests_directory_is_checked(tmp_path: Path) -> None:
    """Only xfails are checked in supplemental directories; the requirement ids they name do not count."""
    write_files(tmp_path / 'others', {'test_x.py': '@pytest.mark.xfail\ndef f(): ...\n', 'sub/y.py': 'z = "PRD-F9"\n'})
    result = run(tmp_path)
    assert result.returncode == 1
    where = (tmp_path / 'others' / 'test_x.py').as_posix()
    assert result.stderr == f'{where}:1 xfail is not called; write xfail(reason=..., strict=True, raises=...)\n'


def test_the_scripts_are_scanned_by_default(tmp_path: Path) -> None:
    """CI and the pre-commit hook pass no --xfail-dirs: an emptied default would scan nothing there."""
    write_files(tmp_path / 'tests', {})
    (tmp_path / 'PRD.md').write_text(PRD, encoding='utf-8')
    write_files(tmp_path / 'scripts', {'test_x.py': '@pytest.mark.xfail\ndef f(): ...\n'})
    paths = [f'--{name}={tmp_path / where}' for name, where in (('prd', 'PRD.md'), ('tests', 'tests'))]
    result = subprocess.run(
        [sys.executable, str(SCRIPT), *paths, '--enforce'], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert result.returncode == 1
    assert (
        result.stderr == 'scripts/test_x.py:1 xfail is not called; write xfail(reason=..., strict=True, raises=...)\n'
    )


GOOD = 'reason="PRD-F1, issue #47", strict=True, raises=ValueError'


@pytest.mark.parametrize(
    ('source', 'finding'),
    [
        ('@pytest.mark.xfail(reason="#7", raises=ValueError)\ndef f(): ...\n', 'xfail is not strict'),
        ('@pytest.mark.xfail(reason="#7", strict=False, raises=ValueError)\ndef f(): ...\n', 'xfail is not strict'),
        ('@pytest.mark.xfail(reason="#7", strict=True)\ndef f(): ...\n', 'xfail names no expected exception (raises=)'),
        (
            '@pytest.mark.xfail(reason="#7", strict=True, raises=None)\ndef f(): ...\n',
            'xfail names no expected exception (raises=)',
        ),
        (
            '@pytest.mark.xfail(reason="PRD-F1", strict=True, raises=ValueError)\ndef f(): ...\n',
            'xfail names no issue',
        ),
        ('X = pytest.mark.xfail(strict=True, raises=ValueError)\n', 'xfail names no issue'),
        ('@pytest.mark.xfail\ndef f(): ...\n', 'xfail is not called; write xfail(reason=..., strict=True, raises=...)'),
        (
            'P = pytest.param(1, marks=pytest.mark.xfail)\n',
            'xfail is not called; write xfail(reason=..., strict=True, raises=...)',
        ),
        ('pytest.xfail("#7")\n', 'xfail() cannot be strict; use a strict mark'),
        ('from pytest import xfail\nxfail("#7")\n', 'xfail() cannot be strict; use a strict mark'),
        (
            'from pytest import mark\n@mark.xfail(reason="#7", strict=True)\ndef f(): ...\n',
            'xfail names no expected exception (raises=)',
        ),
        (f'@pytest.mark.xfail({GOOD})\ndef f(): ...\n', None),
        (f'@pytest.mark.xfail({GOOD}, run=True)\ndef f(): ...\n', None),
        (
            f'@pytest.mark.xfail({GOOD}, run=False)\ndef f(): ...\n',
            'xfail must run; omit run or use run=True, without keyword unpacking',
        ),
        (
            f'@pytest.mark.xfail({GOOD}, run=should_run)\ndef f(): ...\n',
            'xfail must run; omit run or use run=True, without keyword unpacking',
        ),
        (
            f'@pytest.mark.xfail({GOOD}, **options)\ndef f(): ...\n',
            'xfail must run; omit run or use run=True, without keyword unpacking',
        ),
        (f'X = pytest.mark.xfail({GOOD})\n', None),
        ('X = pytest.mark.xfail(reason="#47 and " "more", strict=True, raises=ValueError)\n', None),
    ],
)
def test_an_xfail_is_strict_names_its_exception_and_an_issue(tmp_path: Path, source: str, finding: str | None) -> None:
    """An xfail that is not strict, passes on any error, names no issue or is not a call hides a failure for good."""
    result = run(tmp_path, tests={**NAMED, 'test_a.py': source})
    if finding is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode == 1
        line = 2 if source.startswith('from pytest import') else 1
        assert result.stderr == f'test_a.py:{line} {finding}\n'


def test_the_enforced_requirements_of_the_script_are_the_default(tmp_path: Path) -> None:
    """The default invocation enforces package and release requirements, so an uncovered one fails."""
    prd = PRD + '\n#### PRD-P1' + VALID + '\n#### PRD-R1' + VALID
    result = run(tmp_path, tests={}, prd=prd, enforce=None)
    assert result.returncode == 1
    assert result.stderr == 'PRD-P1 is named by no test\nPRD-R1 is named by no test\n'


@pytest.mark.parametrize('invocation', ['', '\nexpected_failure("failure")'])
def test_direct_pytest_xfail_cannot_be_renamed_to_bypass_the_gate(tmp_path: Path, invocation: str) -> None:
    source = f'from pytest import xfail as expected_failure{invocation}\n'
    result = run(tmp_path, tests={**NAMED, 'test_a.py': source})
    assert result.returncode == 1
    assert result.stderr == 'test_a.py:1 pytest.xfail cannot be strict; use a strict mark\n'


def test_an_enforce_entry_that_names_no_requirement_fails(tmp_path: Path) -> None:
    """A mistyped entry ('p', 'PRD-P99') would enforce nothing and look like a pass."""
    result = run(tmp_path, enforce=('p', 'PRD-P99', 'F'))
    assert result.returncode == 1
    assert result.stderr == (
        'enforce entry p names no PRD id or letter\nenforce entry PRD-P99 names no PRD id or letter\n'
    )
