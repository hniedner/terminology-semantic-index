"""duplicate_check.py: a run of 8 or more equal lines of code in two modules fails."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import duplicate_check

if TYPE_CHECKING:
    from pathlib import Path

BODY = """    total = 0
    for item in items:
        if item is None:
            continue
        total += item.value
        if total > limit:
            raise ValueError('too much')
    seen.add(total)
    return total
"""


def module(tmp_path: Path, name: str, body: str, *, header: str = '') -> Path:
    path = tmp_path / f'{name}.py'
    path.write_text(f'"""A module."""\n\nimport os\n\n\n{header}def {name}(items, limit, seen):\n{body}')
    return path


def test_a_block_copied_into_another_module_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Nine equal lines in two modules, under different names, docstrings, imports and comments: the copy the gate is
    for. Catches a gate that compares the whole text, or the signature or a comment with the code."""
    first = module(tmp_path, 'first', BODY)
    commented = BODY.replace('    total = 0\n', '    total = 0  # a comment the copy added\n')
    second = module(tmp_path, 'second', commented.replace('continue', 'continue  # skip'), header='# other\n')
    assert duplicate_check.main([str(first), str(second)]) == 1
    assert 'first.py:7-15 repeats' in capsys.readouterr().err


def test_two_blocks_that_differ_in_one_token_pass(tmp_path: Path) -> None:
    """The same lines but one token, in the middle of the run: no run of 8 is left on either side. Catches a gate that
    compares the lines' shapes instead of their tokens, or counts a run across the differing line."""
    first = module(tmp_path, 'first', BODY)
    second = module(tmp_path, 'second', BODY.replace("raise ValueError('too much')", "raise KeyError('too much')"))
    assert duplicate_check.main([str(first), str(second)]) == 0


@pytest.mark.parametrize(('kept', 'status'), [(8, 1), (7, 0)], ids=['8 lines fail', '7 lines pass'])
def test_a_run_counts_from_eight_lines(tmp_path: Path, kept: int, status: int) -> None:
    """The bound itself: 8 equal lines fail and 7 pass. Catches a minimum moved by one either way."""
    body = ''.join(BODY.splitlines(keepends=True)[:kept])
    first, second = module(tmp_path, 'first', body), module(tmp_path, 'second', body)
    assert duplicate_check.main([str(first), str(second)]) == status


SPLIT = '''def f({f}):
    x = 1
    y = 2
    z = 3
    w = 4


@{decorator}
def g({g}):
    """{doc}"""
    import {imported}
    p = 5
    q = 6
    r = 7
    s = 8
'''


def test_a_signature_a_docstring_or_an_import_between_equal_lines_breaks_no_run(tmp_path: Path) -> None:
    """Four equal lines, then a function whose signature, docstring and import differ under the same decorator, then
    four more: eight equal lines of code and the decorator, as the parts the gate leaves out do not count. Catches a
    gate that counts any of them."""
    first = tmp_path / 'first.py'
    first.write_text(SPLIT.format(f='a', decorator='cache', g='b', doc='One.', imported='json'))
    second = tmp_path / 'second.py'
    second.write_text(SPLIT.format(f='a, b=1', decorator='cache', g='*items', doc='Two.', imported='os'))
    assert duplicate_check.main([str(first), str(second)]) == 1


def test_two_long_strings_of_different_text_pass(tmp_path: Path) -> None:
    """A string of ten lines in each module, the texts different: a string counts once, on its first line, with its
    text. Catches a gate that counts a string's other lines as lines of their own, all equal."""
    for name, word in (('first', 'alpha'), ('second', 'beta')):
        lines = ''.join(f'{word} {n}\n' for n in range(10))
        (tmp_path / f'{name}.py').write_text(f'TEXT = """\n{lines}"""\n')
    assert duplicate_check.main([str(tmp_path / 'first.py'), str(tmp_path / 'second.py')]) == 0
