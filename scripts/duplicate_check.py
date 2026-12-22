"""Fail on a block of code repeated across modules of the package.

The rule matches pylint's duplicate-code checker with ``min-similarity-lines = 8`` and imports, docstrings,
comments and signatures ignored. Each module is read as its lines of code, leaving out blank and comment-only lines,
imports, docstrings, and function signatures (from ``def`` to the body). Lines are compared by tokens, so spacing
and trailing comments do not count. A multiline string counts once on its first line; two modules that hold a
run of ``MINIMUM`` or more such lines in a row that are equal fail, one report for each pair of places that hold the
run. A run repeated within one module is not reported, as pylint did not. A pair that has to stay is an
entry of ``EXEMPT`` with its reason; there is no inline pragma.

Usage: duplicate_check.py [PATH ...]  (default: src/terminology_semantic_index; exit status 1 on a repeated block)
"""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass
import io
from pathlib import Path
import sys
import tokenize

ROOT = Path(__file__).parent.parent
#: The fewest lines in a row that count as a repeated block
MINIMUM = 8
#: Pairs of modules (as given on the command line) allowed one repeated block each, with the reason it stays: none
EXEMPT: dict[frozenset[str], str] = {}
_SKIPPED = frozenset({tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT})


@dataclass(frozen=True)
class Block:
    """A run of equal lines: its first and last line numbers in each of the two modules."""

    first: str
    first_lines: tuple[int, int]
    second: str
    second_lines: tuple[int, int]

    def __str__(self) -> str:
        return (
            f'{self.first}:{self.first_lines[0]}-{self.first_lines[1]} repeats '
            f'{self.second}:{self.second_lines[0]}-{self.second_lines[1]}'
        )


def ignored_lines(tree: ast.Module) -> set[int]:
    """The line numbers of imports, docstrings and functions' signatures."""
    ignored: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            ignored.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            ignored.update(range(node.lineno, _first_line(node.body[0])))
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) and (
            docstring := _docstring(node)
        ):
            ignored.update(range(docstring.lineno, (docstring.end_lineno or docstring.lineno) + 1))
    return ignored


def _first_line(statement: ast.stmt) -> int:
    """Where a statement starts, its decorators included: a function's signature ends before them."""
    decorators: list[ast.expr] = getattr(statement, 'decorator_list', [])
    return min([statement.lineno, *(decorator.lineno for decorator in decorators)])


def _docstring(node: ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> ast.expr | None:
    first = node.body[0] if node.body else None
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        return first.value
    return None


def code_lines(text: str) -> list[tuple[int, str]]:
    """Each line of code that counts, with its number: its tokens joined by a space. A token of several lines (a
    string) belongs to the line it starts on, whole, so two strings of several lines are equal only when their text
    is."""
    ignored = ignored_lines(ast.parse(text))
    by_line: dict[int, list[str]] = defaultdict(list)
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type not in _SKIPPED and token.type != tokenize.ENDMARKER and token.start[0] not in ignored:
            by_line[token.start[0]].append(token.string)
    return [(number, ' '.join(parts)) for number, parts in sorted(by_line.items())]


def repeated(modules: dict[str, list[tuple[int, str]]], minimum: int = MINIMUM) -> list[Block]:
    """Each run of ``minimum`` or more equal lines that two different modules hold, longest first within a pair."""
    windows: dict[tuple[str, ...], list[tuple[str, int]]] = defaultdict(list)
    for name, lines in modules.items():
        for start in range(len(lines) - minimum + 1):
            windows[tuple(text for _, text in lines[start : start + minimum])].append((name, start))
    starts: set[tuple[str, int, str, int]] = set()
    for places in windows.values():
        for i, (first, a) in enumerate(places):
            starts.update((first, a, second, b) for second, b in places[i + 1 :] if second != first)
    return [_block(modules, run) for run in _runs(starts, minimum)]


def _runs(starts: set[tuple[str, int, str, int]], minimum: int) -> list[tuple[str, int, str, int, int]]:
    """The equal windows joined into runs: a window whose predecessor in both modules is equal too extends it."""
    runs: list[tuple[str, int, str, int, int]] = []
    for first, a, second, b in sorted(starts):
        if (first, a - 1, second, b - 1) in starts:
            continue
        length = minimum
        while (first, a + length - minimum + 1, second, b + length - minimum + 1) in starts:
            length += 1
        runs.append((first, a, second, b, length))
    return runs


def _block(modules: dict[str, list[tuple[int, str]]], run: tuple[str, int, str, int, int]) -> Block:
    first, a, second, b, length = run
    one, other = modules[first], modules[second]
    return Block(first, (one[a][0], one[a + length - 1][0]), second, (other[b][0], other[b + length - 1][0]))


def main(argv: list[str] | None = None) -> int:
    paths = [Path(arg) for arg in (sys.argv[1:] if argv is None else argv)] or [
        ROOT / 'src' / 'terminology_semantic_index'
    ]
    files = sorted(file for path in paths for file in ([path] if path.is_file() else path.rglob('*.py')))
    modules = {
        str(file.relative_to(ROOT) if file.is_relative_to(ROOT) else file): code_lines(file.read_text())
        for file in files
    }
    blocks = [block for block in repeated(modules) if frozenset({block.first, block.second}) not in EXEMPT]
    for block in blocks:
        print(block, file=sys.stderr)
    if blocks:
        print(
            f'{len(blocks)} block(s) of {MINIMUM} or more lines repeated across modules: move the rule to the module '
            'that owns it and call it from both.',
            file=sys.stderr,
        )
        return 1
    print(f'No block of {MINIMUM} or more lines repeated across {len(modules)} modules.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
